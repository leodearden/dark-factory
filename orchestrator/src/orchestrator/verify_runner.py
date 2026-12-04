"""verify_runner — host-independent MergeVerifySpec + VerifyResult JSON codec.

This module defines the data-contract types for multi-host merge verification
(PRD: plans/merge-throughput-multihost-verify-prd.md §A) and the wire codec
that serialises/deserialises them as byte-identical JSON documents.

Public API
----------
Dataclasses (frozen):
  UnscopedTypecheckSpec  — _run_unscoped_typechecks gate inputs
  MergeVerifySpec        — full pre-advance merge-verify bundle (PRD §A contract)
  (both carry orchestrator.verify_spec_shared.VerifyCommand, one per module)

Wire codec (module-level functions):
  spec_to_json(spec)     -> str   — canonical JSON for the spec document
  spec_from_json(s)      -> MergeVerifySpec
  result_to_json(vr)     -> str   — canonical JSON for a VerifyResult document
  result_from_json(s)    -> VerifyResult
  result_to_dict(vr)     -> dict  — helper used by result_to_json
  result_from_dict(d)    -> VerifyResult

Byte-identity guarantee (PRD Invariant 1)
-----------------------------------------
All JSON is emitted with ``verify_spec_shared.canonical_json``
(``json.dumps(sort_keys=True, ensure_ascii=False)``).
This canonicalises dict key order so that:
  - ``to_json(from_json(s)) == s``  (re-serialisation is identical)
  - The same object always serialises to the same bytes regardless of dict
    construction order (proved by sort_keys).
Achievability is by construction: every field maps to native JSON scalar /
container types only (str, bool, float, list, dict, None); no float-precision
rounding or numeric tolerance is involved.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import json
import logging
import os
import posixpath
import shlex
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Protocol,
    assert_never,
    get_args,
    runtime_checkable,
)

from shared.git_async import run_git

from orchestrator import flake_ledger, verify
from orchestrator.config import EnvProbeConfig, ModuleConfig, VerifyCacheConfig, VerifyHostPolicy
from orchestrator.deployed_sha import DeployedSha, resolve_code_checkout
from orchestrator.event_store import EventType
from orchestrator.leg_timings import LegCaseTimings, case_timings_from_wire, case_timings_of
from orchestrator.merge_verify_facts import MergeVerifyDispatchFacts, RunnerReason
from orchestrator.narrow_gate_plan import NarrowGateDecision
from orchestrator.remote_gate import (
    ENSURE_CLIENT_TIMEOUT_SECS,
    REAP_STAMP,
    SHIM_REMEDY,
    EnsureReport,
    GateIdentityPair,
    GateReplyError,
    ReapReading,
    ReapStampUnreadable,
    RunnerUnavailableKind,
    classify_remote_exit,
    ensure_script_text,
    local_gate_identity,
    parse_ensure_report,
    parse_reap_stamp,
    reap_script_text,
    reap_stamp_script_text,
    shim_suspected,
    wire_fields,
)
from orchestrator.task_verify_spec import (
    TaskVerifySpec,
    collapsed_module_overrides,
    task_spec_to_json,
)
from orchestrator.verify import (
    VerifyResult,
    _target_subprocess_env,
    archive_verify_logs,
)
from orchestrator.verify_cache.modes import VerifyRole
from orchestrator.verify_cache.recorder import (
    CacheRecord,
    ConsumeOutcome,
    VerifyEvidenceRef,
    cache_report_from_wire,
    consume_replayed,
    record_greens,
)
from orchestrator.verify_cache.registry import Registry
from orchestrator.verify_cache.remote_view import (
    RemoteCache,
    ShippedView,
    never_cache_unit_ids,
    planned_unit_ids,
)
from orchestrator.verify_cache.replay import CacheAccess
from orchestrator.verify_cache.runner_report import with_cache_report
from orchestrator.verify_cancel import (
    HEARTBEAT_INTERVAL_SECS,
    SSH_SERVER_ALIVE_COUNT_MAX,
    SSH_SERVER_ALIVE_INTERVAL,
    start_stdin_heartbeat,
)
from orchestrator.verify_categories import FailureCategory, _assert_sentinels_disjoint
from orchestrator.verify_evidence import verify_event_fields
from orchestrator.verify_spec_shared import (
    VerifyCommand,
    apply_spec_to_host_config,
    canonical_json,
    global_verify_command_for,
    module_config_from_command,
)

if TYPE_CHECKING:
    from orchestrator.config import OrchestratorConfig
    from orchestrator.event_store import EventStore

logger = logging.getLogger(__name__)

__all__ = [
    "UnscopedTypecheckSpec",
    "MergeVerifySpec",
    "spec_to_json",
    "spec_from_json",
    "result_to_json",
    "result_from_json",
    "result_to_dict",
    "result_from_dict",
    "VerifyRunner",
    "LocalRunner",
    "RemoteRunner",
    "RemoteVerifySubcommand",
    "REMOTE_VERIFY_PROCESS_PATTERN",
    "remote_verify_process_pattern",
    "CANCEL_PROBE_ATTEMPTS",
    "CANCEL_PROBE_INTERVAL_SECS",
    "poll_until_clean",
    "RunnerUnavailable",
    "RunnerUnavailableKind",
    "ConcurrentDispatchError",
    "VerifyRunnerPool",
    "RunnerUnavailableSink",
    "REMOTE_TOOL_PATH_PRELUDE",
    "GIT_PUSH_SSH_CONFIG",
    "build_merge_verify_spec",
    "_module_config_from_command",
    "run_merge_verify_on_worktree",
    "UNSCOPED_TYPECHECK_FAILED_CATEGORY",
    "UNSCOPED_TYPECHECK_TIMEOUT_CATEGORY",
    "is_unscoped_gate_failure",
    "unscoped_gate_failing_subprojects",
    # ε additions
    "EnvFingerprint",
    "fingerprint_to_json",
    "fingerprint_from_json",
    "EnvParityVerdict",
    "compare_env_fingerprints",
    "_ENV_FINGERPRINT_DIMENSIONS",
    "capture_env_fingerprint",
    "env_probe_local_run",
    "ParityRow",
    "VerdictParityReport",
    "parity_report_to_json",
    "parity_report_from_json",
    "run_verdict_parity",
    "render_parity_report",
    # ι additions
    "DriftVerdict",
    "DriftCheckResult",
    "DriftDetector",
    # task 4537 additions — host-environment divergence detector
    "EnvDriftCheckResult",
    # κ additions
    "SccacheStats",
    "parse_sccache_stats",
    "capture_sccache_stats",
    "ColdWarmVerifyDelta",
    "delta_to_json",
    "delta_from_json",
    # β additions
    "HostLease",
    "HostAllocator",
    # α additions (task 2306 — laptop flock-guard contention outcome)
    "FLOCK_CONTENTION_CATEGORY",
    "make_flock_contention_result",
    # task 2307 additions — workstation consumer discriminant for the α outcome
    "is_flock_contention_failure",
]

# Sentinel category constants — encode an unscoped-gate failure inside a
# VerifyResult so merge_lane/post_merge_verify.py::run_post_merge_verify can branch byte-identically.
UNSCOPED_TYPECHECK_FAILED_CATEGORY = 'unscoped_typecheck_failed'
UNSCOPED_TYPECHECK_TIMEOUT_CATEGORY = 'unscoped_typecheck_timeout'

_UNSCOPED_SENTINEL_CATEGORIES = frozenset({
    UNSCOPED_TYPECHECK_FAILED_CATEGORY,
    UNSCOPED_TYPECHECK_TIMEOUT_CATEGORY,
})

# Fail-loud import-time guard (mirrors verify_categories._validate_exhaustive):
# these sentinels are a deliberately separate, out-of-band gate namespace —
# never produced by verify_classify.classify_failure — so they must never
# collide with a real FailureCategory value.  See plans/verify-plan-prd.md task α.
_assert_sentinels_disjoint(_UNSCOPED_SENTINEL_CATEGORIES, FailureCategory)

# Sentinel category for a laptop-side flock-contention outcome (task 2306 α,
# PRD plans/laptop-warm-verify-flock-orphan-prd.md Change A).  Mirrors the
# UNSCOPED_* precedent above: a stable constant on VerifyResult.category that
# consumers (task beta, the workstation side) key on.
FLOCK_CONTENTION_CATEGORY = 'flock_contention'


def make_flock_contention_result(
    host: str,
    holder_pgid: int | None,
    waiter_pgid: int,
) -> VerifyResult:
    """Build the distinguished VerifyResult emitted on bounded-wait flock contention.

    Emitted by ``orchestrator verify-merge`` (cli.py) when
    ``config.git.persistent_merge_worktree`` is on and the laptop-side
    ``.merge_verify.lock`` could not be acquired within the bounded wait —
    i.e. another verify invocation already holds the persistent warm
    merge-verify worktree.  Returned instead of ever falling back to an
    ephemeral worktree (PRD Invariant 5).

    This is the HOST cli.py verify-merge span's OWN lock
    (``verify_cancel.merge_verify_lock_path``), intentionally distinct
    from the local in-process consumer's shared ``<lane_dir>.lock``
    (``verify_cancel.lane_lock_path``, taken by ``GitOps.merge_verify_lease``
    and ``GitOps.reset_persistent_merge_worktree`` — task 2685): the laptop
    persistent-worktree deployment this span guards has no reify CoW
    warm-lane pool to converge with, so ``.merge_verify.lock`` stays as is.

    The ``contention`` field is a plain JSON-native dict (not a nested
    dataclass) so it round-trips losslessly through the generic
    ``result_to_dict``/``result_from_dict`` codec — task beta parses it back
    out of stdout unchanged.  ``holder_pgid`` is ``None`` when the holder's
    pgid file is absent or corrupt (fail-safe; see
    ``verify_cancel.read_lock_holder_pgid``).
    """
    return VerifyResult(
        passed=False,
        test_output='',
        lint_output='',
        type_output='',
        summary=(
            'flock contention on the host .merge_verify.lock verify span; '
            'another verify holds the persistent worktree lock'
        ),
        timed_out=False,
        category=FLOCK_CONTENTION_CATEGORY,
        contention={'host': host, 'holder_pgid': holder_pgid, 'waiter_pgid': waiter_pgid},
    )


# ---------------------------------------------------------------------------
# UnscopedTypecheckSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnscopedTypecheckSpec:
    """Inputs for the ``_run_unscoped_typechecks`` pre-advance gate.

    ``commands`` holds one ``VerifyCommand`` per module; only
    ``type_check_command`` is meaningful here (the other fields are carried
    along for consistent structure but are not used by the gate).

    ``block_on_timeout=True`` (the default) mirrors the fail-closed policy
    used at ``merge_queue.py:1565``; set to ``False`` only in tests or when
    the caller explicitly opts out of fail-closed behaviour.
    """

    commands: tuple[VerifyCommand, ...]
    block_on_timeout: bool = True

    def to_dict(self) -> dict:
        return {
            "commands": [vc.to_dict() for vc in self.commands],
            "block_on_timeout": self.block_on_timeout,
        }

    @classmethod
    def from_dict(cls, d: dict) -> UnscopedTypecheckSpec:
        return cls(
            commands=tuple(VerifyCommand.from_dict(vc) for vc in d["commands"]),
            block_on_timeout=d.get("block_on_timeout", True),
        )


# ---------------------------------------------------------------------------
# MergeVerifySpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MergeVerifySpec:
    """Full pre-advance merge-verify bundle — PRD §A contract.

    Which OrchestratorConfig names the merge path reads, and whether each rides
    this spec, is classified and census-guarded in
    ``orchestrator/tests/test_merge_verify_config_fidelity.py::MERGE_PATH_CONFIG_READS``;
    adding a merge-path config read or a spec field means updating that table.

    Fields
    ------
    verify_commands     : one VerifyCommand per module, scoped to task_files
    unscoped_typecheck  : the _run_unscoped_typechecks gate spec
    task_files          : files in the merge commit (None → full verify)
    verify_env          : environment overrides (RUSTC_WRAPPER, CARGO_INCREMENTAL, …).
                          APPLIED ONTO the consuming host's config in
                          run_merge_verify_on_worktree (task 5496): the spec wins
                          on conflict, host keys absent from the spec are
                          preserved. Neither 'replace' nor 'ignore' — the spec is
                          dispatcher-shaped, while a remote runner's own --config
                          carries per-host local necessities no dispatcher-built
                          spec can know (a narrower verify-only host widening its
                          own per-host-measured timeout budgets is the live case).
                          MERGE-DECIDING, not cosmetic: these keys SELECT TESTS,
                          so a remote green reached under a different env is the
                          task-2822 false-green class, not a performance detail.
                          Path-valued keys ship VERBATIM and resolve against the
                          REMOTE filesystem — no rewrite, no denylist, on purpose:
                          the per-module path already ships them verbatim, and a
                          name-based filter would put one project's vocabulary
                          inside generic transport code and re-diverge the two
                          paths task 5496 unified. Which keys a project sets, and
                          why any of them is deliberately absolute, stays in that
                          project's own dark-factory-orchestrator.yaml — its single
                          home (INV-9), and the file to read before assuming what a
                          key here means.
                          The failed-only retry env from
                          orchestrator/src/orchestrator/merge_lane/retry_verify_env.py::_build_retry_verify_env
                          has path-valued keys that cannot resolve remotely:
                          its nextest filter files are UNTRACKED files in the
                          dispatching host's merge_wt, which the git-pushed merge
                          SHA does not carry. That env is therefore never shipped:
                          merge_lane/post_merge_verify.py::run_post_merge_verify builds it
                          only for a LOCAL dispatch (runner is None), so a REMOTE
                          retry runs FULL and is charged to the legacy (full)
                          retry budget, not the narrowed one. Pinned by
                          orchestrator/tests/test_merge_queue_verify_retry.py::test_remote_dispatch_retry_runs_full_and_writes_nothing_on_the_dispatcher
                          (and ..._is_charged_to_the_legacy_budget).
    cold_timeout_secs   : merge_verify_cold cascade timeout
    is_merge_verify     : always True for merge-path specs (default)
    merge_verify_workspace : force-workspace profile of the merge gate (fix a,
                          task 2822) — carried so the remote host runs the
                          SAME profile as the dispatching merge gate, not the
                          laptop config's (possibly narrower) default.
    merge_verify_breadth   : 'scoped' | 'full' breadth of the merge gate (fix a,
                          task 2822) — same rationale.
    global_verify_command  : the project's global full-gate commands, sourced by
                          build_merge_verify_spec ONLY when module_configs is
                          empty (a zero-module-config project, e.g. reify). It is
                          applied onto the reconstructed remote config in
                          run_merge_verify_on_worktree so the remote runs the
                          SAME gate as local instead of its own (possibly stale)
                          config globals — the fidelity fix for INV-1 (task 2883,
                          incident 966f23a6). None when module_configs is
                          non-empty (per-module verify_commands drive the gate).
    verify_cold_preprovision_command : the project's cold-worktree pre-provision
                          command, which verify.py::_preprovision_shared_venv
                          runs before the gather. Applied by
                          verify_spec_shared.py::apply_spec_to_host_config under
                          TaskVerifySpec's rule: non-empty replaces the host's
                          value, '' keeps the host's own. '' is also what a
                          pre-6127 dispatcher's spec decodes to.
    scope_cargo         : the cargo-scoping switch that gates
                          verify.py::_apply_cargo_scope, including the
                          zero-module __cargo_scoped__ route (task 7465). None
                          (a pre-7465 spec) keeps the host's own value; a
                          carried value replaces it.
    merge_config_only_full_gate_globs : task 2838's manifest-drift backstop,
                          read by verify.py::_merge_config_only_diff_forces_full_gate
                          (task 7465). None (a pre-7465 spec) keeps the host's
                          own globs; a carried value, () included, replaces them.
    verify_cache        : the dispatcher's registry view (A5), merge-deciding like
                          the task-2822 profile; set only by
                          RemoteRunner.run_merge_verify. None runs every unit.

    Note
    ----
    ``verify_env`` is stored as a mutable ``dict`` at runtime.  Although
    ``frozen=True`` prevents attribute reassignment, calling ``hash()`` on a
    ``MergeVerifySpec`` instance raises ``TypeError`` because dicts are
    unhashable.  Specs are serialization value-objects and are not intended to
    be used as dict keys or set members.
    """

    verify_commands: tuple[VerifyCommand, ...]
    unscoped_typecheck: UnscopedTypecheckSpec
    task_files: tuple[str, ...] | None
    verify_env: Mapping[str, str]
    cold_timeout_secs: float
    is_merge_verify: bool = True
    # Fix (a), task 2822 — the merge-gate PROFILE rides the spec so the remote
    # host runs the identical scope/profile as the dispatching merge gate.
    # The narrow defaults are the wire back-compat value for a spec that does
    # not carry the profile (a pre-task-2822 dispatcher), not the project
    # policy: every live dispatcher sets both fields from config in
    # build_merge_verify_spec.
    merge_verify_workspace: bool = False
    merge_verify_breadth: str = "scoped"
    # INV-1, task 2883 — the global full-gate commands for a zero-module-config
    # project, shipped so the remote runs the SAME gate as local. Narrow default
    # None matches every existing spec (module_configs non-empty → not sourced).
    global_verify_command: VerifyCommand | None = None
    # Task 6127 — the dispatcher's pre-provision command; '' keeps the host's.
    verify_cold_preprovision_command: str = ''
    # Task 7465 — None: not carried (a pre-7465 spec); the host keeps its own.
    scope_cargo: bool | None = None
    # Task 7465 — None: not carried (a pre-7465 spec); the host keeps its own.
    merge_config_only_full_gate_globs: tuple[str, ...] | None = None
    verify_cache: ShippedView | None = None

    def to_dict(self) -> dict:
        return {
            "verify_commands": [vc.to_dict() for vc in self.verify_commands],
            "unscoped_typecheck": self.unscoped_typecheck.to_dict(),
            "task_files": list(self.task_files) if self.task_files is not None else None,
            "verify_env": dict(self.verify_env),
            "cold_timeout_secs": float(self.cold_timeout_secs),
            "is_merge_verify": self.is_merge_verify,
            "merge_verify_workspace": self.merge_verify_workspace,
            "merge_verify_breadth": self.merge_verify_breadth,
            "global_verify_command": (
                self.global_verify_command.to_dict()
                if self.global_verify_command is not None
                else None
            ),
            "verify_cold_preprovision_command": self.verify_cold_preprovision_command,
            "scope_cargo": self.scope_cargo,
            "merge_config_only_full_gate_globs": (
                list(self.merge_config_only_full_gate_globs)
                if self.merge_config_only_full_gate_globs is not None
                else None
            ),
            "verify_cache": self.verify_cache.to_wire() if self.verify_cache is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> MergeVerifySpec:
        task_files_raw = d.get("task_files")
        # Back-compat: a legacy spec dict (pre-task-2883) lacks this key, so
        # default to None — same d.get idiom as merge_verify_workspace/breadth.
        _gvc = d.get("global_verify_command")
        _globs = d.get("merge_config_only_full_gate_globs")
        _view = d.get("verify_cache")
        return cls(
            verify_commands=tuple(VerifyCommand.from_dict(vc) for vc in d["verify_commands"]),
            unscoped_typecheck=UnscopedTypecheckSpec.from_dict(d["unscoped_typecheck"]),
            task_files=tuple(task_files_raw) if task_files_raw is not None else None,
            verify_env=dict(d.get("verify_env", {})),
            cold_timeout_secs=float(d["cold_timeout_secs"]),
            is_merge_verify=d.get("is_merge_verify", True),
            # Back-compat: a legacy spec dict (pre-task-2822) lacks these keys,
            # so default to the narrow merge gate — same d.get idiom as verify_env.
            merge_verify_workspace=d.get("merge_verify_workspace", False),
            merge_verify_breadth=d.get("merge_verify_breadth", "scoped"),
            global_verify_command=(
                VerifyCommand.from_dict(_gvc) if _gvc is not None else None
            ),
            verify_cold_preprovision_command=d.get("verify_cold_preprovision_command", ""),
            scope_cargo=d.get("scope_cargo"),
            merge_config_only_full_gate_globs=tuple(_globs) if _globs is not None else None,
            verify_cache=ShippedView.from_wire(_view) if _view is not None else None,
        )


# ---------------------------------------------------------------------------
# VerifyResult codec
# ---------------------------------------------------------------------------


def result_to_dict(vr: VerifyResult) -> dict:
    """Serialise a VerifyResult to a plain dict of JSON-native types.

    Uses ``dataclasses.asdict``, which recursively converts nested dataclasses and
    preserves all field types.  Every field is JSON-native EXCEPT ``flake_suppression``
    (task 3789 ε), which is a nested ``FlakeSuppression``: ``asdict`` flattens it to a
    dict here, and ``json.dumps`` flattens its ``StrEnum`` members to their values and
    its tuple to an array — so this direction still needs no special handling.  The
    asymmetry is entirely on the READ side; see :func:`result_from_dict`.

    Off-wire fields (``remote_gate.wire_fields``) are left out, never walked: a
    runner's ``cache_record`` stays on its host, and what it reports to the
    dispatcher's recorder is the wire field ``cache_report`` (task 9123).
    """
    shipped = {f.name for f in wire_fields(VerifyResult)}
    off_wire = [f.name for f in dataclasses.fields(vr) if f.name not in shipped]
    wire = dataclasses.asdict(dataclasses.replace(vr, **dict.fromkeys(off_wire)))
    for name in off_wire:
        del wire[name]
    return wire


def result_from_dict(d: dict) -> VerifyResult:
    """Reconstruct a VerifyResult from a dict (as produced by result_to_dict).

    Generic ``VerifyResult(**d)`` for every field but the nested wire fields
    ``flake_suppression``, ``cache_report`` and ``case_timings``, each rebuilt typed by
    its own ``*_from_wire``.  ``flake_suppression`` (task
    3789 ε) is a nested dataclass, so ``asdict``/JSON hands it back as a plain dict with
    ``verdict``/``call_site`` as strings and ``test_ids`` as a list — passing that
    straight through would leave the field's TYPED annotation a lie on exactly the
    deserialized path it exists to serve.  Rebuild it first, in the same
    ``d.get(key)`` / ``X(v) if v is not None else None`` shape
    ``orchestrator/src/orchestrator/verify_runner.py::MergeVerifySpec.from_dict`` uses for
    its optional nested ``global_verify_command`` — this file's established idiom for a
    newly-added optional field.

    None of the three rebuilds raises: a malformed sub-payload degrades to
    ``None`` with a loud warning, because anything raising out of here becomes a
    ``RunnerUnavailable`` in
    ``orchestrator/src/orchestrator/verify_runner.py::RemoteRunner.run_merge_verify`` and
    costs a whole local re-verify.

    The codec's strictness is otherwise UNCHANGED — an unknown top-level key is still a
    ``TypeError`` (pinned by test_verify_runner's characterization tests), the
    pre-existing behaviour shared by every optional field added before this one.
    """
    # `isinstance` guard, not a bare `d.get`: a buggy remote can send a valid JSON
    # LIST, and that must keep failing exactly as it does today — `VerifyResult(**d)`
    # raising TypeError, which
    # `orchestrator/src/orchestrator/verify_runner.py::RemoteRunner.run_merge_verify`
    # catches — instead of a fresh
    # AttributeError that no handler on the merge path expects.
    if isinstance(d, dict):
        raw = d.get('flake_suppression')
        if raw is not None:
            # Shallow COPY — never mutate the caller's dict, which it may still inspect.
            d = {**d, 'flake_suppression': flake_ledger.flake_suppression_from_wire(raw)}
        raw_report = d.get('cache_report')
        if raw_report is not None:
            d = {**d, 'cache_report': cache_report_from_wire(raw_report)}
        raw_timings = d.get('case_timings')
        if raw_timings is not None:
            d = {**d, 'case_timings': case_timings_from_wire(raw_timings)}
    return VerifyResult(**d)


# ---------------------------------------------------------------------------
# build_merge_verify_spec factory
# ---------------------------------------------------------------------------


def build_merge_verify_spec(
    config: OrchestratorConfig,
    module_configs: list[ModuleConfig],
    task_files: tuple[str, ...] | None,
) -> MergeVerifySpec:
    """Build a MergeVerifySpec from live config + module_configs.

    The spec is a host-independent projection carried through dispatch for
    forward-compat with γ/δ (the remote runner consumes it over the wire).
    LocalRunner does not use it to drive execution — it uses the live objects.
    """
    verify_commands = tuple(VerifyCommand.from_module_config(mc) for mc in module_configs)
    unscoped_commands = tuple(
        VerifyCommand(prefix=mc.prefix, type_check_command=mc.type_check_command)
        for mc in module_configs
        if mc.type_check_command is not None
    )
    cold_timeout: float = (
        config.merge_verify_cold_command_timeout_secs
        if config.merge_verify_cold_command_timeout_secs is not None
        else (
            config.verify_cold_command_timeout_secs
            if config.verify_cold_command_timeout_secs is not None
            else 0.0
        )
    )
    return MergeVerifySpec(
        verify_commands=verify_commands,
        unscoped_typecheck=UnscopedTypecheckSpec(commands=unscoped_commands, block_on_timeout=True),
        task_files=task_files,
        # κ: read effective_verify_env (the single merge rule) so the spec shipped
        # to the laptop carries the shared sccache backend even for direct-constructed
        # (eval/test) configs that never call load_config.
        verify_env=dict(config.effective_verify_env),
        cold_timeout_secs=float(cold_timeout),
        is_merge_verify=True,
        # Fix (a), task 2822 — project the merge-gate profile from LIVE config so
        # the spec is the single source of truth for the profile at the transport
        # boundary; the remote host applies these over its own (laptop) config.
        merge_verify_workspace=config.merge_verify_workspace,
        merge_verify_breadth=config.merge_verify_breadth,
        global_verify_command=global_verify_command_for(config, verify_commands),
        verify_cold_preprovision_command=config.verify_cold_preprovision_command,
        scope_cargo=_carried_scope_cargo(config, module_configs),
        merge_config_only_full_gate_globs=tuple(config.git.merge_config_only_full_gate_globs),
    )


def _carried_scope_cargo(config: OrchestratorConfig, module_configs: list[ModuleConfig]) -> bool:
    """The scope_cargo the spec ships: False when a per-module override cannot ride it.

    module_config_from_command drops a per-module scope_cargo, and on the remote
    a spec-level False can only widen cargo scope (verify.py::_apply_cargo_scope);
    η (task 9135) makes per-module carriage lossless.
    """
    collapsed = collapsed_module_overrides(module_configs)
    return config.scope_cargo and not any(c.field == 'scope_cargo' for c in collapsed)


# ---------------------------------------------------------------------------
# _module_config_from_command — inverse of build_merge_verify_spec's projection
# ---------------------------------------------------------------------------


def _module_config_from_command(vc: VerifyCommand, spec: MergeVerifySpec) -> ModuleConfig:
    """Reconstruct a ModuleConfig from a VerifyCommand + shared MergeVerifySpec fields.

    This is the exact inverse of build_merge_verify_spec's projection:
    - prefix + three command fields come from the VerifyCommand, and so does the
      module's verify_cache, so a never-cache module stays never-cache here
    - verify_env and cold_timeout_secs are shared spec-level fields threaded into
      each ModuleConfig's verify_env and verify_cold_command_timeout_secs

    ModuleConfig fields the wire spec never carried (lock_depth, warm timeout, etc.)
    stay at their dataclass defaults.  Reconstruction is information-preserving for
    all verify-relevant behaviour *when build_merge_verify_spec is the sole producer*:
    it serialises a single spec-level cold_timeout_secs for all modules, so if modules
    originally had distinct per-module cold timeouts the reconstruction is not lossless
    (the spec collapses them).  In practice the merge path uses one config-level value.

    cold_timeout_secs: the 0.0 wire sentinel (emitted by build_merge_verify_spec when
    neither merge_verify_cold_command_timeout_secs nor verify_cold_command_timeout_secs
    is set) maps back to None so that _resolve_verify_timeout falls through the cold
    cascade (module→top-level→warm) exactly as a real local merge run does, instead of
    returning 0.0 and triggering an immediate asyncio.wait_for(..., timeout=0.0)
    TimeoutError.  Positive cold timeouts map verbatim.

    A per-module scope_cargo is not carried; build_merge_verify_spec collapses it
    into the spec-level value (see _carried_scope_cargo).
    """
    return module_config_from_command(
        vc,
        verify_env=spec.verify_env,
        cold_timeout_secs=spec.cold_timeout_secs if spec.cold_timeout_secs > 0 else None,
    )


# ---------------------------------------------------------------------------
# run_merge_verify_on_worktree — host-entry for the CLI verify-merge subcommand
# ---------------------------------------------------------------------------


async def run_merge_verify_on_worktree(
    merge_wt: Path,
    config: OrchestratorConfig,
    spec: MergeVerifySpec,
    *,
    merge_sha: str = '',
    task_id: str | None = None,
    run_scoped: Callable[..., Awaitable[VerifyResult]] | None = None,
    run_unscoped: Callable[..., Awaitable[Any]] | None = None,
) -> VerifyResult:
    """Run the combined merge-verify bundle at a materialized worktree.

    Reconstructs per-module ModuleConfig objects from the wire spec, then
    delegates to LocalRunner.run_merge_verify (the same bundle the merge queue
    runs), providing fidelity by construction (PRD §A Invariant 1 / D2).

    The reconstructed set is ALSO installed as the config's module registry
    (task 4536), so ``config.module_configs_or_empty`` and the positionally
    passed *module_configs* cannot disagree on this leg — whichever of the two
    a downstream consumer happens to read (``effective_merge_module_configs``
    reads the registry; ``run_scoped_verification`` is handed the list), it
    sees the DISPATCHER's set rather than the remote host's own discovery walk.

    Args:
        merge_wt: Path to the detached worktree at the merge SHA.
        config:   OrchestratorConfig for the host project.
        spec:     Deserialized MergeVerifySpec from the --spec CLI flag.
        merge_sha: The commit SHA being verified (threaded into telemetry).
        task_id:  Optional task ID for logging/telemetry.
        run_scoped:   Injected callable for scoped verification (default: real global).
        run_unscoped: Injected callable for unscoped typecheck gate (default: real global).
    """
    # Deferred imports break the merge_queue↔verify_runner module-level cycle
    # (merge_queue imports verify_runner at module level; a module-level import of
    # merge_queue here would re-introduce the cycle). Defaults are wired in step-6.
    if run_scoped is None:
        from orchestrator.verify import run_scoped_verification  # type: ignore[attr-defined]
        run_scoped = run_scoped_verification
    if run_unscoped is None:
        from orchestrator.merge_lane.worker import _run_unscoped_typechecks
        run_unscoped = _run_unscoped_typechecks

    # module_configs is reconstructed from spec.verify_commands (which carries
    # type_check_command per module).  build_merge_verify_spec — the sole spec producer
    # — copies mc.type_check_command into *both* verify_commands and
    # unscoped_typecheck.commands, so the typecheck gate's module_configs are correct.
    # If any future producer emits a spec where those two lists diverge (verify_commands
    # lacks type_check_command while unscoped_typecheck.commands carries it), the unscoped
    # gate would silently become a no-op.  Adding a new spec producer must maintain that
    # invariant or reconstruct module_configs from spec.unscoped_typecheck instead.
    module_configs = [_module_config_from_command(vc, spec) for vc in spec.verify_commands]
    task_files = tuple(spec.task_files) if spec.task_files is not None else None

    # Fix (a), task 2822 — the merge-deciding profile rides the spec, so the
    # host's own --config can no longer narrow it; task 6127 — nor skip the
    # dispatcher's cold-venv pre-provision; task 7465 — nor decide cargo scope
    # or the config-only full-gate backstop.
    config = apply_spec_to_host_config(
        config,
        verify_env=spec.verify_env,
        global_verify_command=spec.global_verify_command,
        module_configs=module_configs,
        field_overrides=_spec_field_overrides(spec, config),
        git_field_overrides=_spec_git_field_overrides(spec),
        verify_cold_preprovision_command=spec.verify_cold_preprovision_command,
    )

    runner = LocalRunner(
        merge_wt,
        config,
        module_configs,
        task_files,
        run_scoped=run_scoped,
        run_unscoped=run_unscoped,
        task_id=task_id,
        # A runner reaches no registry: it decides against the view its
        # dispatcher shipped, and reports its units for the dispatcher to record (A5).
        verify_cache=await CacheAccess.on_runner(spec.verify_cache),
    )
    result = with_cache_report(await runner.run_merge_verify(merge_sha, spec))
    # The reports live in merge_wt, which the CLI reaps after this returns.
    return dataclasses.replace(result, case_timings=await asyncio.to_thread(case_timings_of, result.junit_reports))


def _spec_field_overrides(spec: MergeVerifySpec, config: OrchestratorConfig) -> dict[str, Any]:
    """The top-level OrchestratorConfig fields the spec decides; a None scope_cargo is not
    carried, and a shipped view pins the merge role's cache mode in place of the host's."""
    overrides: dict[str, Any] = {
        'merge_verify_workspace': spec.merge_verify_workspace,
        'merge_verify_breadth': spec.merge_verify_breadth,
    }
    if spec.scope_cargo is not None:
        overrides['scope_cargo'] = spec.scope_cargo
    if spec.verify_cache is not None:
        overrides['verify_cache'] = config.verify_cache.with_mode('merge', spec.verify_cache.mode)
    return overrides


def _spec_git_field_overrides(spec: MergeVerifySpec) -> dict[str, Any]:
    """The GitConfig leaves the spec decides, as fresh lists (strict validation rejects a tuple)."""
    if spec.merge_config_only_full_gate_globs is None:
        return {}
    return {'merge_config_only_full_gate_globs': list(spec.merge_config_only_full_gate_globs)}


# ---------------------------------------------------------------------------
# RunnerUnavailable — the remote host produced no usable verdict
# ---------------------------------------------------------------------------


class RunnerUnavailable(Exception):
    """Raised by RemoteRunner when the remote host produced no usable verdict.

    ``kind`` (``remote_gate.RunnerUnavailableKind``) says why, classed by
    ``remote_gate.classify_remote_exit`` for a failed command: ``transport``
    (the host was not reached: ssh rc 255, an ssh connect failure on a push, a
    local spawn error), ``gate`` (the host was reached but could not produce a
    ready, handshake-passing gate, or a command failed there), ``unparseable``
    (stdout is not JSON), ``wire_shape`` (a gate identity or a verdict of the
    wrong shape — a contract skew between the two hosts), or ``no_verdict`` —
    the ONE parseable outcome that raises: a result whose summary records no
    verdict (``verify.is_no_verdict_summary``), whose output (stderr, streams,
    summary and a no-verdict record) is archived before the raise when the
    caller gave an archive root.  Every other parseable
    VerifyResult is returned — even passed=False or timed_out=True (PRD §A
    Invariant 5).

    ``identity`` carries both gate identities when a handshake mismatched.
    """

    def __init__(
        self,
        *args: object,
        kind: RunnerUnavailableKind = 'transport',
        identity: GateIdentityPair | None = None,
    ) -> None:
        super().__init__(*args)
        if kind not in get_args(RunnerUnavailableKind):
            raise ValueError(
                f'RunnerUnavailable kind must be one of {get_args(RunnerUnavailableKind)}, '
                f'got {kind!r}'
            )
        self.kind: RunnerUnavailableKind = kind
        self.identity = identity


# Where a pool or drift check reports a remote it could not use, so the merge
# worker benches it by kind (design D6).
RunnerUnavailableSink = Callable[[str, RunnerUnavailable], None]


class ConcurrentDispatchError(RuntimeError):
    """A second dispatch reached a RemoteRunner that already has one in flight.

    A HostLease grants exclusive use of its RemoteRunner (PRD §4.3), so this
    is a broken invariant — a bug, never a fallback signal, and deliberately
    not a RunnerUnavailable, which callers read as a host outage.
    """


# ---------------------------------------------------------------------------
# VerifyRunner protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class VerifyRunner(Protocol):
    """Host-agnostic runner that executes a combined merge-verify bundle.

    Implementations: LocalRunner (this module), RemoteRunner (γ/δ).
    """

    name: str
    is_local: ClassVar[bool]

    async def health(self) -> bool:
        """Return True when this runner is reachable and healthy."""
        ...

    async def run_merge_verify(
        self,
        merge_sha: str,
        spec: MergeVerifySpec,
    ) -> VerifyResult:
        """Run the full combined merge-verify bundle and return a VerifyResult."""
        ...


# ---------------------------------------------------------------------------
# LocalRunner
# ---------------------------------------------------------------------------


class LocalRunner:
    """Wraps the current local verify path (run_scoped_verification + _run_unscoped_typechecks).

    The verify callables are injected at construction time so that:
    1. Existing test patches on 'orchestrator.merge_lane.worker.run_scoped_verification'
       keep intercepting (call-time resolution, not import-time binding).
    2. There is no verify_runner → merge_queue module-level import cycle.

    ``run_merge_verify`` runs the combined scoped + unscoped bundle: scoped first,
    unscoped only if scoped passed (short-circuit), unscoped-gate-broken outcomes
    encoded as a sentinel-category VerifyResult so callers can branch byte-identically.
    A narrow verdict skips the unscoped gate: its command set already type-checked what changed.
    """

    name: str = 'local'
    is_local: ClassVar[bool] = True

    def __init__(
        self,
        merge_wt: Path,
        config: OrchestratorConfig,
        module_configs: list[ModuleConfig],
        task_files: tuple[str, ...] | None,
        *,
        run_scoped: Callable[..., Awaitable[VerifyResult]],
        run_unscoped: Callable[..., Awaitable[Any]],
        task_id: str | None = None,
        archive_root: Path | None = None,
        event_store: EventStore | None = None,
        verify_cache: CacheAccess | None = None,
        narrow_gate: NarrowGateDecision | None = None,
    ) -> None:
        """Initialise LocalRunner.

        *archive_root* threads merge-verify logs to ``data/verify-logs/<task_id>/``
        when set.  Default ``None`` preserves byte-identical behaviour for all
        existing constructions and the CLI ``run_merge_verify_on_worktree`` path.
        Policy lives in the caller (merge_queue.py wires the concrete path);
        cold-shadow / drift intentionally leave this ``None`` so they are
        auto-excluded from archival without any extra deny-list logic.

        *event_store* threads the dispatching store into ``run_scoped``'s merge
        gate, so a trivial pass emits ``trivial_pass_escalated`` (INV-1, task 2883).
        It defaults to ``None`` — byte-identical for the CLI
        ``run_merge_verify_on_worktree`` / remote-runner paths, which cannot reach
        the dispatching host's store — mirroring the optional ``archive_root``
        threading above.

        There is deliberately NO *escalation_queue* (task ε).  It fed only the
        merge-flake storm-streak bump, and that side-effect now happens on the
        DISPATCHER, from the ``FlakeSuppression`` the returned ``VerifyResult``
        carries — see ``verify.apply_merge_flake_suppression``.  A LocalRunner
        runs where the WORKTREE is and cannot reach the dispatching host's queue,
        so accepting one here only ever invited re-wiring a side-effect onto the
        host that cannot perform it.

        *verify_cache* joins the scoped verify to the verify-result cache
        (``run_scoped_verification``'s parameter); None leaves it outside.

        *narrow_gate* is this verify's merge gate decision, handed to ``run_scoped`` (docs/narrow-merge-gate.md).
        """
        self._merge_wt = merge_wt
        self._config = config
        self._module_configs = module_configs
        self._task_files = task_files
        self._run_scoped = run_scoped
        self._run_unscoped = run_unscoped
        self._task_id = task_id
        self._archive_root = archive_root
        self._event_store = event_store
        self._verify_cache = verify_cache
        self._narrow_gate = narrow_gate

    async def health(self) -> bool:
        return True

    async def run_merge_verify(
        self,
        merge_sha: str,
        spec: MergeVerifySpec,
    ) -> VerifyResult:
        """Run the combined scoped + unscoped bundle.

        Scoped phase runs first; unscoped gate only runs if scoped passed
        (preserving today's short-circuit). An unscoped-gate-broken outcome is
        encoded into a VerifyResult via a sentinel category so callers can branch
        byte-identically. A passed gate's checked tree rides the result as
        ``typecheck_gate_passed_tree`` (task 10998).

        NOTE: ``spec`` is accepted for VerifyRunner protocol conformance.
        LocalRunner drives execution from its injected callables + live config,
        not from the spec (by design).  RemoteRunner (defined below in this
        module) is now the spec consumer for off-host dispatch — it serialises
        the spec via ``spec_to_json(spec)`` and ships it as the ``--spec``
        argument to ``orchestrator verify-merge`` over ssh.
        """
        narrowing = {} if self._narrow_gate is None else {'narrow_gate': self._narrow_gate}
        scoped = await self._run_scoped(
            self._merge_wt,
            self._config,
            self._module_configs,
            task_files=self._task_files,
            max_retries=0,
            is_merge_verify=True,
            force_workspace=self._config.merge_verify_workspace,
            role='merge',
            task_id=self._task_id,
            archive_root=self._archive_root,
            # INV-1, task 2883 — thread the dispatching store so run_scoped's
            # merge gate (role='merge' AND is_merge_verify) emits
            # trivial_pass_escalated. None for the CLI/remote in-worktree path
            # (run_merge_verify_on_worktree constructs LocalRunner without an
            # event_store), which cannot reach the dispatching host's store —
            # None-safe by construction, mirroring merge-flake suppression.
            event_store=self._event_store,
            verify_cache=self._verify_cache,
            **narrowing,
        )
        if not scoped.passed:
            # PRD task α: single flake-retry gate. Re-run the named failing tests
            # isolated + serial in THIS merge worktree; if they all pass, the red
            # was a CPU-starvation flake — suppress it (returns a PASSED result)
            # so the merge proceeds INTO the unscoped gate below, rather than
            # short-circuiting here.  On a non-confirmation the failing result is
            # returned (merge stays red).  Never raises (fail-closed) —
            # merge_queue.py has no VerifyInfraError handler.  Resolved via the
            # verify module so it stays monkeypatchable.
            #
            # Task ε: the hook takes only what the OBSERVATION needs.  Its two
            # side-effects — the merge_flake_suppressed emit and the INV-4 storm
            # streak — now happen on the DISPATCHER, driven off the
            # FlakeSuppression the returned result carries, because THIS code runs
            # wherever the worktree is and on the remote path that host has no
            # event store and a private copy of the streak counter.
            scoped = await verify.apply_merge_flake_suppression(
                scoped,
                worktree=self._merge_wt,
                config=self._config,
                module_configs=self._module_configs,
            )
            if not scoped.passed:
                return scoped
        if scoped.ran_narrow_gate:
            return scoped

        gate = await self._run_unscoped(
            self._merge_wt,
            self._config,
            self._module_configs,
            block_on_timeout=True,
            task_id=self._task_id,
            executed=scoped,
        )
        if gate.broken:
            failing = gate.failing_subprojects
            timed_out = bool(gate.timed_out_subprojects)
            category = (
                UNSCOPED_TYPECHECK_TIMEOUT_CATEGORY
                if timed_out
                else UNSCOPED_TYPECHECK_FAILED_CATEGORY
            )
            summary = ', '.join(failing)
            return VerifyResult(
                passed=False,
                test_output='',
                lint_output='',
                type_output=gate.detail if hasattr(gate, 'detail') else '',
                summary=summary,
                timed_out=timed_out,
                category=category,
                # Task ε: carry the merge-flake observation through this FRESH
                # result.  The scoped red WAS observed (and possibly suppressed),
                # so the observation must still reach the dispatcher's recorder
                # even though the unscoped gate independently failed the merge.
                # Dropping it here would under-count the ledger and silently
                # disarm the INV-4 streak for exactly the compound failure most
                # likely to occur under load — and would REGRESS an emission that
                # happened inline before the recorder was split out.
                flake_suppression=getattr(scoped, 'flake_suppression', None),
                # The scoped plan did run; the unscoped gate is not one of its units.
                plan=scoped.plan,
                units=scoped.units,
                cache_record=scoped.cache_record,
                cache_mode=scoped.cache_mode,
                junit_reports=scoped.junit_reports,
            )
        checked_tree = getattr(gate, 'checked_tree', None)
        if isinstance(checked_tree, str):
            return dataclasses.replace(scoped, typecheck_gate_passed_tree=checked_tree)
        return scoped


# ---------------------------------------------------------------------------
# RemoteRunner — off-host verify via git push + ssh
# ---------------------------------------------------------------------------


# Archive timestamp format — mirrors verify.py::_archive_stamp.
# Microsecond precision ensures uniqueness across back-to-back ENOSPC retries for
# the same task; the format is still lexicographically sortable.
_STDERR_ARCHIVE_TS_FMT = '%Y%m%dT%H%M%S_%fZ'

# A merge verify carries no attempt id; its archives stem with the same
# fallback the local merge path uses (verify.py::_archive_attempt_id).
_MERGE_ARCHIVE_ATTEMPT_ID = 1

# Shared base ssh options for all four RemoteRunner ssh argv sites (health,
# run_merge_verify dispatch, cancel_verify, probe_clean) — kept in one place
# so the keepalive flags can't drift apart across sites. The two keepalive
# values themselves are imported from verify_cancel, which derives the remote
# watchdog's deadline from them (task 4195), so the transport's dead-peer
# verdict and the watchdog's cannot drift apart either.
_SSH_BASE_OPTS = [
    '-o', 'BatchMode=yes',
    '-o', 'ConnectTimeout=10',
    '-o', f'ServerAliveInterval={SSH_SERVER_ALIVE_INTERVAL}',
    '-o', f'ServerAliveCountMax={SSH_SERVER_ALIVE_COUNT_MAX}',
]

# Linux MAX_ARG_STRLEN less its NUL: the remote shell is handed the whole verify
# command as one -c argument, so a shipped cache view is trimmed to fit it (task 9123).
_MAX_REMOTE_COMMAND_BYTES = 131_072 - 1

# Env probes only: the dispatch sites keep _SSH_BASE_OPTS, because the
# verify-merge ssh child must own its connection for the heartbeat protocol.
# The socket lives in the dispatching user's home, which always exists and is
# not world-writable; %C makes it per host, port and user.  ssh reaps it: the
# master exits 30s after its last session and unlinks it, and the next
# ControlMaster=auto client replaces a stale socket a killed master left.
_SSH_PROBE_OPTS = (
    *_SSH_BASE_OPTS,
    '-o', 'ControlMaster=auto',
    '-o', 'ControlPersist=30',
    '-o', 'ControlPath=~/.df-env-probe-%C',
)

# The same options for git's own ssh transport, as a `git -c` global option, so
# a RemoteRunner push to a sleeping host fails as fast and as batch-safely as
# its ssh commands do instead of riding ~/.ssh/config (task 6565).
GIT_PUSH_SSH_CONFIG = ('-c', f'core.sshCommand=ssh {" ".join(_SSH_BASE_OPTS)}')

# Every tag of the project checkout, to the same name on the runner's git_remote
# (task 11840, RemoteRunner._mirror_tags).
_TAG_MIRROR_REFSPEC = 'refs/tags/*:refs/tags/*'

# Exit status ssh reserves for its OWN errors rather than the remote command's:
# "ssh exits with the exit status of the remote command or with 255 if an error
# occurred" (ssh(1), EXIT STATUS).  A sleeping host, a refused connection, a
# ConnectTimeout and a BatchMode auth failure all land here.
#
# Load-bearing for env probing (task 4537): the probe adapter must tell "the
# host said 127, that tool is not installed there" — a real, reportable
# difference between the hosts — from "we never reached the host at all", which
# is Invariant 5's transport failure and no finding about anything.  Reading
# only rc!=0 conflates them and turns a closed laptop into a full env-skew
# alarm.  See RemoteRunner.env_probe_run.
_SSH_TRANSPORT_ERROR_RC = 255

# A plain (non-login) ssh shell gets sshd's default PATH, which omits the uv
# installer's ~/.local/bin (and its older ~/.cargo/bin).  $HOME expands on the
# REMOTE side, so this is never passed through shlex.quote.
REMOTE_TOOL_PATH_PRELUDE = 'PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"'

# How much of a failed ensure's stderr (git and uv output included) its
# RunnerUnavailable keeps: the cause is at the end, and the message reaches an L1.
_ENSURE_STDERR_TAIL_CHARS = 1500


def _undotted(value: str, what: str) -> str:
    """*value*, refused with a ValueError naming it as *what* when it holds a ``.``.

    ``.`` separates the components of an archive file name
    (``scripts/verify_log_junits.py::ArchiveName``), so a dotted runner name,
    module prefix or segment label would be read as two components and its
    rows attributed to the wrong module.
    """
    if '.' in value:
        raise ValueError(f'{what} {value!r} holds a ".", which separates the components of an archive file name')
    return value


def _safe_name_component(name: str) -> str:
    """*name*, a runner name, made safe as one component of an archive filename.

    Applies the same ``/`` and `` `` → ``_`` replacement as ``_make_infix``
    in verify.py (without the leading dot, which is local-log-specific), and
    refuses a ``.`` (:func:`_undotted`).  Runner names originate from trusted
    operator config, so other path-hostile characters are not expected; this
    single policy ensures remote and local archive filename conventions stay
    aligned.
    """
    return _undotted(name, 'runner name').replace('/', '_').replace(' ', '_')


async def _default_subprocess_run(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
) -> tuple[int, str, str]:
    """Default subprocess helper: (returncode, stdout, stderr), both streams stripped.

    A thin adapter over ``shared.git_async.run_git``, which owns the
    cancellation contract: on any interruption, including one landing
    mid-spawn, the child's whole process group is killed and reaped (task
    6346; this transport's former copy lacked the mid-spawn half, task 7304),
    so a timed-out ``git push`` takes its ssh with it.  ``bounded=False``
    because every caller imposes its own deadline and pushes are long-lived.
    ``pin_c_locale=False`` because the child must see the dispatcher's own
    environment: ssh forwards ``LANG``/``LC_*`` to the verify host.  A missing
    binary or ``cwd`` surfaces as a raw ``FileNotFoundError``, which callers
    class as transport.
    """
    result = await run_git(argv, cwd, bounded=False, pin_c_locale=False)
    return (result.returncode, result.stdout, result.stderr)


def _env_probe_local_cwd() -> str | None:
    """Working directory for a LOCAL env probe: ``$HOME``, or None to inherit.

    An ``ssh <host> '<cmd>'`` probe lands in the remote account's home
    directory, so pinning the local side there keeps a cwd-SENSITIVE resolver
    walking the same shape of tree on both hosts — ``npx`` in particular walks
    up from cwd looking for ``node_modules/.bin``, and the daemon's cwd is the
    project root.  Defence in depth rather than a live fix: measured
    2026-08-29, ``npx pyright --version`` returns 1.1.413 from both the main
    checkout and ``$HOME`` (the checkout's ``node_modules/.bin`` holds only
    ``codex``).  It closes the gap against a future repo-local
    ``node_modules/.bin/pyright``.

    Returns None — meaning "inherit the parent's cwd" — when ``$HOME`` is not
    an existing directory, so a HOME-less daemon degrades to today's behaviour
    instead of raising FileNotFoundError out of every probe (which
    ``_probe_run_safe`` would then normalise to a bogus rc=127 on the LOCAL
    side only, i.e. manufacture exactly the divergence this seam exists to
    prevent).
    """
    home = os.path.expanduser('~')
    return home if os.path.isdir(home) else None


async def env_probe_local_run(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
) -> tuple[int, str, str]:
    """LOCAL env-probe seam — :func:`_default_subprocess_run` under the VERIFY env.

    Same contract as ``_default_subprocess_run`` — ``(argv, *, cwd=None) ->
    (rc, stdout, stderr)`` with both streams decoded and stripped, and a raw
    OSError for an absent binary (``_probe_run_safe`` normalises that to
    rc=127, unchanged) — differing only in WHERE it runs: the env comes from
    ``verify._target_subprocess_env``, and cwd defaults to
    :func:`_env_probe_local_cwd`.

    WHY, measured rather than asserted.  The orchestrator daemon is started by
    systemd as ``uv run --frozen --project orchestrator ...``
    (``scripts/orchestrator-dark-factory.service``), and ``/proc/<pid>/environ``
    of the live unit carries ``VIRTUAL_ENV=<root>/.venv`` with PATH fronted by
    ``<root>/.venv/bin``.  ``_default_subprocess_run`` passes no ``env=`` at
    all, so a probe issued through it inherits that verbatim and a bare
    ``python3`` resolves ``<root>/.venv/bin/python3`` — Python 3.13.9 on this
    workstation — while ``/usr/bin/python3`` is 3.12.3.  Every REAL local
    verify command is spawned through ``_target_subprocess_env`` (see
    ``verify.py``, which strips ``VIRTUAL_ENV`` and drops the venv ``bin`` from
    PATH), and the remote half of the fingerprint runs in a non-login ssh
    shell; both resolve 3.12.3.  Probing under the daemon's own environ
    therefore measures the DAEMON's activation, not the verify environment the
    detector exists to compare.

    Why the seam is fixed rather than the offending probe dropped: the
    resulting 3.13.9-vs-3.12.3 report is a blocking L1, and ``check_env``
    dedups on ``has_open_l1(_ENV_DRIFT_SENTINEL,
    category=_ENV_DIVERGENCE_CATEGORY)``.  A false alarm left open therefore
    SUPPRESSES the genuine env-divergence alarm until a human resolves it —
    the same masking failure the RunnerUnavailable/INCONCLUSIVE handling
    exists to prevent, and one that dropping ``python3`` would leave latent
    for every future probe an operator declares.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=cwd if cwd is not None else _env_probe_local_cwd(),
        env=_target_subprocess_env(None),
    )
    stdout_b, stderr_b = await proc.communicate()
    return (
        proc.returncode or 0,
        stdout_b.decode().strip(),
        stderr_b.decode().strip(),
    )


#: Ceiling on the teardown join of the stdin-heartbeat writer thread in
#: :func:`_default_ssh_heartbeat_run`.  A WEDGE DETECTOR, not a cadence: the
#: writer's only blocking operation is a ``threading.Event.wait`` that ``stop()``
#: ends within one GIL switch, and its write end is non-blocking so ``os.write``
#: can never park on a full pipe — so 5.0s is ~6x the ~0.85s worst single-gap
#: additive scheduling delay measured at loadavg 113-178 (recorded in the
#: ROW_WATCHDOG banner of ``orchestrator/tests/_verify_boundary_ceilings.py``)
#: and is never reached in practice.
#:
#: WHO PAYS THE WAIT: not the event loop.  ``Thread.join`` is synchronous, and
#: the coroutine that tears the writer down runs on the orchestrator's single
#: shared loop — the loop whose 14.8-16.1s stalls are why the beat moved to a
#: thread in the first place.  Joining inline would hand that loop a fresh
#: self-inflicted stall of up to this bound, so the join is awaited through
#: ``asyncio.to_thread``: a wedged writer costs its own dispatch's teardown and
#: nothing else.
#:
#: Bounded at all, rather than a bare ``join()``, because an unbounded one would
#: let a single pathological writer hold a merge-lane dispatch open forever —
#: the failure class this protocol exists to remove, re-introduced at the other
#: end.  Giving up is safe: the thread is ``daemon=True`` so it cannot block
#: interpreter shutdown, and it still closes its own fd in its own ``finally``
#: whenever it does finish, so that fd can never be closed out from under a
#: reused descriptor.
HEARTBEAT_STOP_JOIN_SECS: float = 5.0

#: Pause before the one plain retry of a refused push that may have lost a ref
#: lock race to another role (``RemoteRunner.publish_sha``, ``RemoteRunner._mirror_tags``).
_REFUSED_PUSH_RETRY_DELAY_SECS: float = 1.0


async def _default_ssh_heartbeat_run(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    heartbeat_interval: float = HEARTBEAT_INTERVAL_SECS,
    start_heartbeat=start_stdin_heartbeat,
) -> tuple[int, str, str]:
    """Default ssh-dispatch subprocess helper — like :func:`_default_subprocess_run`,
    plus a stdin heartbeat (connection-death protocol, PRD §8.1).

    Opens *argv* on the read end of a pipe this coroutine owns (unlike
    :func:`_default_subprocess_run`, whose stdin is unset/inherited) and beats
    one ``verify_cancel.HEARTBEAT_TOKEN`` down the write end every
    *heartbeat_interval* seconds for the full duration of the call.  This is
    the dispatcher half of the connection-death protocol: the remote
    verify-merge watchdog (``verify_cancel.run_stdin_watchdog``) fires if beats
    stop arriving, tying the remote build's lifetime to this ssh child's
    lifetime.

    The beat is written from a dedicated OS thread
    (``verify_cancel.start_stdin_heartbeat``), NOT an asyncio task on this
    coroutine's loop.  That loop is the orchestrator's single shared one —
    scheduler, agent dispatch, merge worker, uvicorn escalation server — and a
    producer scheduled behind its stalls stops beating for exactly as long as
    the stall lasts, which the remote correctly reads as a dead channel.
    Owning a raw pipe is what makes the thread possible: ``proc.stdin`` would
    be a loop-bound ``StreamWriter`` whose ``write``/``drain`` must not be
    called from another thread, and routing through ``call_soon_threadsafe``
    would put the write back on the very loop whose stalls are the defect.

    That raw stdin fd is also why this keeps its own spawn instead of adapting
    ``shared.git_async.run_git`` as :func:`_default_subprocess_run` does:
    ``run_git`` only feeds a one-shot ``input_text`` through ``communicate()``
    and then closes stdin.  So its kill-the-group-on-cancel contract does not
    cover this child.  A cancelled dispatch is ended by the connection-death
    protocol instead: stopping the writer closes ``write_fd``, and the remote
    watchdog fires on that EOF.

    A failed beat never raises out of the writer nor alters the returned
    ``(rc, stdout, stderr)``; ``verify_cancel.run_stdin_heartbeat`` names each
    suppressed error and why it is benign.

    The writer is stopped and joined before this returns, so it can never
    outlive its dispatch; the join is bounded by
    :data:`HEARTBEAT_STOP_JOIN_SECS` and is awaited OFF this loop (see that
    constant: joining inline would re-create, in the teardown, exactly the
    loop stall the beat was moved to a thread to survive).
    *start_heartbeat* is injectable
    (default ``verify_cancel.start_stdin_heartbeat``) so tests can observe the
    writer's lifetime, mirroring this module's ``run`` / ``ssh_run`` /
    ``id_factory`` seams.

    Deliberately does NOT use ``proc.communicate()`` (task 2309 boundary gate,
    SS9 Row 6): ``communicate()`` unconditionally calls its internal
    ``_feed_stdin(input)`` helper whenever ``self.stdin is not None`` — true
    whenever this coroutine opens with ``stdin=PIPE``, as it once did — and
    ``_feed_stdin`` closes ``proc.stdin`` right after (a no-op) write/drain,
    even when ``input`` is ``None``.  That closes the connection-death channel
    within milliseconds of spawn, racing the heartbeat writer so real
    heartbeats never reach the child — confirmed via a real child that reports
    back exactly what it read from stdin (a plain ``readline()``-based check
    is fooled: EOF unblocks a blocking read the same as a real newline would,
    so it can't tell "closed" from "heartbeat delivered").  Reading the
    streams directly (mirroring ``communicate()``'s own
    ``gather(...); await self.wait()`` shape, minus the stdin feed/close) kept
    the channel open for the full duration instead.

    Task 4195 changed that paragraph's premise without changing its
    conclusion: with ``stdin=<raw fd>`` ``proc.stdin`` is ``None``, so
    ``_feed_stdin`` never fires and ``communicate()`` is technically safe here
    again.  The direct read is retained anyway, and the record above kept,
    because reverting to ``stdin=PIPE`` is the single edit that would silently
    re-arm the defect — this paragraph is the only thing standing in its way.
    """
    # Ordering is load-bearing.  The writer is started BEFORE the spawn so that
    # exactly ONE owner exists for write_fd on every path: if
    # create_subprocess_exec raises, the outer finally stops the thread, which
    # closes the fd in its own finally, and nothing leaks.  start_stdin_heartbeat
    # puts the write end in non-blocking mode itself, so a full pipe raises
    # BlockingIOError in the writer (skipping one beat) instead of parking that
    # thread forever and wedging the teardown join below.
    read_fd, write_fd = os.pipe()
    heartbeat = start_heartbeat(write_fd, interval=heartbeat_interval)
    try:
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=read_fd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )
        finally:
            # The child holds its own dup.  A reader left open in the parent
            # would stop a dead child's pipe from ever raising BrokenPipeError
            # — the signal the writer's suppression is built around.
            os.close(read_fd)
        # stdout=PIPE/stderr=PIPE above guarantees these are populated; an
        # explicit check (rather than a bare assert) keeps the guard live
        # under `python -O`, which strips asserts.
        stdout_r, stderr_r = proc.stdout, proc.stderr
        if stdout_r is None or stderr_r is None:
            raise RuntimeError(
                'asyncio subprocess missing stdout/stderr pipes despite stdout=PIPE, '
                'stderr=PIPE'
            )
        stdout_b, stderr_b = await asyncio.gather(stdout_r.read(), stderr_r.read())
        await proc.wait()
    finally:
        # The writer owns write_fd and closes it as it exits; that close is what
        # delivers EOF to the remote's watchdog.  stop() is synchronous and
        # instant; the join that follows is not, so it is paid on a worker
        # thread — this coroutine's loop is the shared one (see
        # HEARTBEAT_STOP_JOIN_SECS).  A CancelledError raised at that await
        # during shutdown is harmless: stop() has already been signalled, the
        # thread is daemon=True, and it closes its own fd in its own finally.
        heartbeat.stop()
        await asyncio.to_thread(heartbeat.thread.join, HEARTBEAT_STOP_JOIN_SECS)

    return (
        proc.returncode or 0,
        stdout_b.decode().strip(),
        stderr_b.decode().strip(),
    )


RemoteVerifySubcommand = Literal['verify-merge', 'verify-task']
# The single home of the remote verify process pattern.
REMOTE_VERIFY_PROCESS_PATTERN: str = '|'.join(get_args(RemoteVerifySubcommand))


def remote_verify_process_pattern(request_id: str) -> str:
    """The pgrep pattern of request *request_id*'s remote verify, of either subcommand.

    The subcommand alternation keeps a ``cancel-verify --request-id <id>`` from
    matching, and the ``)`` after it keeps the probing command line from matching
    itself.  The id must end at a space or the line's end, so no id matches a
    longer one it prefixes.  A dispatch puts ``--request-id`` ahead of the
    unbounded ``--spec`` JSON, so the id lies inside the first 4096 bytes of the
    command line that procps 3.3's ``pgrep -f`` reads.
    """
    return f'({REMOTE_VERIFY_PROCESS_PATTERN}) .*--request-id {request_id}( |$)'


CANCEL_PROBE_ATTEMPTS = 10
CANCEL_PROBE_INTERVAL_SECS = 1.0


async def poll_until_clean(
    probe: Callable[[], Awaitable[bool]],
    *,
    attempts: int = CANCEL_PROBE_ATTEMPTS,
    interval: float = CANCEL_PROBE_INTERVAL_SECS,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> bool:
    """Await *probe* up to *attempts* times, *interval* apart, until it reads clean.

    The one cancel-probe policy, for a failed cancel's merge PARK and its task
    bench alike.  No sleep follows the last probe.
    """
    for attempt in range(attempts):
        if await probe():
            return True
        if attempt < attempts - 1:
            await sleep(interval)
    return False


@dataclass(frozen=True)
class _DispatchOutcome:
    result: VerifyResult
    ssh_stderr: str
    duration_ms: int


@dataclass(frozen=True)
class _RemoteArchiveTarget:
    """Where one remote verify's artefacts go: ``<root>/<task_id>/attempt-<attempt_id>.remote-<name>...``."""

    root: Path
    task_id: str
    attempt_id: int
    role: Literal['merge', 'task']


def _no_verdict_record_payload(
    runner_name: str,
    ssh_host: str,
    sha: str,
    archive: _RemoteArchiveTarget,
    outcome: _DispatchOutcome,
) -> dict[str, Any]:
    """A remote NO-VERDICT's audit record: the host, the verified sha and what the wire said.

    It carries no ``passed`` key, so it cannot be read as a red.
    """
    result = outcome.result
    return {
        'sha': sha,
        'runner': runner_name,
        'ssh_host': ssh_host,
        'task_id': archive.task_id,
        'attempt_id': archive.attempt_id,
        'role': archive.role,
        'summary': result.summary,
        'category': result.category,
        'cause_hint': result.cause_hint,
        'timed_out': result.timed_out,
        'duration_ms': outcome.duration_ms,
        'failing_test_ids': result.failing_test_ids,
        'skipped_test_ids': result.skipped_test_ids,
    }


def _merge_pass_summary_payload(
    runner_name: str,
    spec: MergeVerifySpec,
    result: VerifyResult,
    merge_sha: str,
    duration_ms: int,
) -> dict[str, Any]:
    """A remote merge GREEN's audit record: SCOPE (read from the spec, the single
    source of truth after task 2822 fix a — not the host config), RESULT and TIMING."""
    return {
        'merge_sha': merge_sha,
        'runner': runner_name,
        'passed': result.passed,
        'category': result.category,
        'duration_ms': duration_ms,
        'scope': {
            'task_files': list(spec.task_files) if spec.task_files is not None else None,
            'merge_verify_workspace': spec.merge_verify_workspace,
            'merge_verify_breadth': spec.merge_verify_breadth,
        },
    }


def _task_pass_summary_payload(
    runner_name: str,
    spec: TaskVerifySpec,
    result: VerifyResult,
    duration_ms: int,
) -> dict[str, Any]:
    """A remote task GREEN's audit record: identity, RESULT, TIMING and the spec's SCOPE."""
    return {
        'tip_sha': spec.tip_sha,
        'task_id': spec.task_id,
        'attempt_id': spec.attempt_id,
        'runner': runner_name,
        'passed': result.passed,
        'category': result.category,
        'duration_ms': duration_ms,
        'scope': {
            'task_files': list(spec.task_files),
            'force_workspace': spec.force_workspace,
            'scope_cargo': spec.scope_cargo,
            'modules': [vc.prefix for vc in spec.verify_commands],
        },
    }


# What a runner_synced event says was brought current (event_store.py::EventType.runner_synced).
_SyncedKind = Literal['gate_checkout', 'project_main_mirror', 'project_tag_mirror']


class RemoteRunner:
    """Runs a verify on a remote host via git push + ssh, in a gate built from this process's sha.

    The remote host must have the ``orchestrator`` host shim on PATH, honouring
    ``ORCH_GATE_BIN`` (design D3).  Every dispatch goes through ``_dispatch``
    (PRD §4.3), which first ensures the remote holds an immutable gate checkout
    of ``deployed_sha`` that answers this process's identity
    (:meth:`ensure_gate`, design D2), then runs the verify through that gate's
    binary.  The spec is shipped over ssh as a shlex-quoted JSON argument;
    stdout is parsed as a VerifyResult via result_from_json.

    A host that produces no usable verdict raises RunnerUnavailable, its
    ``kind`` classed by ``remote_gate.classify_remote_exit`` (design D5); any
    other parseable VerifyResult is returned unchanged, even passed=False or
    timed_out=True (PRD §A Invariant 5).

    Every dispatch mirrors the project's tags to its git remote
    (:meth:`_mirror_tags`) before pushing the verified sha as
    ``refs/merge-verify/<request_id>``, which is pruned best-effort on return
    (step-10).
    """

    is_local: ClassVar[bool] = False

    def __init__(
        self,
        name: str,
        ssh_host: str,
        git_remote: str,
        cwd: str | Path,
        *,
        df_remote_checkout: str,
        gate_checkouts_path: str,
        deployed_sha: DeployedSha,
        code_checkout: str | Path | None = None,
        config_path: str | None = None,
        main_branch: str | None = None,
        run: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
        ssh_run: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
        heartbeat_interval: float | None = None,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        if not posixpath.isabs(gate_checkouts_path):
            raise ValueError(
                f'RemoteRunner {name!r}: gate_checkouts_path must be absolute, '
                f'got {gate_checkouts_path!r}'
            )
        self.name = _undotted(name, 'runner name')
        self._ssh_host = ssh_host
        self._git_remote = git_remote
        self._cwd = cwd
        self._config_path = config_path
        self._main_branch = main_branch
        # The remote Dark-Factory repository gate checkouts are cloned from;
        # _git_remote/_cwd are the PROJECT checkout the verified sha travels to.
        self._df_remote_checkout = df_remote_checkout
        self._gate_root = gate_checkouts_path
        # Task 6565: the commit this process's wire path was imported from, the
        # sha every gate this runner uses is built from.
        self.deployed_sha = deployed_sha
        self._gate_bin = posixpath.join(
            gate_checkouts_path, deployed_sha.sha, '.venv', 'bin', 'orchestrator',
        )
        resolved_checkout = code_checkout if code_checkout is not None else resolve_code_checkout()
        if resolved_checkout is None:
            raise ValueError(
                f'RemoteRunner {name!r}: no git checkout holds this orchestrator code, '
                f'so the deployed sha {deployed_sha.sha} cannot be published to the gate'
            )
        self._code_checkout = resolved_checkout
        # The sha the last successful ensure found or built, for runner_stale's
        # remote_head when a later ensure has to build again.
        self._ensured_sha: str | None = None
        self._run = run if run is not None else _default_subprocess_run
        # γ: connection-death heartbeat-watchdog (PRD §8.1). The ssh dispatch is
        # load-bearing (it's the call that blocks for the whole remote build), so
        # it is routed through a PARALLEL self._ssh_run seam rather than overloading
        # self._run (shared by git push/rev-parse/delete, which return only after
        # completion with no stdin hook). Resolution order: injected ssh_run ->
        # injected run (back-compat: existing tests inject only `run` and expect
        # it to serve ssh too) -> heartbeat default (production).
        self._heartbeat_interval = heartbeat_interval or HEARTBEAT_INTERVAL_SECS
        if ssh_run is not None:
            self._ssh_run = ssh_run
        elif run is not None:
            self._ssh_run = run
        else:
            async def _heartbeat_ssh_run(argv, *, cwd=None):
                return await _default_ssh_heartbeat_run(
                    argv, cwd=cwd, heartbeat_interval=self._heartbeat_interval,
                )
            self._ssh_run = _heartbeat_ssh_run
        self._id_factory = id_factory if id_factory is not None else (lambda: uuid.uuid4().hex)
        # Optional test-instrumentation hook: tests may assign a list to this
        # attribute so they can inspect all subprocess argv lists after the fact.
        self._calls: list[list[str]] = []
        # The main tip the best-effort main-mirror push last delivered.  The
        # merge worker caches its runners for the process lifetime
        # (_ensure_host_allocator), so the push fires once per new main tip.
        self._last_pushed_main_sha: str | None = None
        # β: the in-flight request-id, so cancel_verify() can issue a targeted cancel.
        # One slot: claimed by _dispatch before its first await, cleared when it unwinds.
        self._inflight_request_id: str | None = None
        # The request cancel_verify() last signalled: its verify then dies by
        # this dispatcher's hand, which says nothing about the host.
        self._cancelled_request_id: str | None = None
        # The request whose verify ssh has started: the only one with a remote process to kill.
        self._verify_started_request_id: str | None = None

    async def health(self) -> bool:
        """Best-effort health probe: ``ssh <host> true``.

        Returns True when rc == 0, False otherwise.  Never raises.
        BatchMode=yes prevents interactive password prompts; ConnectTimeout=10
        bounds the TCP-connect wait so a down host is detected quickly; the
        ServerAlive keepalive options (task 2362) bound a mid-session stall too.
        """
        try:
            rc, _, _ = await self._run(
                ['ssh', *_SSH_BASE_OPTS, self._ssh_host, 'true']
            )
            return rc == 0
        except Exception:
            return False

    async def ensure_gate(
        self, *, event_store: Any = None, task_id: str | None = None,
    ) -> EnsureReport:
        """Make the remote hold a ready gate of the deployed sha that answers this process's identity.

        Publishes the sha (:meth:`publish_sha`), then runs
        ``remote_gate/ensure-gate.sh`` over ssh in one round trip bounded by
        ``ENSURE_CLIENT_TIMEOUT_SECS``, and compares the identity the gate
        reports with this process's own (design D2/D3).  Every failure raises
        RunnerUnavailable before any verify is spent: a failed command is classed
        by ``classify_remote_exit``; a timeout or a malformed reply is 'gate'; an
        identity mismatch is 'wire_shape' carrying both identities.  When the
        remote had to build the gate, ``runner_stale`` and then ``runner_synced``
        (kind 'gate_checkout') are emitted to the None-safe *event_store*.
        """
        await self.publish_sha()
        report = self._parse_ensure_reply(await self._run_ensure_script())
        pair = GateIdentityPair(
            local=local_gate_identity(self.deployed_sha.sha), remote=report.identity,
        )
        if not pair.matches:
            raise RunnerUnavailable(self._handshake_mismatch_text(pair), kind='wire_shape', identity=pair)
        if report.built:
            self._announce_gate_built(event_store, task_id)
        self._ensured_sha = self.deployed_sha.sha
        return report

    async def publish_sha(self) -> None:
        """Push the deployed sha to the remote source repo as ``refs/gate/<sha>`` (design D2).

        The push names the remote by URL, so it reaches the Dark-Factory repo
        the gates are cloned from whatever this runner's project remote is, and
        it delivers a sha origin has never seen.  Near-free when the remote
        already holds the objects.

        ensure-gate.sh deletes ``refs/gate/<sha>`` after every ensure, so two
        roles publishing one sha collide on ``cannot lock ref`` (classed gate).
        A non-transport failure is retried once: the retry finds the ref present
        or absent, and a real refusal fails twice.
        """
        sha = self.deployed_sha.sha
        target = f'{self._ssh_host}:{self._df_remote_checkout}'
        refspec = f'{sha}:refs/gate/{sha}'
        try:
            await self._push(target, refspec, cwd=self._code_checkout)
        except RunnerUnavailable as exc:
            if exc.kind == 'transport':
                raise
            logger.info(
                'RemoteRunner %r: publish of gate sha %s refused, retrying once: %s',
                self.name, sha, exc,
            )
            await asyncio.sleep(_REFUSED_PUSH_RETRY_DELAY_SECS)
            await self._push(target, refspec, cwd=self._code_checkout)

    async def reap_idle_gates(self) -> ReapReading | None:
        """Read the remote's reap stamp, then launch ``remote_gate/reap-gates.sh`` detached; never raises.

        Both happen in one ssh round trip, the stamp probe first, so the
        reading is of the run the PREVIOUS launch started.  Only the launch is
        awaited: the script runs on after ssh returns, so no lease or verify
        ever waits on it.  None means the round trip itself failed, so the host
        gave no reply.  ssh's exit status is the launch's, not the probe's, so
        a probe that failed shows only as a reply that does not parse: that is
        a :class:`ReapStampUnreadable` carrying ssh's stderr.  Both are logged.
        """
        probe = self._gate_root_command(reap_stamp_script_text(), 'reap-stamp')
        script = self._gate_root_command(reap_script_text(), 'reap-gates')
        # `;`, never `&&`: `a && b &` backgrounds the whole list in a subshell
        # that keeps ssh's stdout open, so ssh would wait for the reaper.
        remote_cmd = f'{probe}; {REMOTE_TOOL_PATH_PRELUDE} nohup {script} </dev/null >/dev/null 2>&1 &'
        try:
            async with asyncio.timeout(_SSH_PROBE_TIMEOUT_SECS):
                rc, stdout, stderr = await self._run(['ssh', *_SSH_BASE_OPTS, self._ssh_host, remote_cmd])
        except OSError as exc:
            logger.warning('RemoteRunner %r: gate reaper launch failed: %r', self.name, exc)
            return None
        if rc != 0:
            logger.warning(
                'RemoteRunner %r: gate reaper launch exited %d: %s', self.name, rc, stderr,
            )
            return None
        path = posixpath.join(self._gate_root, REAP_STAMP)
        try:
            return parse_reap_stamp(stdout, path=path)
        except GateReplyError as exc:
            logger.warning(
                'RemoteRunner %r: gate reap stamp unreadable: %s; ssh stderr: %s',
                self.name, exc, stderr.strip() or '(empty)',
            )
            return ReapStampUnreadable(path=path, error=str(exc), stderr=stderr)

    def _gate_root_command(self, script_text: str, name: str) -> str:
        """The remote words running *script_text* as ``$0`` *name* against this runner's gate root."""
        return shlex.join(['env', f'GATE_ROOT={self._gate_root}', 'bash', '-c', script_text, name])

    async def _push(self, target: str, *push_args: str, cwd: str | Path) -> None:
        """``git push <target> <push_args...>`` over the bounded ssh transport, or raise RunnerUnavailable.

        Every RemoteRunner push goes through here.  A failure is classed on the
        push channel.  The ssh options make an unreachable or lost host fail
        within about a minute with an ssh client line ('transport'), so a push
        still running after ``ENSURE_CLIENT_TIMEOUT_SECS`` has a live session to
        a host whose receive-pack or hook hung: 'gate', as for ensure-gate's own
        timeout.
        """
        argv = ['git', *GIT_PUSH_SSH_CONFIG, 'push', target, *push_args]
        pushed = ' '.join(push_args)
        try:
            async with asyncio.timeout(ENSURE_CLIENT_TIMEOUT_SECS):
                rc, _, stderr = await self._run(argv, cwd=cwd)
        except TimeoutError as exc:
            # BEFORE the OSError clause: TimeoutError subclasses OSError.
            raise RunnerUnavailable(
                f'git push {target} {pushed} exceeded {ENSURE_CLIENT_TIMEOUT_SECS}s '
                'on a reached host',
                kind='gate',
            ) from exc
        except OSError as exc:
            raise RunnerUnavailable(
                f'git push spawn failed: {exc}', kind=classify_remote_exit(None),
            ) from exc
        if rc != 0:
            raise RunnerUnavailable(
                f'git push {target} {pushed} failed (rc={rc}): {stderr}',
                kind=classify_remote_exit(rc, stderr, channel='git_push'),
            )

    async def _run_ensure_script(self) -> str:
        """Run ensure-gate.sh on the remote and return its stdout, or raise RunnerUnavailable."""
        script = ' '.join(shlex.quote(a) for a in (
            'env', f'GATE_ROOT={self._gate_root}', f'SHA={self.deployed_sha.sha}',
            f'SOURCE={self._df_remote_checkout}', 'bash', '-c', ensure_script_text(), 'ensure-gate',
        ))
        argv = ['ssh', *_SSH_BASE_OPTS, self._ssh_host, f'{REMOTE_TOOL_PATH_PRELUDE} {script}']
        try:
            async with asyncio.timeout(ENSURE_CLIENT_TIMEOUT_SECS):
                rc, stdout, stderr = await self._run(argv)
        except TimeoutError as exc:
            # BEFORE the OSError clause: TimeoutError subclasses OSError.
            raise RunnerUnavailable(
                f'ensure-gate on {self._ssh_host!r} exceeded {ENSURE_CLIENT_TIMEOUT_SECS}s',
                kind='gate',
            ) from exc
        except OSError as exc:
            raise RunnerUnavailable(
                f'ssh spawn failed: {exc}', kind=classify_remote_exit(None),
            ) from exc
        if rc != 0:
            remedy = f'; {SHIM_REMEDY}' if shim_suspected(stderr) else ''
            raise RunnerUnavailable(
                f'ensure-gate on {self._ssh_host!r} exited {rc}{remedy}: '
                f'{stderr[-_ENSURE_STDERR_TAIL_CHARS:]}',
                kind=classify_remote_exit(rc),
            )
        return stdout

    def _parse_ensure_reply(self, stdout: str) -> EnsureReport:
        try:
            return parse_ensure_report(stdout)
        except GateReplyError as exc:
            raise RunnerUnavailable(
                f'ensure-gate on {self._ssh_host!r} gave a malformed reply: {exc}', kind='gate',
            ) from exc

    def _handshake_mismatch_text(self, pair: GateIdentityPair) -> str:
        remedy = f'; {SHIM_REMEDY}' if shim_suspected('', pair) else ''
        return (
            f'gate on {self._ssh_host!r} answered code_sha={pair.remote.code_sha} '
            f'wire_fingerprint={pair.remote.wire_fingerprint}, but this dispatcher is '
            f'code_sha={pair.local.code_sha} wire_fingerprint={pair.local.wire_fingerprint}'
            f'{remedy}'
        )

    def _announce_gate_built(self, event_store: Any, task_id: str | None) -> None:
        """The remote lacked a ready gate of the deployed sha and has just built one."""
        if event_store is None:
            return
        sha = self.deployed_sha.sha
        event_store.emit(EventType.runner_stale, task_id=task_id, data={
            'runner': self.name, 'local_head': sha, 'remote_head': self._ensured_sha,
        })
        self._announce_synced(
            event_store, task_id,
            kind='gate_checkout', from_head=self._ensured_sha, to_head=sha, forced=False,
        )

    def _announce_synced(
        self, event_store: Any, task_id: str | None, *,
        kind: _SyncedKind, from_head: str | None, to_head: str | None, forced: bool,
    ) -> None:
        """Emit runner_synced to the None-safe *event_store*: the remote was brought current with this dispatcher."""
        if event_store is None:
            return
        event_store.emit(EventType.runner_synced, task_id=task_id, data={
            'runner': self.name, 'kind': kind,
            'from_head': from_head, 'to_head': to_head, 'forced': forced,
        })

    def _gate_command(self, args: Sequence[str]) -> str:
        """The remote command running ``orchestrator <args>`` through this runner's gate binary.

        The explicit ``env`` word keeps ``ORCH_GATE_BIN=...`` an assignment even
        when shlex has to quote it; the host shim keeps its PATH, its watchdog
        timeout and its invocation log (design D3).
        """
        argv = ['env', f'ORCH_GATE_BIN={self._gate_bin}', 'orchestrator', *args]
        return ' '.join(shlex.quote(a) for a in argv)

    def _config_args(self) -> list[str]:
        return ['--config', self._config_path] if self._config_path else []

    def _verify_command(
        self, subcommand: RemoteVerifySubcommand, sha: str, request_id: str, spec_json: str,
    ) -> str:
        """The remote command running verify *subcommand* of *sha* under *request_id* with *spec_json*."""
        return self._gate_command([
            subcommand, '--sha', sha, '--request-id', request_id, '--spec', spec_json, *self._config_args(),
        ])

    async def _shipped_view(
        self,
        cache: RemoteCache | None,
        role: VerifyRole,
        commands: Sequence[VerifyCommand | None],
        command_carrying: Callable[[ShippedView], str],
    ) -> ShippedView | None:
        """The view of *cache* a *role* verify of *commands* ships, as deep as the remote
        command *command_carrying* it builds still fits one argument; None outside the cache."""
        if cache is None:
            return None
        return await cache.ship(
            role, planned_unit_ids(command for command in commands if command is not None),
            fits=lambda view: len(command_carrying(view).encode()) <= _MAX_REMOTE_COMMAND_BYTES,
        )

    async def _settled(
        self,
        cache: RemoteCache | None,
        view: ShippedView | None,
        role: VerifyRole,
        commands: Sequence[VerifyCommand | None],
        result: VerifyResult,
        *,
        landing_sha: str | None,
    ) -> VerifyResult:
        """*result* once *cache* has backed each replay it claims against the live registry,
        consuming them for *landing_sha* before the verdict returns (I6), carrying the record
        the dispatcher records its greens from (I8), with the never-cache modules of the
        dispatcher's own *commands* refused again. Unchanged outside the cache."""
        if cache is None:
            return result
        settlement = await cache.settle(
            view, role, result.units, result.cache_report,
            never_cache=never_cache_unit_ids(command for command in commands if command is not None),
            landing_sha=landing_sha,
        )
        if not settlement.outcome.backs_every_hit:
            result = self._unbacked(result, role, settlement.outcome)
        return dataclasses.replace(result, cache_record=settlement.record)

    def _unbacked(self, result: VerifyResult, role: VerifyRole, outcome: ConsumeOutcome) -> VerifyResult:
        """*result*, whose replays *outcome* could not back. Only a green rests on its replays:
        a red keeps its verdict. A registry error is the dispatcher's own fault, so the green
        becomes the local no-verdict; a replay of a green no live entry backs is no verdict
        from this host."""
        if not result.passed:
            logger.warning(
                'RemoteRunner %r: red %s verify keeps its verdict; its replays were not backed: %s',
                self.name, role, outcome.reason,
            )
            return result
        if outcome.error is not None:
            return verify.unconsumed_replay_result(result, outcome.reason)
        raise RunnerUnavailable(
            f'{self.name!r} replayed greens its dispatcher cannot back: {outcome.reason}', kind='no_verdict',
        )

    async def run_merge_verify(
        self,
        merge_sha: str,
        spec: MergeVerifySpec,
        *,
        task_id: str | None = None,
        archive_root: Path | None = None,
        event_store: Any = None,
        verify_cache: RemoteCache | None = None,
    ) -> VerifyResult:
        """Run the combined merge-verify bundle on the remote host.

        The best-effort main-mirror push (``_push_main_mirror``) runs first,
        BEFORE the in-flight window opens; then ``_dispatch('verify-merge')``.

        *event_store* (None-safe, mirrors LocalRunner) receives a
        ``runner_synced`` (kind='project_main_mirror') event when the best-effort
        Step-0 main push had to force-mirror a diverged remote main ref, and the
        :meth:`ensure_gate` events when the dispatch had to build the gate.

        When the result has passed=False and both *task_id* and *archive_root*
        are provided, the remote ssh stderr is archived best-effort to
        ``<archive_root>/<task_id>/attempt-1.remote-<name>-<utc_ts>.stderr.log``
        (task 1920).  Symmetrically, when the result has passed=True and both are
        provided, a JSON pass-summary (scope+result+timing) is archived best-effort
        to ``<archive_root>/<task_id>/attempt-1.remote-<name>.pass-summary-<utc_ts>.json``
        (task 2822 fix c) so a remote GREEN is auditable.  Every parsed verdict,
        either colour, also archives its test legs' timings tables as
        ``attempt-1.remote-<name><infix>[.<segment>].timings-<utc_ts>.json``.
        Any archival error is swallowed so the VerifyResult is always returned
        unchanged (PRD §A Invariant 5).

        Raises RunnerUnavailable when the host produced no usable verdict.  A
        ``no_verdict`` first archives, given both *task_id* and *archive_root*,
        its stderr, streams and summary exactly as a red does, plus an
        ``attempt-1.remote-<name>.no-verdict-<utc_ts>.json`` record.
        Returns any other VerifyResult unchanged — even passed=False or
        timed_out=True (PRD §A Invariant 5) — but for the verify-result cache:
        with *verify_cache* the spec ships a view of the dispatcher's registry,
        and the verdict is settled against it (:meth:`_settled`).
        """
        request_id = self._id_factory()
        archive = (
            _RemoteArchiveTarget(archive_root, task_id, _MERGE_ARCHIVE_ATTEMPT_ID, 'merge')
            if archive_root is not None and task_id is not None else None
        )
        commands = (*spec.verify_commands, spec.global_verify_command)
        view = await self._shipped_view(
            verify_cache, 'merge', commands,
            lambda shipped: self._verify_command(
                'verify-merge', merge_sha, request_id, spec_to_json(dataclasses.replace(spec, verify_cache=shipped)),
            ),
        )
        spec = dataclasses.replace(spec, verify_cache=view)
        await self._push_main_mirror(task_id=task_id, event_store=event_store)
        outcome = await self._dispatch(
            merge_sha, 'verify-merge', spec_to_json(spec), request_id=request_id,
            archive=archive, event_store=event_store, task_id=task_id,
        )
        result = outcome.result
        if archive is not None:
            if not result.passed:
                self._archive_remote_output(archive, outcome)
            else:
                # task-2822 fix (c): a remote GREEN is auditable beside the red archives.
                self._archive_record(
                    archive, 'pass-summary',
                    _merge_pass_summary_payload(
                        self.name, spec, result, merge_sha, outcome.duration_ms,
                    ),
                )
        return await self._settled(verify_cache, view, 'merge', commands, result, landing_sha=merge_sha)

    async def run_task_verify(
        self,
        spec: TaskVerifySpec,
        *,
        task_id: str,
        archive_root: Path | None,
        event_store: Any = None,
        verify_cache: RemoteCache | None = None,
    ) -> VerifyResult:
        """Run a task-role verify of ``spec.tip_sha`` on the remote host (PRD §5.2).

        ``_dispatch('verify-task')``, whose tag mirror runs as for a merge;
        there is no main-mirror push.  With
        *archive_root*, a red archives the remote stderr, the
        ``attempt-<spec.attempt_id>.remote-<name>.{test,lint,type}-<stamp>.log``
        streams and their ``.summary-<stamp>.json`` (role 'task'); a green archives
        one ``.pass-summary-<stamp>.json``; either also archives each test leg's
        ``<infix>[.<segment>].timings-<stamp>.json`` table, which is a cost
        record, not a log.  The result's archive_log_paths name exactly those
        log and summary workstation files and worktree_log_paths is emptied, since
        laptop paths mean nothing here.  *task_id* must equal ``spec.task_id``.

        Raises RunnerUnavailable when the host produced no usable verdict.  A
        ``no_verdict`` first archives, with *archive_root*, what a red would
        plus a ``.no-verdict-<stamp>.json`` record.  With *verify_cache* the
        spec ships a view of the dispatcher's registry and the verdict is
        settled against it, consuming nothing (:meth:`_settled`).
        """
        if task_id != spec.task_id:
            raise ValueError(
                f'run_task_verify task_id {task_id!r} disagrees with spec.task_id '
                f'{spec.task_id!r}'
            )
        archive = (
            _RemoteArchiveTarget(archive_root, task_id, spec.attempt_id, 'task')
            if archive_root is not None else None
        )
        request_id = self._id_factory()
        commands = (*spec.verify_commands, spec.global_verify_command)
        view = await self._shipped_view(
            verify_cache, 'task', commands,
            lambda shipped: self._verify_command(
                'verify-task', spec.tip_sha, request_id,
                task_spec_to_json(dataclasses.replace(spec, verify_cache=shipped)),
            ),
        )
        spec = dataclasses.replace(spec, verify_cache=view)
        outcome = await self._dispatch(
            spec.tip_sha, 'verify-task', task_spec_to_json(spec),
            request_id=request_id, archive=archive,
            event_store=event_store, task_id=task_id,
        )
        archived: list[Path] = []
        if archive is not None:
            if not outcome.result.passed:
                archived = self._archive_remote_output(archive, outcome)
            else:
                pass_summary = self._archive_record(
                    archive, 'pass-summary',
                    _task_pass_summary_payload(
                        self.name, spec, outcome.result, outcome.duration_ms,
                    ),
                )
                archived = [pass_summary] if pass_summary is not None else []
        result = dataclasses.replace(
            outcome.result,
            worktree_log_paths=[],
            archive_log_paths=[str(path) for path in archived],
        )
        return await self._settled(verify_cache, view, 'task', commands, result, landing_sha=None)

    async def _push_main_mirror(self, *, task_id: str | None, event_store: Any) -> None:
        """Step 0 (best-effort): push main FIRST so the remote has a fresh view of it.

        Every failure is logged at WARNING and swallowed — a non-fast-forward
        must not abort the verify.  Both pushes go through :meth:`_push`, so they
        share its bounded ssh transport and deadline.

        β dedup: resolve the local main tip via `git rev-parse` (network-free).
        When the resolved sha matches _last_pushed_main_sha the push is skipped —
        the remote already has this main sha, so the push is redundant.

        INV-2 mirror semantics (task 2884, PRD §3.1): a rejected fast-forward
        (typically the remote PROJECT main diverged) is retried ONCE with a force
        refspec, and a forced success emits runner_synced(kind='project_main_mirror').
        A healthy remote never sees a force, so the divergence signal is not
        silently dropped.
        """
        main_branch = self._main_branch
        if not main_branch:
            return
        resolved_main_sha = await self._local_branch_sha(main_branch)
        if resolved_main_sha is not None and resolved_main_sha == self._last_pushed_main_sha:
            return
        refspec = f'{main_branch}:refs/heads/{main_branch}'
        try:
            await self._push(self._git_remote, refspec, cwd=self._cwd)
            forced = False
        except RunnerUnavailable as ff_failure:
            try:
                await self._push(self._git_remote, f'+{refspec}', cwd=self._cwd)
            except RunnerUnavailable as force_failure:
                logger.warning(
                    'RemoteRunner %r: best-effort main push of %r to %r failed '
                    '(FF: %s; force: %s) — continuing with merge-sha push',
                    self.name, main_branch, self._git_remote, ff_failure, force_failure,
                )
                return
            forced = True
        prior_main_sha = self._last_pushed_main_sha
        if resolved_main_sha is not None:
            self._last_pushed_main_sha = resolved_main_sha
        if forced:
            self._announce_synced(
                event_store, task_id, kind='project_main_mirror',
                from_head=prior_main_sha, to_head=resolved_main_sha, forced=True,
            )

    async def _local_branch_sha(self, branch: str) -> str | None:
        """*branch*'s local tip by a network-free ``git rev-parse``, or None when unreadable."""
        try:
            rc, stdout, _ = await self._run(['git', 'rev-parse', branch], cwd=self._cwd)
        except OSError:
            return None
        return (stdout.strip() or None) if rc == 0 else None

    async def _local_tag_refs(self) -> tuple[str, ...] | None:
        """The local ``<object> <refname>`` tag lines by a network-free ``git for-each-ref``, or None when unreadable."""
        try:
            rc, stdout, _ = await self._run(
                ['git', 'for-each-ref', '--format=%(objectname) %(refname)', 'refs/tags'],
                cwd=self._cwd,
            )
        except OSError:
            return None
        if rc != 0:
            return None
        return tuple(line for line in stdout.splitlines() if line.strip())

    async def _mirror_tags(self, *, task_id: str | None, event_store: Any) -> None:
        """Push every local tag of the project checkout to the remote before a verify.

        Unlike main's freshness, the tag set is an INPUT to the verdict (a test
        may gate on a release tag), so it is pushed before EVERY verify, with no
        dedup against an earlier mirror the remote may since have lost, and a
        failed push raises RunnerUnavailable so the verify does not run.  An
        unreadable listing is this dispatcher's fault, not the host's, so it is
        logged and skipped; an empty one is skipped because a glob refspec
        matching nothing makes git push exit 1.

        INV-2 mirror semantics (task 2884, PRD §3.1), as for main: a refused
        push (typically a remote tag pointing elsewhere) is forced once, and a
        forced success emits runner_synced(kind='project_tag_mirror').  Before
        forcing, the plain push is retried once after a pause, as publish_sha
        does: two roles creating one new tag collide on its ref lock, and a
        force there would announce a divergence that never was.  A transport
        failure is re-raised unforced: the host was not reached.
        """
        tags = await self._local_tag_refs()
        if tags is None:
            logger.warning(
                'RemoteRunner %r: local tags of %s unreadable, so its tag set was not mirrored',
                self.name, self._cwd,
            )
            return
        if not tags:
            return
        refused = await self._refused_tag_push()
        if refused is None:
            return
        logger.info('RemoteRunner %r: tag mirror push refused, retrying once: %s', self.name, refused)
        await asyncio.sleep(_REFUSED_PUSH_RETRY_DELAY_SECS)
        refused = await self._refused_tag_push()
        if refused is None:
            return
        logger.warning(
            'RemoteRunner %r: tag mirror push refused twice (%s), force-mirroring tags',
            self.name, refused,
        )
        await self._push(self._git_remote, f'+{_TAG_MIRROR_REFSPEC}', cwd=self._cwd)
        self._announce_synced(
            event_store, task_id, kind='project_tag_mirror', from_head=None, to_head=None, forced=True,
        )

    async def _refused_tag_push(self) -> RunnerUnavailable | None:
        """The plain tag push's refusal by a reached host, or None once pushed; a transport failure raises."""
        try:
            await self._push(self._git_remote, _TAG_MIRROR_REFSPEC, cwd=self._cwd)
        except RunnerUnavailable as refused:
            if refused.kind == 'transport':
                raise
            return refused
        return None

    async def _dispatch(
        self,
        sha: str,
        subcommand: RemoteVerifySubcommand,
        spec_json: str,
        *,
        request_id: str,
        archive: _RemoteArchiveTarget | None,
        event_store: Any = None,
        task_id: str | None = None,
    ) -> _DispatchOutcome:
        """Ensure the gate, mirror the project's tags, push *sha* to ``refs/merge-verify/<request_id>``, run *subcommand* over ssh, parse the verdict.

        The one transport every remote verify shares (PRD §4.3).  It claims the
        runner's single in-flight slot synchronously, before its first await,
        and clears it on unwind; a claim while another is live breaks the
        exclusive-use invariant and raises ConcurrentDispatchError, leaving
        the live claim untouched.  :meth:`ensure_gate` runs on every call, so
        every verify runs the deployed sha's gate, and :meth:`_mirror_tags`
        then gives the remote the project's tag set.  After a successful push the
        ref is deleted best-effort on every exit.  A :meth:`cancel_verify`
        before the verify ssh starts makes it raise RunnerUnavailable
        ('transport') instead of starting the verify.

        Every parsed verdict, of any colour, first archives its test legs'
        timings tables to *archive* (when given), before the callers stamp
        their pass-summary or no-verdict record.

        Raises RunnerUnavailable, whose ``kind`` says why, whenever the host
        produced no usable verdict — a parseable no-verdict result included,
        whose output is first archived best-effort to *archive* (when given).
        """
        if self._inflight_request_id is not None:
            raise ConcurrentDispatchError(
                f'RemoteRunner {self.name!r} already has request '
                f'{self._inflight_request_id!r} in flight; refused request {request_id!r}'
            )
        self._inflight_request_id = request_id
        ref = f'refs/merge-verify/{request_id}'
        try:
            await self.ensure_gate(event_store=event_store, task_id=task_id)
            await self._mirror_tags(task_id=task_id, event_store=event_store)
            await self._push(self._git_remote, f'{sha}:{ref}', cwd=self._cwd)
            try:
                outcome = await self._run_gate_verify(sha, subcommand, spec_json, request_id)
                if archive is not None:
                    self._archive_case_timings(archive, outcome.result)
                if verify.is_no_verdict_summary(outcome.result.summary):
                    raise self._no_verdict_unavailable(outcome, sha, archive)
                return outcome
            finally:
                # Best-effort ref cleanup — never alters returned result nor masks exceptions
                with contextlib.suppress(Exception):
                    await self._push(self._git_remote, '--delete', ref, cwd=self._cwd)
        finally:
            self._inflight_request_id = None
            self._verify_started_request_id = None

    async def _run_gate_verify(
        self, sha: str, subcommand: RemoteVerifySubcommand, spec_json: str, request_id: str,
    ) -> _DispatchOutcome:
        remote_cmd = self._verify_command(subcommand, sha, request_id, spec_json)
        if request_id == self._cancelled_request_id:
            raise RunnerUnavailable(
                f'request {request_id!r} was cancelled before its verify ssh to '
                f'{self._ssh_host!r} started',
                kind='transport',
            )
        self._verify_started_request_id = request_id
        ssh_t0 = time.monotonic()
        try:
            ssh_rc, ssh_stdout, ssh_stderr = await self._ssh_run(
                ['ssh', *_SSH_BASE_OPTS, self._ssh_host, remote_cmd],
            )
        except OSError as exc:
            raise RunnerUnavailable(
                f'ssh spawn failed: {exc}', kind=classify_remote_exit(None),
            ) from exc
        duration_ms = round((time.monotonic() - ssh_t0) * 1000)
        if ssh_rc != 0:
            raise self._verify_exit_unavailable(ssh_rc, ssh_stderr, request_id)
        return _DispatchOutcome(
            result=self._parse_wire_result(ssh_stdout),
            ssh_stderr=ssh_stderr,
            duration_ms=duration_ms,
        )

    def _verify_exit_unavailable(
        self, rc: int, stderr: str, request_id: str,
    ) -> RunnerUnavailable:
        """The RunnerUnavailable for a verify ssh that exited *rc*.

        A verify this dispatcher cancelled dies by its hand (the host shim
        reports the SIGKILL as 137), which says nothing about the host or its
        gate, so it is 'transport' — benched and re-admitted on reachability,
        never counted toward a sticky skew bench.  Any other exit is classed by
        ``classify_remote_exit``.
        """
        if request_id == self._cancelled_request_id:
            return RunnerUnavailable(
                f'ssh {self._ssh_host} exited {rc} after this dispatcher cancelled '
                f'request {request_id!r}: {stderr}',
                kind='transport',
            )
        return RunnerUnavailable(
            f'ssh {self._ssh_host} exited {rc}: {stderr}', kind=classify_remote_exit(rc),
        )

    def _parse_wire_result(self, stdout: str) -> VerifyResult:
        try:
            result = result_from_json(stdout)
        except ValueError as exc:  # json.JSONDecodeError included
            raise RunnerUnavailable(
                f'unparseable VerifyResult from {self._ssh_host!r}: {exc!r}',
                kind='unparseable',
            ) from exc
        except (TypeError, KeyError) as exc:
            raise RunnerUnavailable(
                f'VerifyResult of the wrong shape from {self._ssh_host!r}: {exc!r}',
                kind='wire_shape',
            ) from exc
        if not isinstance(result.summary, str):
            raise RunnerUnavailable(
                f'VerifyResult of the wrong shape from {self._ssh_host!r}: '
                f'summary {result.summary!r} is not a string',
                kind='wire_shape',
            )
        return result

    def _no_verdict_unavailable(
        self, outcome: _DispatchOutcome, sha: str, archive: _RemoteArchiveTarget | None,
    ) -> RunnerUnavailable:
        """The RunnerUnavailable('no_verdict') for *outcome*, archived to *archive* first.

        Its one-line message names every archived path: it becomes the bench
        entry's reason, so the hosts block, the verify_host_skew event and the
        L1 all lead to the output.
        """
        archived = self._archive_no_verdict(archive, outcome, sha) if archive is not None else []
        message = f'{self.name!r} returned no verdict: {outcome.result.summary}'
        if archived:
            message += '; output archived at ' + ', '.join(str(path) for path in archived)
        return RunnerUnavailable(message, kind='no_verdict')

    def _archive_no_verdict(
        self, archive: _RemoteArchiveTarget, outcome: _DispatchOutcome, sha: str,
    ) -> list[Path]:
        """Archive a remote no-verdict: its no-verdict record, then what a red would archive."""
        record = self._archive_record(
            archive, 'no-verdict',
            _no_verdict_record_payload(self.name, self._ssh_host, sha, archive, outcome),
        )
        archived = [record] if record is not None else []
        return archived + self._archive_remote_output(archive, outcome)

    def _archive_remote_output(
        self, archive: _RemoteArchiveTarget, outcome: _DispatchOutcome,
    ) -> list[Path]:
        """Archive a remote run's output: its ssh stderr (task 1920), then its captured streams (task 1921)."""
        archived: list[Path] = []
        if outcome.ssh_stderr.strip():
            stderr_path = self._archive_failure_stderr(archive, outcome.ssh_stderr)
            if stderr_path is not None:
                archived.append(stderr_path)
        archived += self._archive_failure_streams(archive, outcome.result)
        return archived

    def _archive_file(
        self,
        archive: _RemoteArchiveTarget,
        what: str,
        name_tail: Callable[[str], str],
        render: Callable[[], str],
    ) -> Path | None:
        """Write ``render()`` to ``<root>/<task_id>/attempt-<attempt_id>.remote-<safe_name><name_tail(stamp)>``.

        The one home of the remote archive file naming that this runner owns:
        the directory, the ``attempt-<attempt_id>.remote-<safe_name>`` stem
        (_safe_name_component) and the microsecond UTC stamp
        (_STDERR_ARCHIVE_TS_FMT), co-located with local verify archives for
        side-by-side triage.  The I/O is synchronous, matching the local-archive
        convention; payloads are bounded by the ssh output buffer.

        Best-effort: any exception, *render*'s included, is swallowed with a
        WARNING naming *what*, returning None, so the caller's VerifyResult or
        raise is unchanged (PRD §A Invariant 5).
        """
        try:
            target_dir = archive.root / archive.task_id
            target_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime(_STDERR_ARCHIVE_TS_FMT)
            stem = f'attempt-{archive.attempt_id}.remote-{_safe_name_component(self.name)}'
            path = target_dir / f'{stem}{name_tail(stamp)}'
            path.write_text(render(), encoding='utf-8')
            return path
        except Exception as exc:
            logger.warning(
                'RemoteRunner %r: best-effort %s archival failed: %s', self.name, what, exc,
            )
            return None

    def _archive_case_timings(self, archive: _RemoteArchiveTarget, result: VerifyResult) -> None:
        """Archive each of *result*'s test legs' timings tables, one file per leg.

        Named ``attempt-<attempt_id>.remote-<safe_name><infix>[.<segment>].timings-<stamp>.json``,
        the infix (``verify._make_infix``) and raw segment label spelled as
        ``verify._archive_junit_report`` spells a local junit's, so
        ``scripts/verify_log_junits.py`` reads the two side by side.  A module
        prefix or segment label holding a ``.`` would be misread there, so its
        table is not archived and the refusal warns (:func:`_undotted`).  A cost
        record, as a local junit is, never a log path.
        """
        for timings in result.case_timings or ():
            self._archive_leg_timings(archive, timings)

    def _archive_leg_timings(self, archive: _RemoteArchiveTarget, timings: LegCaseTimings) -> None:
        module, segment = timings.module_prefix, timings.segment_label

        def name_tail(stamp: str) -> str:
            infix = verify._make_infix(None if module is None else _undotted(module, 'module prefix'))
            qualifier = '' if segment is None else f'.{_undotted(segment, "segment label")}'
            return f'{infix}{qualifier}.timings-{stamp}.json'

        self._archive_file(
            archive, 'timings', name_tail, lambda: json.dumps(timings.table.to_wire(), sort_keys=True),
        )

    def _archive_failure_stderr(
        self, archive: _RemoteArchiveTarget, stderr_text: str,
    ) -> Path | None:
        """Archive the remote ssh stderr as ``attempt-<attempt_id>.remote-<safe_name>-<stamp>.stderr.log`` (task 1920)."""
        return self._archive_file(
            archive, 'stderr', lambda stamp: f'-{stamp}.stderr.log', lambda: stderr_text,
        )

    def _archive_record(
        self,
        archive: _RemoteArchiveTarget,
        label: Literal['pass-summary', 'no-verdict'],
        payload: dict[str, Any],
    ) -> Path | None:
        """Archive *payload* as ``attempt-<attempt_id>.remote-<safe_name>.<label>-<stamp>.json``.

        'pass-summary' makes a remote GREEN auditable side-by-side with the
        failure archives (task 2822 fix c); 'no-verdict' records which host and
        sha a no-verdict ran on.
        """
        return self._archive_file(
            archive, label, lambda stamp: f'.{label}-{stamp}.json',
            lambda: json.dumps(payload, indent=2, sort_keys=True),
        )

    def _archive_failure_streams(
        self, archive: _RemoteArchiveTarget, result: VerifyResult,
    ) -> list[Path]:
        """Archive *result*'s captured test/lint/type output streams under *archive*.

        Mirrors verify.archive_verify_logs by projecting the three VerifyResult
        output fields into synthetic per-stream run dicts, one per NON-EMPTY stream.
        Delegates to archive_verify_logs so filenames, the microsecond UTC timestamp,
        and the summary.json shape are byte-identical to local merge-verify archives.

        Filename convention (task 1921):
            ``attempt-<attempt_id>.remote-<safe_name>.{label}-<utc_ts>.log``
            ``attempt-<attempt_id>.remote-<safe_name>.summary-<utc_ts>.json``

        The module_prefix ``remote-<name>`` causes _make_infix to emit the
        ``.remote-<name>`` infix, co-located with and identically shaped to local
        archives (remote-origin marker, analogous to task 1920 stderr file naming).

        Synthetic run dicts use placeholder ``cmd=f'<remote {label}>'`` (non-None so
        the log file is emitted), ``rc=1``, ``started_at=''``, ``duration_secs=0.0``.
        The load-bearing distinguishability fields — ``timed_out``, ``category``,
        ``cause_hint`` — are threaded from the real VerifyResult so summary.json can
        distinguish infra_timeout from test_failure without re-running (task 1921 goal).

        Returns the written paths; ``[]`` when all three streams are empty (no
        orphan summary.json emitted).

        Best-effort: any exception is swallowed with a WARNING (returning ``[]``) so
        the caller's VerifyResult is always returned unchanged (PRD §A Invariant 5).
        archive_verify_logs already swallows OSError internally; this outer
        guard additionally swallows non-OSError failures as a backstop (task 1921 step-4).
        """
        try:
            runs = [
                {
                    'label': label,
                    'cmd': f'<remote {label}>',
                    'rc': 1,
                    'output': output,
                    'timed_out': result.timed_out,
                    'started_at': '',
                    'duration_secs': 0.0,
                }
                for label, output in (
                    ('test', result.test_output),
                    ('lint', result.lint_output),
                    ('type', result.type_output),
                )
                if output
            ]
            if not runs:
                return []

            # Producer-side contract: the remote verify process is responsible for
            # populating result.category (e.g. 'infra_timeout' vs 'test_failure') and
            # result.timed_out=True when a timeout occurred.  Distinguishability in the
            # emitted summary.json depends on the remote host honouring this contract;
            # this method threads the fields through verbatim but cannot enforce them.
            return archive_verify_logs(
                runs,
                archive.root,
                archive.task_id,
                archive.attempt_id,
                result.category,
                result.cause_hint,
                module_prefix=f'remote-{self.name}',
                role=archive.role,
            )
        except Exception as exc:
            logger.warning(
                'RemoteRunner %r: best-effort stream archival failed: %s', self.name, exc,
            )
            return []

    async def cancel_verify(self) -> int:
        """Cancel the in-flight remote verify on the remote host.

        Returns 0 immediately (idempotent) when no ``_dispatch`` is in flight —
        including during run_merge_verify's main-mirror push, which precedes
        the claim — matching α's contract: cancel an unknown/finished id exits 0.

        Before the request's verify ssh starts (ensure_gate's sha publish and
        ensure-gate.sh, which may be building the gate binary, then the
        verify-ref push) it is a local no-op returning 0 that makes
        ``_run_gate_verify`` refuse to start the verify, so this 0 guarantees
        the verify never starts.

        Once the verify ssh has started it issues, through the gate binary
        (design D3):
            ssh <_SSH_BASE_OPTS> <host>
                env ORCH_GATE_BIN=<gate bin> orchestrator cancel-verify
                    --request-id <id> [--config <path>]

        and returns the remote cancel-verify's rc.  That 0 is weaker: the remote
        (``orchestrator/src/orchestrator/cli.py::cancel_verify``) also exits 0
        when the verify has not yet written its pgid file, so a
        verify still starting up can outlive it, and the caller must still
        cancel its local dispatch.  An OSError (host unreachable) returns a
        non-zero sentinel so the caller treats it as a cancel failure.
        """
        request_id = self._inflight_request_id
        if request_id is None:
            return 0
        self._cancelled_request_id = request_id
        if request_id != self._verify_started_request_id:
            return 0
        remote_cmd = self._gate_command([
            'cancel-verify', '--request-id', request_id, *self._config_args(),
        ])
        try:
            rc, _, _ = await self._run(
                ['ssh', *_SSH_BASE_OPTS, self._ssh_host, remote_cmd]
            )
            return rc
        except OSError:
            return 1  # non-zero → caller treats as cancel failure

    async def probe_clean(self) -> bool:
        """Probe whether the request this runner last cancelled still runs on its host.

        Only that request is probed (``remote_verify_process_pattern``), so a
        PARKED merge slot clears while a sibling task verify or another
        project's verify runs there; with nothing cancelled there is nothing to
        probe and no ssh is issued. Clean only when pgrep finds no match (rc 1):
        any other rc, or an ssh failure, keeps the slot PARKED.
        """
        request_id = self._cancelled_request_id
        if request_id is None:
            return True
        pattern = remote_verify_process_pattern(request_id)
        try:
            rc, _, _ = await self._run(
                ['ssh', *_SSH_BASE_OPTS, self._ssh_host, f'pgrep -f {shlex.quote(pattern)}'],
            )
            return rc == 1
        except Exception:
            return False  # fail-safe: stay PARKED on any transport error

    async def env_probe_run(self) -> Callable[..., Awaitable[tuple[int, str, str]]]:
        """Open (or reuse) the probe ssh master, then return a run adapter for it.

        The adapter has :func:`capture_env_fingerprint`'s ``(argv, *, cwd=None)
        -> (rc, stdout, stderr)`` shape and dispatches each probe as::

            ssh <_SSH_PROBE_OPTS> <host> <REMOTE_TOOL_PATH_PRELUDE> <shlex-joined argv>

        so a remote fingerprint is captured through exactly the same function
        that captures the local one, and every probe of a check rides one
        multiplexed connection instead of paying a full handshake each.  The
        prelude (task 7097) puts ``~/.local/bin`` on the non-login shell's PATH,
        as for RemoteRunner's own remote ``uv sync``.

        THE OPEN IS ITS OWN AWAITED STEP.  ``ssh ... true`` establishes the
        master under its own ``_SSH_PROBE_TIMEOUT_SECS`` bound before any probe
        runs.  Folded into the first adapter call, open plus probe could exceed
        that bound and race the longer ``_PROBE_TIMEOUT_SECS`` that
        :func:`_probe_run_safe` wraps around each call: a slow handshake would
        then be recorded as ``'<unavailable rc=124>'`` against a real local
        version, which is a false env-divergence alarm.  A failed open raises
        RunnerUnavailable here, which ``DriftDetector.check_env`` reads as
        INCONCLUSIVE.

        Routed through ``self._run`` (the plain seam shared with health /
        cancel_verify / probe_clean) rather than ``self._ssh_run``: probes are
        short read-only commands, not the long build that needs the stdin
        heartbeat.

        Transport failure is RAISED, never recorded; see :meth:`_probe_ssh`.  A
        binary absent on a REACHED host exits 127 through the remote shell and
        is returned unchanged: capture records it as ``'<unavailable rc=127>'``,
        the value the local ENOENT normalisation produces, so a tool missing on
        both hosts compares equal while a tool missing on one side is the real
        finding this detector exists to produce.
        """
        await self._probe_ssh('true')
        return self._run_env_probe

    async def _run_env_probe(
        self,
        argv: list[str],
        *,
        cwd: str | Path | None = None,
    ) -> tuple[int, str, str]:
        remote_cmd = ' '.join(shlex.quote(a) for a in argv)
        return await self._probe_ssh(f'{REMOTE_TOOL_PATH_PRELUDE} {remote_cmd}')

    async def _probe_ssh(self, remote_cmd: str) -> tuple[int, str, str]:
        """One bounded probe-option ssh; every transport failure is RunnerUnavailable.

        ``self._run`` defaults to :func:`_default_subprocess_run`, which RETURNS
        ssh's own rc=255 for an unreachable host rather than raising.  Recorded
        verbatim, a sleeping laptop would read as total env skew, so rc=255, a
        spawn OSError and a hang past ``_SSH_PROBE_TIMEOUT_SECS`` (ConnectTimeout
        bounds only the handshake) all raise instead (Invariant 5: transport
        failure is not divergence).  Any other rc is the remote command's own and
        is returned unchanged: broadening this to rc != 0 would swallow a real
        missing-tool finding.
        """
        try:
            async with asyncio.timeout(_SSH_PROBE_TIMEOUT_SECS):
                rc, stdout, stderr = await self._run(
                    ['ssh', *_SSH_PROBE_OPTS, self._ssh_host, remote_cmd]
                )
        except TimeoutError as exc:
            # BEFORE the OSError clause: TimeoutError subclasses OSError.
            raise RunnerUnavailable(
                f'ssh {self._ssh_host} probe {remote_cmd!r} exceeded '
                f'{_SSH_PROBE_TIMEOUT_SECS}s'
            ) from exc
        except OSError as exc:
            # Spawning the LOCAL ssh binary failed.  _probe_run_safe's
            # OSError->rc=127 rule must not see it: that rule makes an absent
            # binary compare EQUAL across hosts, and here it would mark every
            # remote probe unavailable against real local versions.
            raise RunnerUnavailable(
                f'ssh {self._ssh_host} probe {remote_cmd!r}: spawn failed: {exc}'
            ) from exc
        if rc == _SSH_TRANSPORT_ERROR_RC:
            raise RunnerUnavailable(
                f'ssh {self._ssh_host} exited {rc} probing {remote_cmd!r}: {stderr}'
            )
        return (rc, stdout, stderr)

    @property
    def dispatch_in_flight(self) -> bool:
        """True while a ``_dispatch`` (ref push + ssh verify) is live.

        Derived from ``_inflight_request_id`` (claimed at the top of
        ``_dispatch``, cleared as it unwinds): True == the dispatch's death is
        owned by task 2362's ssh keepalive; False == either no dispatch has
        started (run_merge_verify's main-mirror push precedes the claim), or
        it has returned and the lease may still be held for post-dispatch
        work such as archiving.  Consumed by merge_queue's abort-poll
        loop (task 2566) to bound that post-dispatch, remote-lease-held
        window, which nothing else watches.
        """
        return self._inflight_request_id is not None


# ---------------------------------------------------------------------------
# Helpers for merge_queue to branch on unscoped-gate verdicts
# ---------------------------------------------------------------------------


def is_unscoped_gate_failure(vr: VerifyResult) -> bool:
    """True when vr carries a sentinel category from LocalRunner's unscoped gate."""
    return vr.category in _UNSCOPED_SENTINEL_CATEGORIES


def is_flock_contention_failure(vr: VerifyResult) -> bool:
    """True when vr is the distinguished flock-contention outcome (task 2306 α).

    Keyed on the stable FLOCK_CONTENTION_CATEGORY constant (not on
    ``contention is not None``) so the check stays robust even if the payload
    shape changes.  Consumed by merge_queue (task 2307 β) to recognize a
    laptop-side flock-guard contention VerifyResult and file a born-at-L2
    escalation instead of treating it as an ordinary verify failure.
    """
    return vr.category == FLOCK_CONTENTION_CATEGORY


def unscoped_gate_failing_subprojects(vr: VerifyResult) -> list[str]:
    """Extract the failing subproject prefixes from a sentinel VerifyResult.

    Returns the list encoded in vr.summary (comma-joined prefixes).
    """
    if not vr.summary:
        return []
    return [p.strip() for p in vr.summary.split(',') if p.strip()]


# ---------------------------------------------------------------------------
# merge_verify event honesty — retry-scope fields (task 2837, PRD D5)
# ---------------------------------------------------------------------------


def retry_scope_event_fields(verify_env: Mapping[str, str]) -> dict[str, Any]:
    """Derive the merge_verify event's retry-scope fields from ``verify_env``.

    Source-of-truth rationale (task 2837, PRD verify-retry-failed-only §D5):
    the authoritative record of whether a post-merge verify ran under the D2
    failed-only NARROWED retry contract is ``spec.verify_env`` — the env the
    orchestrator ITSELF built and shipped to reify (merge_queue.
    _build_retry_verify_env) — NOT a reify stdout marker (no such marker exists
    or is parsed anywhere in the tree, and VerifyResult carries no retry-scope
    field).  Recording the orchestrator-selected scope keeps the event honest
    (INV-2 structured-facts-at-failure) and deterministically GREENable without
    a cross-project reify capability.

    Returns a dict with two ALWAYS-present keys (mirroring the depth/speculative
    always-present convention, task 2340) so the survey's runtime mining
    (milestone 5254) reads a uniform ``data.get('retry_scope')`` with no
    per-event schema branching:
      - ``retry_scope``: ``None`` for a full/legacy verify (no
        REIFY_VERIFY_RETRY_SCOPE='failed_only'); ``'failed_only'`` for a
        narrowed retry.  ``None`` is unambiguously "full green gate", so a
        narrowed retry is never miscounted as one.
      - ``retry_subset_sizes``: ``None`` unless narrowed; otherwise a nested
        dict of the per-suite subset sizes.
    """
    if verify_env.get('REIFY_VERIFY_RETRY_SCOPE') != 'failed_only':
        return {'retry_scope': None, 'retry_subset_sizes': None}
    # Narrowed failed-only retry — per-suite subset sizes.  run_all/gui come
    # from the SPACE-delimited env values.  `merge_queue._build_retry_verify_env`
    # is the SINGLE SOURCE OF TRUTH for that format (reify word-splits both, and
    # the gui shell-safety allowlist excludes ','); counting the same way here is
    # what keeps producer and reader from drifting apart again.  Argless
    # `str.split()` already drops empties, so '' counts 0 with no extra filter.
    run_all = len(verify_env.get('REIFY_RUN_ALL_MEMBER_SUBSET', '').split())
    gui = len(verify_env.get('REIFY_GUI_RETRY_SPECS', '').split())

    def _nextest_subset_size(path_str: str | None) -> int | None:
        """Line-count a nextest filter file, or None on any read failure.

        The filter files reliably exist at emit time (verify just ran against
        them), but the read is GUARDED so an absent key, a missing/unreadable
        path, or a non-UTF-8/undecodable file degrades to None (INV-2
        structured-facts-at-failure, no silent crash) rather than aborting the
        whole merge_verify event.  The except spans (OSError, ValueError)
        because Path.read_text() decodes as UTF-8 and raises UnicodeDecodeError
        — a ValueError subclass, NOT an OSError — on non-UTF-8 bytes.
        """
        if not path_str:
            return None
        try:
            return len(Path(path_str).read_text().splitlines())
        except (OSError, ValueError):
            return None

    nextest_debug = _nextest_subset_size(verify_env.get('REIFY_VERIFY_RETRY_NEXTEST_FILTER_FILE_DEBUG'))
    nextest_release = _nextest_subset_size(verify_env.get('REIFY_VERIFY_RETRY_NEXTEST_FILTER_FILE_RELEASE'))
    return {
        'retry_scope': 'failed_only',
        'retry_subset_sizes': {
            'run_all': run_all,
            'gui': gui,
            'nextest_debug': nextest_debug,
            'nextest_release': nextest_release,
        },
    }


# ---------------------------------------------------------------------------
# VerifyRunnerPool
# ---------------------------------------------------------------------------


class VerifyRunnerPool:
    """Dispatches a merge-verify bundle to a VerifyRunner and emits a telemetry event.

    Selection policy (δ): prefers the first non-local (remote) runner.
    The K-permit free/busy refinement (semaphore-based concurrency control) is
    deferred to ζ.

    Fail-safe (δ): if the selected runner raises RunnerUnavailable, dispatch
    reports it to *on_unavailable* and falls back to the local runner (if
    distinct), logging one warning.  The merge_verify event reflects the runner
    that actually produced the result.  dispatch() never propagates
    RunnerUnavailable to its caller when a local fallback exists (PRD §A
    Invariant 2).

    *on_unavailable* is where a remote this pool could not use is reported —
    the merge worker's bench, which classes it by kind (design D6) — so a
    fallback never swallows one.  None reports nowhere.

    *verify_cache_registry* is the dispatcher's verify-result cache, and the
    pool its only writer (I8): any verdict's admitted greens are recorded
    citing its ``merge_verify`` row.  A verdict that replayed greens has them
    consumed for its merge sha before that row is written (I6): here for a
    local verdict, inside RemoteRunner for a remote one, which ships a view of
    the registry under *verify_cache_modes* (A5).  A None registry keeps the
    pool outside the cache; None modes keep a remote outside it.
    """

    def __init__(
        self,
        runners: Sequence[VerifyRunner],
        *,
        event_store: Any = None,
        task_id: str | None = None,
        archive_root: Path | None = None,
        on_unavailable: RunnerUnavailableSink | None = None,
        verify_cache_registry: Registry | None = None,
        verify_cache_modes: VerifyCacheConfig | None = None,
    ) -> None:
        if not runners:
            raise ValueError('VerifyRunnerPool requires at least one runner')
        self._runners = list(runners)
        # Pre-compute the local runner for fast fail-safe lookup.
        # Use the is_local flag (LocalRunner.is_local = True) rather than
        # string equality so a RemoteRunner named 'local' isn't mistaken for
        # the fallback target.
        self._local: VerifyRunner | None = next(
            (r for r in self._runners if r.is_local), None
        )
        self._event_store = event_store
        self._task_id = task_id
        # task-1920: thread archive_root into RemoteRunner.run_merge_verify so failed
        # remote-verify stderr is archived beside local merge-verify logs for triage.
        self._archive_root = archive_root
        # ι: quarantine set — names of runners dropped from eligible dispatch.
        # Local (is_local) is the trust anchor and is never quarantined.
        self._quarantined: set[str] = set()
        self._on_unavailable = on_unavailable
        self._verify_cache_registry = verify_cache_registry
        self._remote_cache = (
            None if verify_cache_modes is None else RemoteCache.of(verify_cache_registry, verify_cache_modes)
        )

    # ------------------------------------------------------------------
    # ι: quarantine API
    # ------------------------------------------------------------------

    def quarantine(self, name: str) -> None:
        """Mark runner *name* as quarantined; idempotent."""
        self._quarantined.add(name)

    def clear_quarantine(self, name: str) -> None:
        """Remove runner *name* from quarantine; idempotent."""
        self._quarantined.discard(name)

    def is_quarantined(self, name: str) -> bool:
        """Return True if runner *name* is currently quarantined."""
        return name in self._quarantined

    def report_unavailable(self, name: str, exc: RunnerUnavailable) -> None:
        """Hand runner *name*'s RunnerUnavailable to this pool's *on_unavailable* sink."""
        if self._on_unavailable is not None:
            self._on_unavailable(name, exc)

    @property
    def local_runner(self) -> VerifyRunner | None:
        """The is_local runner, or None if not present."""
        return self._local

    def eligible_remote(self) -> VerifyRunner | None:
        """First non-local runner that is not quarantined, or None."""
        for runner in self._runners:
            if not runner.is_local and runner.name not in self._quarantined:
                return runner
        return None

    def _select_runner(self) -> VerifyRunner:
        """Prefer-remote: return the first non-quarantined non-local runner; fall back to local or runners[0].

        The K-permit free/busy refinement (load-based selection) is ζ.
        RemoteRunner.is_local is False, so it is selected over LocalRunner.
        Quarantined non-local runners are skipped; local is the trust anchor.
        Delegates to eligible_remote() to avoid duplicating the quarantine predicate,
        then falls back to self._local rather than self._runners[0] so the quarantine
        invariant holds regardless of pool construction order.
        """
        eligible = self.eligible_remote()
        if eligible is not None:
            return eligible
        return self._local or self._runners[0]

    async def dispatch(
        self,
        merge_sha: str,
        spec: MergeVerifySpec,
        *,
        attempt: int = 0,
        depth: int | None = None,
        speculative: bool | None = None,
        chain_items: int = 1,
        chain_build_ms: int | None = None,
        dispatch_facts: MergeVerifyDispatchFacts | None = None,
    ) -> VerifyResult:
        """Run the verify bundle and emit a merge_verify event.

        ``attempt`` is 0 for the first dispatch and incremented for each
        ENOSPC-retry re-dispatch.  Included in the event data so consumers
        can deduplicate multiple events for the same logical merge-verify.

        ``depth``/``speculative`` (task 2340) default to ``None`` and are
        always included in the emitted event data (never omitted), so the
        offline calibration reader can treat ``depth is None`` as "no depth
        signal" via a plain ``data.get('depth')`` — no KeyError, no
        per-event schema branching.  Bare/legacy callers that omit both
        kwargs get ``None`` for each, which is byte-identical to pre-2340
        behaviour aside from the two extra always-present keys.

        ``chain_items`` (task 3185, PRD γ decision 8) is the **count, in
        CHAIN-ITEM units, of the items contained in the tree this verify
        actually exercised** — the dispatching item is chain item #1 and each
        chained successor actually built adds one.  It is deliberately
        frontier-INDEPENDENT: a verify that chained nothing is 1 however many
        other verifies are in flight, which is what makes ``chain_items >= 2``
        a sound deep-verify discriminator.  It defaults to ``1``, deliberately
        NOT to ``None`` the way ``depth``/``speculative`` do, for two
        reasons.  (1) Semantics: a
        count of items in a verified tree has a smallest TRUTHFUL value of
        1 — every merge verify exercises at least the one item it was created
        for — so there is no "absent" state to represent, and ``None`` would
        be a lie rather than a missing signal.  (2) Contract: the PRD requires
        the field on EVERY merge verify, and several callers thread no
        telemetry kwargs at all (``merge_shadow.py:1254``/``:1368``); a
        ``None`` default would emit ``chain_items: null`` for exactly those
        and break both the contract and η1's reader
        (``scripts/merge-deep-canary-predicate.sh``).

        ``chain_build_ms`` (task 3185 amend) is the wall-clock cost of the
        deep chain build that produced this verify's tree, in milliseconds.
        Unlike ``chain_items`` it DOES default to ``None``, and correctly so:
        a verify that chained nothing paid no build, so there is a genuine
        "absent" state to represent and 0 would be a lie.  It is emitted
        always-present-but-nullable for the same reason ``depth`` is — a
        reader does a plain ``data.get('chain_build_ms')`` with no
        per-event schema branching.  It exists because the build runs inside
        the dispatched item's verify task (task 7824), holding that verify's
        host lease before the tip verify starts, so it is build time that
        must never be mistaken for verify time; η1 reads it alongside
        drain-time.  Non-``None`` implies ``chain_items >= 2``.

        ``chain_items`` SUPERSEDES ``depth`` as the honest depth signal: a
        firing speculation probe (task 2359) relabels ``depth`` into an
        attribution fact about a stack that was never verified, whereas
        ``chain_items`` is derived from the tree that actually ran.  See the
        ``merge_verify`` doc-comment in ``event_store.py`` for the full field
        note.

        ``dispatch_facts`` (task 8523) supplies ``runner_reason`` and
        ``base_relation``; both keys are always present, None when the caller
        reported no allocation decision.  A RunnerUnavailable fallback to
        local reports ``remote_quarantined``.  Vocabulary:
        ``orchestrator/merge_verify_facts.py``.

        Fail-safe (PRD §A Invariant 2 / D5): if the selected runner raises
        RunnerUnavailable, dispatch reports it to the pool's *on_unavailable*
        sink and falls back to the local runner (if distinct), logging exactly
        one WARNING.  dispatch() never propagates
        RunnerUnavailable to its caller when a local fallback exists.  A
        returned VerifyResult (any passed/timed_out value) is passed through
        without fallback (PRD §A Invariant 5).
        """
        import logging

        _log = logging.getLogger(__name__)

        selected = self._select_runner()

        t0 = time.monotonic()
        try:
            # task-1920: thread archive_root + task_id into RemoteRunner only.
            # Existing 2-arg test doubles and LocalRunner (which archives via its own
            # constructor) are left untouched — the isinstance branch confines the
            # change to the one runner that needs it.
            # event_store is threaded too so run_merge_verify can emit the
            # gate-build and project-main mirror-push events.
            if isinstance(selected, RemoteRunner):
                result = await selected.run_merge_verify(
                    merge_sha, spec,
                    task_id=self._task_id,
                    archive_root=self._archive_root,
                    event_store=self._event_store,
                    verify_cache=self._remote_cache,
                )
            else:
                result = await selected.run_merge_verify(merge_sha, spec)
            actual_runner = selected
        except RunnerUnavailable as exc:
            # Fall back to the local runner if one exists and is not the
            # runner that just failed: report it, log exactly one WARNING.
            # Without a fallback the caller receives it and benches the host.
            if self._local is not None and self._local is not selected:
                self.report_unavailable(selected.name, exc)
                _log.warning(
                    'runner %r unavailable for %s — falling back to local',
                    selected.name,
                    merge_sha,
                )
                # RunnerUnavailable→local fallback: always 2-arg (local never archives remote stderr)
                result = await self._local.run_merge_verify(merge_sha, spec)
                actual_runner = self._local
                dispatch_facts = dataclasses.replace(
                    dispatch_facts or MergeVerifyDispatchFacts(),
                    runner_reason=RunnerReason.REMOTE_QUARANTINED,
                )
            else:
                raise
        duration_ms = round((time.monotonic() - t0) * 1000)

        # Task 3789 (ε): re-stamp the carried observation's `runner`.
        #
        # `FlakeSuppression.runner` means WHERE the isolated re-run executed, and the
        # discriminator can only stamp 'local' — a host-RELATIVE truth that reads as a
        # lie once the observation crosses the wire.  THIS is the only scope that knows
        # which runner really ran, and it knows it only HERE, after the
        # RunnerUnavailable->local fallback above: `merge_queue` passes a `runner`
        # argument reflecting the runner it INTENDED, so recording the correction at
        # the recorder's call site would file a fallback verify's flakes against an
        # innocent remote.  θ's class-3 systemic check reads this column to tell a bad
        # HOST from a bad SUITE, so a fleet-wide 'local' would make that undecidable.
        #
        # A pure `dataclasses.replace` and nothing else: `dispatch` is a TRANSPORT
        # concern, and the ledger write / event / streak bump belong to
        # `flake_recorder` on the merge path (recording here too would double-count).
        #
        # BOTH objects `replace` touches are guarded, not just the inner one: the
        # observation must be a real `FlakeSuppression` (a payload that somehow arrived
        # as a bare dict degrades to an un-stamped observation) AND `result` must be a
        # dataclass INSTANCE, since a runner returning a Protocol-conformant fake or a
        # test double would otherwise raise `TypeError` out of the OUTER `replace` and
        # into the merge path — which has no VerifyInfraError handler.  Mirrors
        # `verify._is_attachable`: an observation is evidence ABOUT a verdict and must
        # never be able to destroy the verdict it describes.
        carried = getattr(result, 'flake_suppression', None)
        if (
            isinstance(carried, flake_ledger.FlakeSuppression)
            and dataclasses.is_dataclass(result)
            and not isinstance(result, type)
        ):
            result = dataclasses.replace(
                result,
                flake_suppression=dataclasses.replace(
                    carried, runner=actual_runner.name,
                ),
            )

        def _emit(verdict: VerifyResult) -> int | None:
            if self._event_store is None:
                return None
            return self._event_store.emit(
                EventType.merge_verify,
                task_id=self._task_id,
                data={
                    'runner': actual_runner.name,
                    'merge_sha': merge_sha,
                    'passed': verdict.passed,
                    'duration_ms': duration_ms,
                    'attempt': attempt,
                    'depth': depth,
                    'speculative': speculative,
                    # task 3185 (PRD γ): 1-indexed count of items in the tree
                    # actually verified -- always >= 1, never None. See
                    # dispatch()'s docstring for why the default is 1.
                    'chain_items': chain_items,
                    'chain_build_ms': chain_build_ms,
                    **(dispatch_facts or MergeVerifyDispatchFacts()).event_fields(),
                    # task 2837 (PRD verify-retry-failed-only D5): retry_scope +
                    # retry_subset_sizes — always-present (None for a full/legacy
                    # verify), derived from the D2 failed-only contract carried in
                    # spec.verify_env, so a narrowed retry is never miscounted as
                    # a full green gate.
                    **retry_scope_event_fields(spec.verify_env),
                    **verify_event_fields(verdict),
                },
            )

        return await self._emit_through_cache(result, actual_runner, merge_sha, _emit)

    async def _emit_through_cache(
        self,
        result: VerifyResult,
        runner: VerifyRunner,
        merge_sha: str,
        emit: Callable[[VerifyResult], int | None],
    ) -> VerifyResult:
        """Emit *result*'s row through *emit*: for a verdict in the cache, after its
        replays are consumed (I6), and before recording its greens citing that row (I8).
        A remote verdict's replays were consumed before RemoteRunner returned it."""
        registry = self._verify_cache_registry
        record = getattr(result, 'cache_record', None)
        if registry is None or not isinstance(record, CacheRecord):
            emit(result)
            return result
        if runner.is_local:
            result = await _consumed_locally(registry, record, result, merge_sha)
        event_id = emit(result)
        if isinstance(event_id, int):
            await record_greens(
                registry, record, flake_suppressed=result.flake_suppression is not None,
                evidence=VerifyEvidenceRef(event_id, self._event_store.run_id, merge_sha, result.passed),
            )
        return result


async def _consumed_locally(
    registry: Registry, record: CacheRecord, result: VerifyResult, merge_sha: str,
) -> VerifyResult:
    """*result* once the greens its local verify replayed are consumed for *merge_sha*.

    Only a green rests on its replays, so only a green whose replays could not be
    consumed becomes a no-verdict; a red keeps its own verdict."""
    consumed = await consume_replayed(registry, record, landing_sha=merge_sha)
    if consumed.backs_every_hit:
        return result
    if result.passed:
        return verify.unconsumed_replay_result(result, consumed.reason)
    logger.warning(
        'red merge verify of %s keeps its verdict; its replays were not consumed: %s', merge_sha, consumed.reason,
    )
    return result


# ---------------------------------------------------------------------------
# Module-level wire codec
# ---------------------------------------------------------------------------


def spec_to_json(spec: MergeVerifySpec) -> str:
    """Serialise a MergeVerifySpec to canonical JSON (sort_keys=True)."""
    return canonical_json(spec.to_dict())


def spec_from_json(s: str) -> MergeVerifySpec:
    """Deserialise a MergeVerifySpec from a JSON string."""
    return MergeVerifySpec.from_dict(json.loads(s))


def result_to_json(vr: VerifyResult) -> str:
    """Serialise a VerifyResult to canonical JSON (sort_keys=True)."""
    return canonical_json(result_to_dict(vr))


def result_from_json(s: str) -> VerifyResult:
    """Deserialise a VerifyResult from a JSON string."""
    return result_from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# ε: EnvFingerprint — env-fidelity fingerprint + codec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvFingerprint:
    """Frozen snapshot of a host's verify environment.

    Fields
    ------
    toolchain:        Trimmed stdout of rustc/cargo --version probes joined by newline.
    verify_env:       A copy of the verify_env mapping (str→str).
    sccache_reachable: True when the sccache probe exits 0.
    extra_probes:     Operator-supplied key→trimmed-stdout probe results.

    The canonical-JSON codec (fingerprint_to_json / fingerprint_from_json) is
    byte-identical: sort_keys=True canonicalises dict key order so that the same
    fingerprint always serialises to the same bytes regardless of insertion order.
    """

    toolchain: str
    verify_env: Mapping[str, str]
    sccache_reachable: bool
    extra_probes: Mapping[str, str]

    def to_dict(self) -> dict:
        return {
            "toolchain": self.toolchain,
            "verify_env": dict(self.verify_env),
            "sccache_reachable": self.sccache_reachable,
            "extra_probes": dict(self.extra_probes),
        }

    @classmethod
    def from_dict(cls, d: dict) -> EnvFingerprint:
        return cls(
            toolchain=d["toolchain"],
            verify_env=dict(d["verify_env"]),
            sccache_reachable=bool(d["sccache_reachable"]),
            extra_probes=dict(d["extra_probes"]),
        )


def fingerprint_to_json(fp: EnvFingerprint) -> str:
    """Serialise an EnvFingerprint to canonical JSON (sort_keys=True, ensure_ascii=False)."""
    return canonical_json(fp.to_dict())


def fingerprint_from_json(s: str) -> EnvFingerprint:
    """Deserialise an EnvFingerprint from a JSON string."""
    return EnvFingerprint.from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# ε: EnvParityVerdict — compare two EnvFingerprints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvParityVerdict:
    """Result of comparing two EnvFingerprints (local vs remote).

    is_faithful:      True when every dimension matches; False if any drift.
    drift_dimensions: Names of fields that differ (empty tuple when faithful).
    """

    is_faithful: bool
    drift_dimensions: tuple[str, ...]


# Single source of truth for the comparable EnvFingerprint fields, in the
# canonical order drift_dimensions is reported in.  `dimensions=` selects a
# SUBSET of these; the order of the reported tuple is always this one, never
# the caller's argument order.
_ENV_FINGERPRINT_DIMENSIONS = (
    "toolchain",
    "verify_env",
    "sccache_reachable",
    "extra_probes",
)


def _resolve_env_dimensions(dimensions: Sequence[str] | None) -> set[str]:
    """Validate a ``dimensions`` selection and resolve it to a set of fields.

    ``None`` means "all four".  Anything else must name at least one REAL
    comparable field.  Both rejections exist for the same reason: a detective
    control that compares nothing is permanently green, which is strictly worse
    than not having it — it reports parity it never measured.

    Two distinct config errors, two distinct messages:

    * an unknown NAME (``('extra_probez',)``) — a typo that would otherwise
      select nothing;
    * an EMPTY selection (``()``) — every name valid, nothing selected, which
      the unknown-name check alone cannot catch because there is no name to
      object to.

    Shared by :func:`compare_env_fingerprints` and
    :meth:`DriftDetector.check_env` so the latter can reject a bad selection
    BEFORE it spends an ssh round trip per probe on a comparison it could never
    make.
    """
    if dimensions is None:
        return set(_ENV_FINGERPRINT_DIMENSIONS)
    selected = set(dimensions)
    if not selected:
        raise ValueError(
            'dimensions must name at least one comparable field; an empty '
            'selection compares nothing and would report every pair of hosts '
            f'as faithful.  Legal dimensions are '
            f'{list(_ENV_FINGERPRINT_DIMENSIONS)!r}; pass None for all of them.'
        )
    unknown = sorted(selected - set(_ENV_FINGERPRINT_DIMENSIONS))
    if unknown:
        raise ValueError(
            f"unknown env fingerprint dimension(s): {unknown!r}; "
            f"legal dimensions are {list(_ENV_FINGERPRINT_DIMENSIONS)!r}"
        )
    return selected


def compare_env_fingerprints(
    local: EnvFingerprint,
    remote: EnvFingerprint,
    *,
    dimensions: Sequence[str] | None = None,
) -> EnvParityVerdict:
    """Compare local and remote fingerprints field by field.

    Returns an EnvParityVerdict with is_faithful=True when all compared fields
    match, and drift_dimensions listing the names of any that differ.

    Parameters
    ----------
    dimensions:
        Optional subset of :data:`_ENV_FINGERPRINT_DIMENSIONS` to compare.
        ``None`` (the default) compares all four — byte-identical to the
        pre-scoping behaviour, so existing callers are unaffected.  The drift
        detector passes ``('extra_probes',)``: ``toolchain`` and
        ``sccache_reachable`` are hardcoded Rust probes that would manufacture
        false drift on a non-Rust project, and ``verify_env`` is host-specific
        by design (jobserver FIFO path, RAM-tuned concurrency), so legitimate
        differences there would false-alarm.  A project that DOES care about
        the Rust toolchain declares rustc/cargo as explicit operator probes and
        gets the same signal through ``extra_probes``.

    Raises
    ------
    ValueError
        If ``dimensions`` names a field that is not comparable, OR is an empty
        sequence.  Silently comparing nothing would turn a config typo into a
        permanently-green detector, which is the worst possible failure for a
        detective control — and ``()`` reaches that state without a single
        misspelled name, so it is rejected as the same class of error rather
        than treated as "compare nothing, report faithful".  ``None`` (not
        ``()``) is how a caller asks for every dimension.
    """
    selected = _resolve_env_dimensions(dimensions)

    drifts: list[str] = []
    if "toolchain" in selected and local.toolchain != remote.toolchain:
        drifts.append("toolchain")
    if "verify_env" in selected and dict(local.verify_env) != dict(remote.verify_env):
        drifts.append("verify_env")
    if (
        "sccache_reachable" in selected
        and local.sccache_reachable != remote.sccache_reachable
    ):
        drifts.append("sccache_reachable")
    if "extra_probes" in selected and dict(local.extra_probes) != dict(remote.extra_probes):
        drifts.append("extra_probes")
    return EnvParityVerdict(
        is_faithful=not bool(drifts),
        drift_dimensions=tuple(drifts),
    )


# ---------------------------------------------------------------------------
# ε: capture_env_fingerprint — probe a host's verify env
# ---------------------------------------------------------------------------


# POSIX "command not found" return code.  A remote shell reached over ssh
# already returns 127 when the requested binary does not exist, whereas
# ``asyncio.create_subprocess_exec`` (the LOCAL path) raises FileNotFoundError
# for the same condition.  Normalising the local OSError to this rc is what
# makes a tool that is absent on BOTH hosts produce an IDENTICAL fingerprint
# value on each side, so "uniformly unavailable" reads as parity rather than
# as drift (or, worse, as a crashed local capture).
_PROBE_NOT_FOUND_RC = 127

# Return code ``timeout(1)`` reports for a command it had to kill.  Same
# cross-host-agreement logic as _PROBE_NOT_FOUND_RC: a probe that wedges on
# BOTH hosts records the identical value on each side, so "uniformly slow"
# reads as parity rather than as drift.
_PROBE_TIMEOUT_RC = 124

# Wall-clock ceiling on ONE probe, LOCAL side.  check_env runs inside
# _run_drift_check's `async with git_ops.merge_verify_lease(lane_dir=wt)` block
# and AFTER allocator.acquire_local()/acquire_remote() have taken both verify
# host slots, and _maybe_run_drift_check fires the coroutine with
# asyncio.create_task and applies no timeout of its own — so nothing above this
# would ever reclaim those resources from a hung probe.  The local seam
# (env_probe_local_run, and capture's own _default_subprocess_run fallback) is
# a bare create_subprocess_exec + communicate()
# with no bound at all, and the committed probe set includes
# `npx pyright --version`, which on a cold npm cache reaches the npm registry.
# 30s is generous for a --version query and short against the lease.
_PROBE_TIMEOUT_SECS = 30.0

# Same ceiling for a probe dispatched over ssh, deliberately SHORTER than
# _PROBE_TIMEOUT_SECS so the two bounds cannot race: a wedged REMOTE probe must
# deterministically surface as RunnerUnavailable (-> INCONCLUSIVE) rather than
# as a recorded '<unavailable rc=124>' compared against a real local version,
# which would read as env divergence and file a false L1 against a slow link.
# ssh's own ConnectTimeout=10 in _SSH_BASE_OPTS bounds only the HANDSHAKE; a
# connection that establishes and then hangs is bounded by this and nothing
# else.  RemoteRunner.env_probe_run's master open gets its own bound of this
# size, separate from every probe's, so no single adapter call can exceed it.
_SSH_PROBE_TIMEOUT_SECS = 20.0


async def _probe_run_safe(
    run: Callable[..., Awaitable[tuple[int, str, str]]],
    argv: list[str],
    *,
    timeout: float | None = None,
) -> tuple[int, str, str]:
    """Await ``run(argv)`` bounded by *timeout*, normalising failures to an rc.

    An absent binary must degrade to a recorded rc, never propagate: a single
    missing probe would otherwise abort the whole fingerprint capture.  See
    ``_PROBE_NOT_FOUND_RC`` for why 127 specifically.

    A HUNG probe is the same hazard with a worse blast radius — it holds the
    merge-verify lease and both verify host slots for as long as it runs — so
    it is bounded here and normalised the same way, to ``_PROBE_TIMEOUT_RC``.

    ``timeout=None`` reads the module-level ``_PROBE_TIMEOUT_SECS`` at CALL
    time rather than binding it as a default-argument value, so the ceiling
    stays monkeypatchable (tests cannot afford to wait 30s to observe it).

    EXCEPT-CLAUSE ORDER IS LOAD-BEARING: ``TimeoutError`` is a subclass of
    ``OSError`` in Python 3, so an ``except OSError`` placed first would
    swallow the timeout and misreport a wedged probe as a missing binary.

    Cancelling the inner await can orphan an already-spawned child (the seam is
    injected, so there is no handle to kill here).  Accepted deliberately: the
    point is to stop HOLDING the lease, and the probes are short read-only
    ``--version`` queries, not builds.
    """
    bound = _PROBE_TIMEOUT_SECS if timeout is None else timeout
    try:
        async with asyncio.timeout(bound):
            return await run(argv)
    except TimeoutError:
        return (
            _PROBE_TIMEOUT_RC, '',
            f'probe {argv!r} exceeded {bound}s and was abandoned',
        )
    except OSError as exc:
        return (_PROBE_NOT_FOUND_RC, '', str(exc))


async def capture_env_fingerprint(
    run: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
    *,
    verify_env: Mapping[str, str] | None = None,
    extra_probe_specs: Sequence[tuple[str, list[str]]] = (),
    include_toolchain: bool = True,
) -> EnvFingerprint:
    """Probe a host's verify environment and return a frozen EnvFingerprint.

    Parameters
    ----------
    run:
        Injected async callable ``(argv, *, cwd=None) -> (rc, stdout, stderr)``.
        Defaults to ``_default_subprocess_run`` for local capture; pass an
        ssh-wrapping adapter for remote capture.
    verify_env:
        The verify_env mapping to embed verbatim (not probed — it is operator-
        supplied configuration, not a discovered fact).
    extra_probe_specs:
        Sequence of ``(key, argv)`` pairs for operator-supplied OS-level probes.
        Each argv is issued through ``run``; trimmed stdout is stored under
        ``key``.  When a probe exits non-zero the value is
        ``'<unavailable rc=N>'``.
    include_toolchain:
        Whether to issue the three HARDCODED Rust probes (``rustc --version``,
        ``cargo --version``, ``sccache --show-stats``).  ``True`` (the default)
        preserves every existing caller byte for byte.  ``False`` skips them
        and yields ``toolchain=''`` / ``sccache_reachable=False``, which is
        correct only when the caller will not COMPARE those fields — see
        :meth:`DriftDetector.check_env`, which derives this from its
        ``dimensions``.  The saving is not cosmetic: on the remote side each
        probe is a separate ssh round trip over the probe master, serially, over
        a possibly-WAN link — plus three fewer local subprocess spawns.

    Absent binaries
    ---------------
    Every probe site is routed through :func:`_probe_run_safe`, which catches
    OSError (the FileNotFoundError ``create_subprocess_exec`` raises for a
    binary that does not exist) and normalises it to rc=127 — the same rc an
    ssh remote shell reports for "command not found".  Consequences: a
    rust-less host yields ``toolchain == ''`` and still returns a fingerprint
    rather than raising; an absent sccache yields ``sccache_reachable=False``;
    a genuinely-absent extra probe renders ``'<unavailable rc=127>'`` on BOTH
    the local and the remote side, so it compares equal instead of
    manufacturing drift.
    """
    _run = run if run is not None else _default_subprocess_run

    toolchain = ''
    sccache_reachable = False
    if include_toolchain:
        # Toolchain: rustc --version + cargo --version
        _, rustc_out, _ = await _probe_run_safe(_run, ['rustc', '--version'])
        _, cargo_out, _ = await _probe_run_safe(_run, ['cargo', '--version'])
        toolchain = (rustc_out.strip() + '\n' + cargo_out.strip()).strip()

        # sccache reachability
        sccache_rc, _, _ = await _probe_run_safe(_run, ['sccache', '--show-stats'])
        sccache_reachable = (sccache_rc == 0)

    # Extra probes
    extra_probes: dict[str, str] = {}
    for key, argv in extra_probe_specs:
        probe_rc, probe_out, _ = await _probe_run_safe(_run, list(argv))
        if probe_rc == 0:
            extra_probes[key] = probe_out.strip()
        else:
            extra_probes[key] = f'<unavailable rc={probe_rc}>'

    return EnvFingerprint(
        toolchain=toolchain,
        verify_env=dict(verify_env) if verify_env is not None else {},
        sccache_reachable=sccache_reachable,
        extra_probes=extra_probes,
    )


# ---------------------------------------------------------------------------
# ε: ParityRow + VerdictParityReport + run_verdict_parity + render_parity_report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParityRow:
    """One corpus entry in a verdict-parity run.

    sha:             The merge SHA tested.
    expected_pass:   Operator-supplied expected verdict (None if not specified).
    local_passed:    LocalRunner verdict.
    remote_passed:   RemoteRunner verdict.
    local_category:  LocalRunner result category (for divergence detail).
    remote_category: RemoteRunner result category.
    agree:           True when local_passed == remote_passed.
    matches_expected: True/False when expected_pass is not None; None otherwise.
    """

    sha: str
    expected_pass: bool | None
    local_passed: bool
    remote_passed: bool
    local_category: str
    remote_category: str
    agree: bool
    matches_expected: bool | None

    def to_dict(self) -> dict:
        return {
            "sha": self.sha,
            "expected_pass": self.expected_pass,
            "local_passed": self.local_passed,
            "remote_passed": self.remote_passed,
            "local_category": self.local_category,
            "remote_category": self.remote_category,
            "agree": self.agree,
            "matches_expected": self.matches_expected,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ParityRow:
        return cls(
            sha=d["sha"],
            expected_pass=d["expected_pass"],
            local_passed=d["local_passed"],
            remote_passed=d["remote_passed"],
            local_category=d["local_category"],
            remote_category=d["remote_category"],
            agree=d["agree"],
            matches_expected=d["matches_expected"],
        )


@dataclass(frozen=True)
class VerdictParityReport:
    """Result of a verdict-parity run over a corpus of merge SHAs.

    rows:           One ParityRow per corpus SHA.
    all_agree:      True when every row has agree==True.
    divergent_shas: SHAs where local and remote disagreed.
    """

    rows: tuple[ParityRow, ...]
    all_agree: bool
    divergent_shas: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "rows": [r.to_dict() for r in self.rows],
            "all_agree": self.all_agree,
            "divergent_shas": list(self.divergent_shas),
        }

    @classmethod
    def from_dict(cls, d: dict) -> VerdictParityReport:
        return cls(
            rows=tuple(ParityRow.from_dict(r) for r in d["rows"]),
            all_agree=d["all_agree"],
            divergent_shas=tuple(d["divergent_shas"]),
        )


def parity_report_to_json(report: VerdictParityReport) -> str:
    """Serialise a VerdictParityReport to canonical JSON."""
    return canonical_json(report.to_dict())


def parity_report_from_json(s: str) -> VerdictParityReport:
    """Deserialise a VerdictParityReport from a JSON string."""
    return VerdictParityReport.from_dict(json.loads(s))


async def run_verdict_parity(
    corpus: Sequence[tuple[str, bool | None]],
    local_runner: Any,
    remote_runner: Any,
    spec: MergeVerifySpec,
) -> VerdictParityReport:
    """Run the same merge SHA through BOTH runners and compare verdicts.

    Parameters
    ----------
    corpus:        Sequence of (merge_sha, expected_pass_or_None).
    local_runner:  A VerifyRunner (LocalRunner or equivalent) — called directly.
    remote_runner: A VerifyRunner (RemoteRunner or equivalent) — called directly.
    spec:          The MergeVerifySpec to pass to both runners.

    Each SHA is run through local_runner.run_merge_verify AND
    remote_runner.run_merge_verify independently (NOT via VerifyRunnerPool).
    Agreement is decided on VerifyResult.passed (boolean verdict), per
    PRD §A Invariant 1.
    """
    rows: list[ParityRow] = []
    for sha, expected_pass in corpus:
        try:
            local_result = await local_runner.run_merge_verify(sha, spec)
            remote_result = await remote_runner.run_merge_verify(sha, spec)
        except Exception as exc:
            # A runner failure for one SHA must not discard the whole corpus run.
            # Record an errored row (agree=False, matches_expected=None) and continue.
            error_msg = f"runner_error: {exc}"
            rows.append(ParityRow(
                sha=sha,
                expected_pass=expected_pass,
                local_passed=False,
                remote_passed=False,
                local_category=error_msg,
                remote_category=error_msg,
                agree=False,
                matches_expected=None,
            ))
            continue
        agree = local_result.passed == remote_result.passed
        if expected_pass is None or not agree:
            # matches_expected is undefined when there is no agreed verdict to compare.
            matches_expected = None
        else:
            matches_expected = (local_result.passed == expected_pass)
        rows.append(ParityRow(
            sha=sha,
            expected_pass=expected_pass,
            local_passed=local_result.passed,
            remote_passed=remote_result.passed,
            local_category=getattr(local_result, 'category', ''),
            remote_category=getattr(remote_result, 'category', ''),
            agree=agree,
            matches_expected=matches_expected,
        ))

    divergent_shas = tuple(r.sha for r in rows if not r.agree)
    return VerdictParityReport(
        rows=tuple(rows),
        all_agree=not bool(divergent_shas),
        divergent_shas=divergent_shas,
    )


# ---------------------------------------------------------------------------
# ι: DriftDetector — dual-host same-SHA verdict parity + divergence escalation
# ---------------------------------------------------------------------------

# Sentinel task_id used for dedup'd drift escalation (mirrors harness '__scheduler__').
_DRIFT_SENTINEL = '__drift__'

# Sentinel task_id for the dedup'd ENV-drift escalation (task 4537).
# DELIBERATELY DISTINCT from _DRIFT_SENTINEL above, and not a category
# refinement of it.  The verdict path's dedup calls
# ``has_open_l1(_DRIFT_SENTINEL)`` with NO category argument, and
# EscalationQueue.has_open_l1 counts ANY pending L1 on that task_id when
# category is None (escalation/src/escalation/queue.py::EscalationQueue.
# has_open_l1).  Sharing one sentinel would therefore make an open env-drift
# escalation silently suppress a genuine VERDICT-divergence escalation — the
# alarm that stops unverified code landing on main — and vice versa.  Two
# sentinels make the two dedup namespaces disjoint by construction rather
# than by both filers remembering to pass a category.
_ENV_DRIFT_SENTINEL = '__env_drift__'

# Escalation category for env divergence.  A named constant rather than two
# string literals because the dedup pre-check and the filed Escalation MUST
# spell it identically.  It must also be registered in
# escalation/src/escalation/categories.py::EscalationCategory: has_open_l1 and
# submit both refuse an unregistered category, and check_env_safely would
# swallow that refusal, so the detector would never file.
_ENV_DIVERGENCE_CATEGORY = 'verify_env_divergence'


class DriftVerdict(StrEnum):
    """Outcome of a single DriftDetector.check() call."""
    AGREE = 'agree'
    DIVERGE = 'diverge'
    INCONCLUSIVE = 'inconclusive'


@dataclass(frozen=True)
class DriftCheckResult:
    """Result of one DriftDetector.check() call.

    Fields
    ------
    merge_sha:     The SHA that was checked.
    verdict:       AGREE / DIVERGE / INCONCLUSIVE.
    local_passed:  bool verdict from the local runner (None when INCONCLUSIVE).
    remote_passed: bool verdict from the remote runner (None when INCONCLUSIVE).
    local_category:  VerifyResult.category from the local runner, defaulting to ''.
    remote_category: VerifyResult.category from the remote runner, defaulting to ''.
                   Both are always populated when a comparison actually happened,
                   and both stay '' when INCONCLUSIVE (nothing was compared --
                   `verdict` is the disambiguator, exactly as it is for
                   local_passed/remote_passed, which stay None there even when
                   the local arm genuinely produced a result).  '' is ALSO the
                   ordinary value for a clean verify result carrying no sentinel
                   category, so '' never means "missing".  A non-empty value such
                   as 'merge_flake_suppressed' marks an arm whose verdict came
                   from a sentinel path rather than a clean first-pass run.
    escalated:     True when a new divergence escalation was submitted.
    quarantined:   True when the remote runner was quarantined.
    """
    merge_sha: str
    verdict: DriftVerdict
    local_passed: bool | None = None
    remote_passed: bool | None = None
    # Field order mirrors ParityRow (local_passed, remote_passed, local_category,
    # remote_category) -- the sibling record of the same two-arm comparison.
    local_category: str = ''
    remote_category: str = ''
    escalated: bool = False
    quarantined: bool = False


@dataclass(frozen=True)
class EnvDriftCheckResult:
    """Result of one DriftDetector.check_env() call (task 4537, Lever C).

    Sibling of DriftCheckResult, and deliberately a SEPARATE type: the two
    checks answer different questions (do the hosts AGREE? vs are the hosts
    the SAME?) and, crucially, have different remedies.  DriftCheckResult
    carries a `quarantined` flag; this one does not, because env divergence
    never benches a host — see check_env's fail-safe note.

    Fields
    ------
    verdict:          AGREE / DIVERGE / INCONCLUSIVE.
    is_faithful:      True when every compared dimension matched.  ALSO True
                      when the verdict is INCONCLUSIVE, i.e. when the check
                      could not be taken: a caller gating an alarm on
                      ``not is_faithful`` must not fire because a host was
                      unreachable.  Read ``verdict`` to tell "the hosts match"
                      from "we do not know".
    drift_dimensions: EnvFingerprint field names that differed (empty when
                      faithful or inconclusive).
    local_probes:     The local host's extra_probes mapping ({} when unprobed).
    remote_probes:    The remote host's extra_probes mapping ({} when unprobed).
    escalated:        True when a NEW env-divergence escalation was submitted
                      (False when deduped against an already-open L1).
    unavailable_reason: str() of the RunnerUnavailable that made the check
                      INCONCLUSIVE — for a remote, ssh's own stderr via
                      ``RemoteRunner._probe_ssh`` — so a dispatcher-side fault
                      such as an unbindable ControlPath can be told from an
                      unreachable host.  None on every other result, including
                      the INCONCLUSIVE guards for a check that was not taken.
                      Construction rejects a reason on anything but a faithful
                      INCONCLUSIVE, because check_env_safely logs it as one.
    """
    verdict: DriftVerdict
    is_faithful: bool
    drift_dimensions: tuple[str, ...] = ()
    local_probes: Mapping[str, str] = dataclasses.field(default_factory=dict)
    remote_probes: Mapping[str, str] = dataclasses.field(default_factory=dict)
    escalated: bool = False
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if self.unavailable_reason is None:
            return
        if self.verdict is not DriftVerdict.INCONCLUSIVE or not self.is_faithful:
            raise ValueError(
                'EnvDriftCheckResult: unavailable_reason is set only on a faithful '
                f'INCONCLUSIVE; got verdict={self.verdict}, '
                f'is_faithful={self.is_faithful}, '
                f'unavailable_reason={self.unavailable_reason!r}'
            )


class DriftDetector:
    """Periodically checks that local + remote return the same verdict for a merge SHA.

    PRD §8 / §B B4/B5 (task ι).

    On agree  → emit EventType.verdict_parity_ok (no escalation).
    On diverge → dedup'd L1 blocking escalation + quarantine the remote runner.
    On inconclusive (no eligible remote, or a runner raised RunnerUnavailable)
    → no verdict; a remote's RunnerUnavailable is reported to the pool's
    ``on_unavailable`` sink so the merge worker benches it by kind.

    The detector runs the two legs itself, concurrently (not via
    run_verdict_parity), so it can distinguish RunnerUnavailable (transport ≠
    divergence, Invariant 5) from a genuine two-verdict disagreement.
    """

    def __init__(
        self,
        pool: VerifyRunnerPool,
        *,
        event_store: Any = None,
        escalation_queue: Any = None,
        task_id: str | None = None,
        every_n_lands: int = 20,
    ) -> None:
        self._pool = pool
        self._event_store = event_store
        self._escalation_queue = escalation_queue
        self._task_id = task_id
        if every_n_lands <= 0:
            raise ValueError(
                f'every_n_lands must be a positive integer, got {every_n_lands!r}'
            )
        self._every_n_lands = every_n_lands

    def should_sample(self, land_count: int) -> bool:
        """Return True when land_count is a positive multiple of every_n_lands.

        Realises PRD §10 Open Q2 as a pure in-code cadence predicate.
        """
        return land_count > 0 and land_count % self._every_n_lands == 0

    async def check(
        self,
        merge_sha: str,
        spec: MergeVerifySpec,
        *,
        on_leg_done: Callable[[VerifyRunner], Awaitable[None]] | None = None,
    ) -> DriftCheckResult:
        """Run *merge_sha* on both runners at once and compare verdicts.

        *on_leg_done* is awaited once per leg, with that leg's runner, as soon
        as the leg ends (pass, fail or raise), so a caller can free that host
        while the other leg still runs.  A remote RunnerUnavailable is reported
        before its leg's *on_leg_done*.  A leg is never cancelled because its
        sibling failed; an unexpected leg exception is raised once both legs
        have ended.

        Returns DriftCheckResult.  Side-effects:
        - AGREE   → emit verdict_parity_ok event (None-safe), whose data carries
          merge_sha, local_runner, remote_runner, passed, and both arms'
          local_category / remote_category ('' for a clean, sentinel-free arm).
        - DIVERGE → dedup'd L1 escalation (None-safe) + quarantine remote.
        - INCONCLUSIVE → no verdict side-effects; a remote RunnerUnavailable is
          reported through ``pool.report_unavailable``.
        """
        local = self._pool.local_runner
        remote = self._pool.eligible_remote()
        if local is None or remote is None:
            return DriftCheckResult(merge_sha=merge_sha, verdict=DriftVerdict.INCONCLUSIVE)

        results = await self._run_legs(local, remote, merge_sha, spec, on_leg_done)
        if results is None:
            # No verdict ≠ divergence (Invariant 5): a closed/flaky host must
            # never raise a false drift alarm.
            return DriftCheckResult(merge_sha=merge_sha, verdict=DriftVerdict.INCONCLUSIVE)
        local_result, remote_result = results

        local_passed = local_result.passed
        remote_passed = remote_result.passed
        # Same defensive getattr form run_verdict_parity uses: merge_drift wraps
        # this whole check in a broad `except Exception`, so a bare .category
        # AttributeError against an odd result object would silently kill the
        # detective control rather than degrade one telemetry field.
        local_category = getattr(local_result, 'category', '')
        remote_category = getattr(remote_result, 'category', '')

        if local_passed == remote_passed:
            # Agree — emit verdict_parity_ok event.
            if self._event_store is not None:
                from orchestrator.event_store import EventType
                self._event_store.emit(
                    EventType.verdict_parity_ok,
                    task_id=self._task_id,
                    data={
                        'merge_sha': merge_sha,
                        'local_runner': local.name,
                        'remote_runner': remote.name,
                        'passed': local_passed,
                        # Emitted UNCONDITIONALLY ('' for a clean arm) so the
                        # payload shape is uniform across every drift parity
                        # event -- a consumer never has to tell an absent key
                        # apart from a clean result.
                        'local_category': local_category,
                        'remote_category': remote_category,
                    },
                )
            return DriftCheckResult(
                merge_sha=merge_sha,
                verdict=DriftVerdict.AGREE,
                local_passed=local_passed,
                remote_passed=remote_passed,
                local_category=local_category,
                remote_category=remote_category,
            )

        # Diverge — dedup'd escalation + quarantine.
        escalated = False
        if self._escalation_queue is not None and not self._escalation_queue.has_open_l1(_DRIFT_SENTINEL):
            from escalation.models import Escalation
            # Explain the suppression sentinel ONLY when an arm actually carries it.
            # The structured local_category=/remote_category= echo below stays
            # unconditional (that is the task's always-populated contract); it is
            # just this ~40-word operator footnote that would otherwise dilute
            # every divergence escalation with hypothetical guidance.
            # The literal is matched, not imported: the only cycle-safe home for a
            # shared constant is verify.py, which this task does not own.  A rename
            # there degrades to "footnote not shown" -- never to a lost signal, since
            # the raw category is still echoed verbatim in the structured fields.
            suppression_note = ''
            if 'merge_flake_suppressed' in (local_category, remote_category):
                suppression_note = (
                    ' A category of "merge_flake_suppressed" on either arm means that '
                    "arm's green came from an isolated flake-suppression rerun "
                    '(verify.apply_merge_flake_suppression), not a clean first-pass '
                    'run -- weigh that when deciding which host is wrong.'
                )
            esc = Escalation(
                id=self._escalation_queue.make_id(_DRIFT_SENTINEL),
                task_id=_DRIFT_SENTINEL,
                agent_role='orchestrator-drift-detector',
                severity='blocking',
                level=1,
                category='verify_drift_divergence',
                summary=(
                    f'Drift detected for {merge_sha}: '
                    f'local={local_passed} remote={remote_passed}'
                ),
                detail=(
                    f'merge_sha={merge_sha!r} local_runner={local.name!r} '
                    f'({local_passed}, local_category={local_category!r}) '
                    f'remote_runner={remote.name!r} '
                    f'({remote_passed}, remote_category={remote_category!r}). '
                    f'A remote PASS / local FAIL split can land unverified code on main.'
                    f'{suppression_note}'
                ),
                suggested_action='Re-prove laptop env via run_verdict_parity; call pool.clear_quarantine after parity is restored.',
            )
            self._escalation_queue.submit(esc)
            escalated = True

        # Quarantine unconditionally (even if the escalation was deduped).
        self._pool.quarantine(remote.name)

        return DriftCheckResult(
            merge_sha=merge_sha,
            verdict=DriftVerdict.DIVERGE,
            local_passed=local_passed,
            remote_passed=remote_passed,
            local_category=local_category,
            remote_category=remote_category,
            escalated=escalated,
            quarantined=True,
        )

    async def _run_legs(
        self,
        local: VerifyRunner,
        remote: VerifyRunner,
        merge_sha: str,
        spec: MergeVerifySpec,
        on_leg_done: Callable[[VerifyRunner], Awaitable[None]] | None,
    ) -> tuple[VerifyResult, VerifyResult] | None:
        """Both legs' results, or None when either leg's runner was unavailable."""

        async def _leg(runner: VerifyRunner) -> VerifyResult:
            try:
                return await runner.run_merge_verify(merge_sha, spec)
            except RunnerUnavailable as exc:
                if runner is remote:
                    # Benched BEFORE on_leg_done frees its slot, so nothing is
                    # dispatched onto a host that just failed.
                    self._pool.report_unavailable(runner.name, exc)
                raise
            finally:
                if on_leg_done is not None:
                    await on_leg_done(runner)

        local_outcome, remote_outcome = await asyncio.gather(
            _leg(local), _leg(remote), return_exceptions=True,
        )
        for outcome in (local_outcome, remote_outcome):
            if isinstance(outcome, BaseException) and not isinstance(outcome, RunnerUnavailable):
                raise outcome
        if isinstance(local_outcome, BaseException) or isinstance(remote_outcome, BaseException):
            return None
        return local_outcome, remote_outcome

    async def check_env(
        self,
        probe_specs: Sequence[tuple[str, list[str]]],
        *,
        local_run: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
        dimensions: Sequence[str] = ('extra_probes',),
    ) -> EnvDriftCheckResult:
        """Compare the local and remote hosts' ENVIRONMENTS, not their verdicts.

        ``check()`` above asks whether the two hosts reached the same verdict
        for one SHA.  Two hosts running different tool versions answer that
        question identically on almost every commit — and diverge exactly on
        the one that matters.  This asks the prior question: are they running
        the same tools at all?

        Captures an EnvFingerprint on each host through the SAME
        :func:`capture_env_fingerprint` (local via *local_run* /
        :func:`env_probe_local_run`, remote via ``await remote.env_probe_run()``),
        then compares them under :func:`compare_env_fingerprints` scoped to
        *dimensions*.

        THE PROBE SEAM IS THE VERIFY SEAM, on both sides: the remote probes go
        through the same non-login ssh shell a remote verify runs in, and the
        local ones through the same ``verify._target_subprocess_env`` scrub a
        local verify command is spawned under.  A fingerprint captured under
        anything else measures the wrong environment and reports divergence
        that no verify run would ever experience.

        Parameters
        ----------
        probe_specs:
            ``(key, argv)`` pairs from ``config.verify_env_probes``.  Empty
            (the shipped default) means the detector is off.
        local_run:
            Injected local run seam.  None uses :func:`env_probe_local_run` —
            the VERIFY seam (``verify._target_subprocess_env``, cwd ``$HOME``),
            deliberately not ``capture_env_fingerprint``'s own
            ``_default_subprocess_run`` default, which would inherit the
            daemon's ``uv run`` venv activation and report the daemon's
            interpreter instead of the host's.
        dimensions:
            Compared EnvFingerprint fields.  Defaults to ``('extra_probes',)``
            — only what the operator explicitly declared.  toolchain and
            sccache_reachable are hardcoded RUST probes that would manufacture
            drift on a Python project, and verify_env is host-specific by
            design (jobserver FIFO path, RAM-tuned concurrency).

        Side-effects
        ------------
        AGREE → emit ``verify_env_parity_ok`` (None-safe).
        DIVERGE → emit ``verify_env_divergence`` + one deduped L1 escalation.
        INCONCLUSIVE → no event, no escalation.  When a runner raised
        RunnerUnavailable its message is kept on ``unavailable_reason``, which
        :meth:`check_env_safely` logs once at INFO; every other INCONCLUSIVE
        carries None.
        INCONCLUSIVE covers every reason the check could not be TAKEN — no
        probes declared, no local runner, no eligible remote (including one
        the verdict path just quarantined), a remote that is not a
        RemoteRunner, or a transport failure (an UNREACHABLE host, which ssh
        reports as rc=255 and ``RemoteRunner.env_probe_run`` converts into
        RunnerUnavailable) — never a finding about the hosts.  Alarming on any
        of those would train operators to ignore the alarm, and here it would
        do worse than that: the L1 dedups on
        ``(_ENV_DRIFT_SENTINEL, _ENV_DIVERGENCE_CATEGORY)``, so one false
        alarm filed against a sleeping laptop suppresses the genuine one until
        a human resolves it.

        Raises
        ------
        ValueError
            If *dimensions* names an unknown field or is empty.  Deliberately
            NOT folded into INCONCLUSIVE: those are host conditions, this is a
            caller/config error, and an empty selection would otherwise report
            every pair of hosts as faithful.  :meth:`check_env_safely` catches
            it and logs at WARNING, so the mistake is visible rather than a
            permanently-green detector.

        FAIL-SAFE, NOT FAIL-CLOSED
        --------------------------
        This method NEVER calls ``self._pool.quarantine``, unlike ``check()``.
        A verdict split can land unverified code on main, so benching the
        remote is proportionate there.  A probe-version skew is a loud
        operator signal, and auto-benching a verify host over a cosmetic
        difference would cost more than the divergence it reports.  Whether
        env drift should ever quarantine is an operator policy decision, not
        one for this detector to make silently.
        """
        # Validate the SELECTION before anything else, including before the
        # no-probes guard.  An unknown or empty `dimensions` is a caller error,
        # not a host condition, and the two must not be conflated: returning
        # INCONCLUSIVE for it would hide the mistake behind the same quiet
        # degradation that a sleeping laptop produces, and comparing an empty
        # selection would emit a verify_env_parity_ok affirming a parity that
        # was never measured.  Resolved here rather than left to
        # compare_env_fingerprints so the rejection costs no ssh round trips.
        selected_dimensions = _resolve_env_dimensions(dimensions)

        inconclusive = EnvDriftCheckResult(
            verdict=DriftVerdict.INCONCLUSIVE, is_faithful=True
        )

        # Guard order is load-bearing: the no-probes case is checked FIRST so
        # the shipped default (verify_env_probes: []) costs nothing and touches
        # neither host — "off" must mean off, not "probed and compared nothing".
        if not probe_specs:
            return inconclusive

        local = self._pool.local_runner
        remote = self._pool.eligible_remote()
        if local is None or remote is None:
            # Lever C not configured, or the verdict path already quarantined
            # the remote.  Mirrors check()'s same-shaped guard.
            return inconclusive

        # Duck-typed rather than a Protocol method: env_probe_run is a
        # RemoteRunner affordance, and widening the VerifyRunner Protocol for
        # it would force every stand-in and test double to grow an ssh probe
        # seam it has no use for.
        probe_run = getattr(remote, 'env_probe_run', None)
        if probe_run is None:
            return inconclusive

        # REMOTE FIRST, deliberately.  The remote capture is the one that can
        # fail — it is an ssh round trip to a host that may be asleep — while
        # the local capture spawns a real subprocess per probe (plus the three
        # hardcoded Rust ones) through capture's default seam.  Probing the
        # local host first spends all of that building a fingerprint that is
        # then discarded the moment the remote turns out to be unreachable,
        # which on the production path is EVERY drift check taken while the
        # laptop is closed.  Ordering it this way also keeps a caller that
        # supplies an unusable remote off the local machine entirely.
        # Do not PROBE what will not be COMPARED.  The three hardcoded Rust
        # probes are skipped unless `dimensions` actually reads them, which on
        # the production path (('extra_probes',)) it never does — the same
        # reasoning that scopes the comparison in the first place.  Derived
        # from the selection rather than hardcoded off so a caller that DOES
        # ask for toolchain/sccache_reachable still gets a real answer instead
        # of a silent ''/False that would compare equal on every pair of hosts.
        include_toolchain = bool(
            {'toolchain', 'sccache_reachable'} & selected_dimensions
        )
        try:
            remote_fp = await capture_env_fingerprint(
                await probe_run(),
                extra_probe_specs=probe_specs,
                include_toolchain=include_toolchain,
            )
            local_fp = await capture_env_fingerprint(
                # NOT capture's own default (_default_subprocess_run): that is
                # a bare create_subprocess_exec with no env=, so it would probe
                # under the orchestrator daemon's venv activation rather than
                # under the verify environment.  See env_probe_local_run.
                local_run if local_run is not None else env_probe_local_run,
                extra_probe_specs=probe_specs,
                include_toolchain=include_toolchain,
            )
        except RunnerUnavailable as exc:
            # Invariant 5: transport failure is not divergence.  A closed or
            # flaky laptop must never raise a false env-skew alarm — the same
            # reasoning check() applies to a failed verify dispatch.
            #
            # This arm is REACHED on the production seam, not decorative:
            # RemoteRunner.env_probe_run converts ssh's rc=255 (and an ssh
            # spawn failure) into RunnerUnavailable precisely so an unreachable
            # host lands here instead of comparing '<unavailable rc=255>'
            # against real local versions and alarming on every declared tool.
            return EnvDriftCheckResult(
                verdict=DriftVerdict.INCONCLUSIVE,
                is_faithful=True,
                unavailable_reason=str(exc),
            )

        parity = compare_env_fingerprints(local_fp, remote_fp, dimensions=dimensions)

        if parity.is_faithful:
            if self._event_store is not None:
                from orchestrator.event_store import EventType
                self._event_store.emit(
                    EventType.verify_env_parity_ok,
                    task_id=self._task_id,
                    data={
                        'local_runner': local.name,
                        'remote_runner': remote.name,
                        'probe_keys': sorted(local_fp.extra_probes),
                        'dimensions': list(dimensions),
                    },
                )
            return EnvDriftCheckResult(
                verdict=DriftVerdict.AGREE,
                is_faithful=True,
                local_probes=dict(local_fp.extra_probes),
                remote_probes=dict(remote_fp.extra_probes),
            )

        # Diverge — name the offending probes, emit, and file ONE deduped L1.
        # Only the keys that actually differ are reported: a run where pyright
        # agrees and uv skews must point at uv, not at "extra_probes changed".
        diverging_probes = {
            key: {
                'local': local_fp.extra_probes.get(key, ''),
                'remote': remote_fp.extra_probes.get(key, ''),
            }
            for key in sorted(set(local_fp.extra_probes) | set(remote_fp.extra_probes))
            if local_fp.extra_probes.get(key) != remote_fp.extra_probes.get(key)
        }

        if self._event_store is not None:
            from orchestrator.event_store import EventType
            self._event_store.emit(
                EventType.verify_env_divergence,
                task_id=self._task_id,
                data={
                    'local_runner': local.name,
                    'remote_runner': remote.name,
                    'drift_dimensions': list(parity.drift_dimensions),
                    'diverging_probes': diverging_probes,
                },
            )

        escalated = False
        if self._escalation_queue is not None and not self._escalation_queue.has_open_l1(
            _ENV_DRIFT_SENTINEL, category=_ENV_DIVERGENCE_CATEGORY
        ):
            from escalation.models import Escalation
            # diverging_probes is empty whenever a caller scopes `dimensions`
            # at something with no per-probe detail (toolchain, verify_env,
            # sccache_reachable).  The production path never does, but this is
            # a public parameter, and an L1 whose one-line summary trails off
            # after the colon tells an operator nothing.  Degrade to naming
            # the dimensions and pointing at the event payload instead.
            offenders = ', '.join(diverging_probes) or (
                'no per-probe detail for this dimension — read the '
                'verify_env_divergence event'
            )
            skew = ', '.join(
                f'{key}: local={vals["local"]!r} remote={vals["remote"]!r}'
                for key, vals in diverging_probes.items()
            ) or 'none (the divergence is outside extra_probes)'
            esc = Escalation(
                id=self._escalation_queue.make_id(_ENV_DRIFT_SENTINEL),
                task_id=_ENV_DRIFT_SENTINEL,
                agent_role='orchestrator-env-drift-detector',
                severity='blocking',
                level=1,
                category=_ENV_DIVERGENCE_CATEGORY,
                summary=(
                    f'Host env divergence in {"/".join(parity.drift_dimensions)}: '
                    f'{offenders}'
                ),
                detail=(
                    f'local_runner={local.name!r} remote_runner={remote.name!r} '
                    f'drift_dimensions={list(parity.drift_dimensions)!r}. '
                    f'Diverging probes — {skew}. '
                    f'The two hosts are not running the same tools, so their verify '
                    f'verdicts are not interchangeable: they will agree on almost '
                    f'every commit and diverge on the one where the version matters. '
                    f'The remote has NOT been quarantined (env drift is a detective '
                    f'control, not a gate).'
                ),
                suggested_action=(
                    'Pin the diverging tool to one version across both hosts (or '
                    'install the matching version on the lagging host), then re-run '
                    'the drift check to confirm parity is restored.'
                ),
            )
            self._escalation_queue.submit(esc)
            escalated = True

        # NO self._pool.quarantine call here — see this method's docstring.
        # check() quarantines because a verdict split can land unverified code
        # on main; a probe-version skew does not, and benching a verify host
        # over a cosmetic difference would cost more than the finding.
        return EnvDriftCheckResult(
            verdict=DriftVerdict.DIVERGE,
            is_faithful=False,
            drift_dimensions=parity.drift_dimensions,
            local_probes=dict(local_fp.extra_probes),
            remote_probes=dict(remote_fp.extra_probes),
            escalated=escalated,
        )

    async def check_env_safely(self, probes: Sequence[EnvProbeConfig]) -> None:
        """:meth:`check_env` over ``config.verify_env_probes``, for the land-hook drift path.

        Call it BEFORE :meth:`check`: ``check`` quarantines the remote on
        verdict divergence, after which there is no eligible remote and the
        env check could only ever report INCONCLUSIVE.

        Never raises.  The verdict check that follows is the load-bearing
        alarm, and this is a newer detective in front of it, so any failure
        here — an ssh probe hanging up, a malformed argv, a bug in
        ``check_env``, its ValueError for a bad selection — is logged at
        WARNING with the traceback and swallowed rather than allowed to skip
        ``check``.  An INCONCLUSIVE caused by RunnerUnavailable is logged once
        at INFO with its ``unavailable_reason``.
        """
        try:
            result = await self.check_env(
                [(probe.key, list(probe.argv)) for probe in probes]
            )
        except Exception:
            logger.warning(
                'Env drift check failed for task %s; ignoring (detective control)',
                self._task_id,
                exc_info=True,
            )
        else:
            if result.unavailable_reason is not None:
                logger.info(
                    'Env drift check inconclusive for task %s '
                    '(runner unavailable, not an alarm): %s',
                    self._task_id,
                    result.unavailable_reason,
                )


def render_parity_report(report: VerdictParityReport) -> str:
    """Render a VerdictParityReport as a Markdown string.

    Structure
    ---------
    - Headline verdict (PASS / DIVERGENCE DETECTED)
    - Results table: sha | expected | local | remote | agree
    - Divergence callout listing divergent SHAs (when non-empty)
    """
    lines: list[str] = []

    # Headline verdict
    lines.append("# Verdict Parity Report\n")
    if report.all_agree:
        lines.append("**Overall verdict: ✅ PASS — parity holds across all corpus SHAs.**\n")
    else:
        lines.append(
            f"**Overall verdict: ❌ DIVERGENCE DETECTED — "
            f"{len(report.divergent_shas)} SHA(s) disagree.**\n"
        )

    # Results table
    lines.append("## Results\n")
    lines.append("| sha | expected | local | remote | agree |")
    lines.append("|-----|----------|-------|--------|-------|")
    for row in report.rows:
        expected_str = "pass" if row.expected_pass else ("fail" if row.expected_pass is False else "—")
        local_str = "✅" if row.local_passed else "❌"
        remote_str = "✅" if row.remote_passed else "❌"
        agree_str = "✅" if row.agree else "❌"
        lines.append(
            f"| `{row.sha}` | {expected_str} | {local_str} | {remote_str} | {agree_str} |"
        )

    # Divergence callout
    if report.divergent_shas:
        lines.append("\n## Divergent SHAs\n")
        lines.append("The following SHAs produced different verdicts on local vs remote:\n")
        for sha in report.divergent_shas:
            lines.append(f"- `{sha}`")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# κ: SccacheStats + parse_sccache_stats + capture_sccache_stats
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SccacheStats:
    """Parsed output of ``sccache --show-stats`` (κ signal: shared-backend hit rate).

    Fields
    ------
    compile_requests:  Total compilation requests processed.
    cache_hits:        Aggregate cache hits (NOT the per-language breakdown).
    cache_misses:      Total cache misses.
    cache_location:    Raw ``Cache location`` value from the stats output, e.g.
                       ``"Redis: redis://orch:6379"`` or ``"Local disk: /path"``.
    probe_ok:          True when the ``sccache --show-stats`` subprocess exited 0;
                       False when the daemon was unreachable or returned non-zero.
                       Defaults to True (parse_sccache_stats never sets it to False;
                       capture_sccache_stats sets it based on the subprocess rc).

    Properties
    ----------
    hit_rate:           cache_hits / (cache_hits + cache_misses); 0.0 when denominator 0.
    is_shared_backend:  True when cache_location is non-empty and does NOT start with
                        'local disk' (case-insensitive).  Makes remote_hit_rate > 0 a
                        faithful proxy for "served by the shared backend."
    remote_hit_rate:    hit_rate when is_shared_backend, else 0.0.
    remote_hits:        cache_hits when is_shared_backend, else 0.
    """

    compile_requests: int
    cache_hits: int
    cache_misses: int
    cache_location: str
    probe_ok: bool = True

    @property
    def hit_rate(self) -> float:
        denom = self.cache_hits + self.cache_misses
        return self.cache_hits / denom if denom > 0 else 0.0

    @property
    def is_shared_backend(self) -> bool:
        loc = self.cache_location.strip().lower()
        return bool(loc) and not loc.startswith('local disk')

    @property
    def remote_hit_rate(self) -> float:
        return self.hit_rate if self.is_shared_backend else 0.0

    @property
    def remote_hits(self) -> int:
        return self.cache_hits if self.is_shared_backend else 0


def parse_sccache_stats(output: str) -> SccacheStats:
    """Parse the text output of ``sccache --show-stats`` into a SccacheStats.

    Uses EXACT label matching so the ``Cache hits`` aggregate is not confused
    with ``Cache hits (Rust)`` or other per-language breakdown lines.
    """
    compile_requests = 0
    cache_hits = 0
    cache_misses = 0
    cache_location = ''

    # Numeric labels: extract the LAST whitespace-delimited token as an integer.
    # We require EXACT label == expected text (before the numeric column) so
    # "Cache hits (Rust)" is never mistaken for "Cache hits".
    def _extract_int(label_expected: str, s: str) -> int | None:
        if not s.startswith(label_expected):
            return None
        # The remainder after the label must consist of EXACTLY ONE token and
        # that token must be an integer.  This rejects both parenthesised
        # variants ("Cache hits (Rust)") and suffix-word variants like
        # "Compile requests executed   N" that also start with the expected
        # prefix but carry extra words before the numeric column.
        remainder = s[len(label_expected):]
        if not remainder:
            return None
        toks = remainder.split()
        if len(toks) != 1:
            return None
        try:
            return int(toks[0])
        except ValueError:
            return None

    for line in output.splitlines():
        # Strip leading whitespace; skip blank lines.
        stripped = line.strip()
        if not stripped:
            continue

        # ``Cache location`` is a string value — extract the remainder after label.
        if stripped.startswith('Cache location'):
            rest = stripped[len('Cache location'):].strip()
            # Remove a leading colon if present (e.g. "Cache location      Redis: …")
            if rest.startswith(':'):
                rest = rest[1:].strip()
            cache_location = rest
            continue

        v = _extract_int('Compile requests', stripped)
        if v is not None:
            compile_requests = v
            continue

        v = _extract_int('Cache hits', stripped)
        if v is not None:
            cache_hits = v
            continue

        v = _extract_int('Cache misses', stripped)
        if v is not None:
            cache_misses = v

    return SccacheStats(
        compile_requests=compile_requests,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        cache_location=cache_location,
    )


async def capture_sccache_stats(
    run: Callable[..., Awaitable[tuple[int, str, str]]] | None = None,
) -> SccacheStats:
    """Probe the local sccache daemon and return a SccacheStats.

    This is the operational hook for the κ signal ("sccache --show-stats after
    a warm run").  Callers compute ``remote_hit_rate`` on the result to verify
    that the shared backend is being used.

    Parameters
    ----------
    run:
        Injected async callable ``(argv, *, cwd=None) -> (rc, stdout, stderr)``.
        Defaults to ``_default_subprocess_run`` for local capture; pass an
        ssh-wrapping adapter for remote capture.
    """
    _run = run if run is not None else _default_subprocess_run
    rc, stdout, _ = await _run(['sccache', '--show-stats'])
    stats = parse_sccache_stats(stdout)
    if rc != 0:
        # Daemon absent or returned non-zero — surface the failure so callers
        # can distinguish a probe error from a legitimately cold shared cache
        # (which would also yield all-zero stats but with probe_ok=True).
        return dataclasses.replace(stats, probe_ok=False)
    return stats


# ---------------------------------------------------------------------------
# κ: ColdWarmVerifyDelta + delta_to_json / delta_from_json
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColdWarmVerifyDelta:
    """Cold-vs-warm laptop-verify wall-time delta (κ signal, PRD G6).

    Records the measured cold/warm times and the derived speedup ratio.
    Per PRD G6 the ~1× warm multiplier is an EXPECTATION, not a gate:
    this type carries no threshold assertion.

    Fields
    ------
    cold_secs:  Wall-clock time for a cold (no shared-cache) verify run.
    warm_secs:  Wall-clock time for a warm (shared-cache) verify run.

    Properties
    ----------
    speedup:    cold_secs / warm_secs; 0.0 when warm_secs == 0 (documented guard).
    """

    cold_secs: float
    warm_secs: float

    @property
    def speedup(self) -> float:
        """cold_secs / warm_secs; 0.0 when warm_secs == 0 (zero-guard, not inf)."""
        if self.warm_secs == 0.0:
            return 0.0
        return self.cold_secs / self.warm_secs

    def to_dict(self) -> dict:
        return {'cold_secs': self.cold_secs, 'warm_secs': self.warm_secs}

    @classmethod
    def from_dict(cls, d: dict) -> ColdWarmVerifyDelta:
        return cls(cold_secs=float(d['cold_secs']), warm_secs=float(d['warm_secs']))


def delta_to_json(d: ColdWarmVerifyDelta) -> str:
    """Serialize a ColdWarmVerifyDelta to a byte-canonical JSON string (sort_keys=True)."""
    return canonical_json(d.to_dict())


def delta_from_json(s: str) -> ColdWarmVerifyDelta:
    """Deserialize a ColdWarmVerifyDelta from a JSON string produced by delta_to_json."""
    return ColdWarmVerifyDelta.from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# β: HostLease + HostAllocator — per-host slots, config-selected order (verify_host_policy), cancel-aware release
# ---------------------------------------------------------------------------

# Slot state constants
_SLOT_FREE = 'FREE'
_SLOT_BUSY = 'BUSY'
_SLOT_PARKED = 'PARKED'   # cancel-fail path: held + non-acquirable, pending pgrep probe

# Which writer freed a PARKED slot — carried on the un-PARK log line.
UnparkSource = Literal['inline_probe', 'reprobe_sweep', 'readmit', 'release', 'unpark']

# Wire vocabulary for the slot constants above (task 3275).  Derived from the
# constants rather than re-spelled so the two can never drift apart.  Consumers
# of HostAllocator.host_states() see ONLY these lowercase strings, never the
# internal _SLOT_* spelling — see host_states() for the rationale.
_SLOT_WIRE = {
    _SLOT_FREE: 'free',
    _SLOT_BUSY: 'busy',
    _SLOT_PARKED: 'parked',
}


@dataclass(frozen=True)
class HostLease:
    """A held slot for a verify-host.  Returned by HostAllocator.acquire().

    Never held by the main-health probe (task 2565) — that classifier is
    leaseless by design; see :class:`HostAllocator`'s cross-ref note.

    Fields
    ------
    name      : host name (matches RemoteRunner.name, or 'local' for the local slot)
    runner    : the VerifyRunner instance assigned to this slot
    is_local  : True when name == 'local' (LocalRunner)
    reason    : why :meth:`HostAllocator.acquire` granted this host; None for a
                lease taken by ``acquire_local``/``acquire_remote`` directly
    """

    name: str
    runner: Any
    is_local: bool
    reason: RunnerReason | None = None


def _with_reason(lease: HostLease | None, reason: RunnerReason) -> HostLease | None:
    return None if lease is None else dataclasses.replace(lease, reason=reason)


@dataclass(eq=False)
class _SlotClaim:
    """A claimant parked in :meth:`HostAllocator.acquire_local_when_free`."""

    local_factory: Any
    lease: asyncio.Future[HostLease]


class HostAllocator:
    """Worker-lifetime host allocator: one slot per host, config-selected order.

    Cross-ref (task 2565): the main-health probe
    (:func:`~orchestrator.verify.verify_failure_is_preexisting_on_main`) is
    intentionally leaseless and is NEVER routed through this allocator — it
    never calls ``acquire_local``/``acquire_remote``, so its classification
    work never occupies a slot here and a host's occupancy in this allocator
    never reflects a main-health probe running.

    Selection policy: chosen by ``OrchestratorConfig.verify_host_policy`` and
    supplied to :meth:`acquire` per call (task 5097 / PRD task C′).
    ``'prefer_local'`` — the default, and β decision 1's original order — takes
    local as the trust anchor and lets remotes take overflow only when local is
    busy.  ``'prefer_remote'`` inverts it, so a free remote absorbs verify load
    instead of idling while the lane serialises on local.

    The policy is NEVER captured on the allocator.  ``_ensure_host_allocator``
    caches one allocator for the worker's whole lifetime, so a captured policy
    could not change without a process restart; reading it per call is what
    makes the green-tier ``RELOADABLE_FIELDS`` registration real — a flip lands
    on the NEXT dispatch and cannot split an in-flight merge.

    The trust-anchor caveat that goes with ``'prefer_remote'`` is stated once,
    on ``config.py::OrchestratorConfig.verify_host_policy``.  This class sets
    no cadence.

    Unaffected by the policy: the leaseless main-health probe (above),
    quarantine, PARKED, cancel-aware release, and ``free_host_count``.

    Slot states
    -----------
    FREE   : slot is available for acquisition
    BUSY   : slot is held by an in-flight verify
    PARKED : cancel-fail path — held + non-acquirable, pending pgrep probe

    PARKED is distinct from the shared quarantine set.  The inline probe in
    :meth:`cancel_and_release` frees the slot once ``probe_clean()`` reports
    clean; if that probe gives up, the slot stays PARKED until a later clean
    probe frees it (:meth:`reprobe_parked_slots`, :meth:`unpark`,
    :meth:`readmit`) — no restart.  Each PARK is an episode with its own
    :meth:`park_epoch`, so a PARKED→FREE write that crosses an await frees
    only the episode it probed.

    Shared quarantine
    -----------------
    The quarantine set is passed by reference so HostAllocator-driven
    (RunnerUnavailable) and DriftDetector-driven quarantines share one
    source of truth with the lane's quarantine set
    (``merge_lane/host_quarantine.py::HostQuarantine``).
    ``clear_quarantine(name)`` discards from this same set; because it is
    shared by reference the host immediately becomes acquire_remote()-eligible
    again without an orchestrator restart.  This is the re-engagement
    mechanism used by the auto-reprobe path (task 1795).
    """

    def __init__(
        self,
        remote_runners: list,
        *,
        quarantine: set[str] | None = None,
        local_name: str = 'local',
    ) -> None:
        self._local_name = local_name
        # Preserve insertion order: remote runners keyed by name
        self._remote_runners: dict[str, Any] = {r.name: r for r in remote_runners}
        # Slot state per host name (local first, then remotes in declaration order)
        self._slots: dict[str, str] = {local_name: _SLOT_FREE}
        for r in remote_runners:
            self._slots[r.name] = _SLOT_FREE
        # Shared quarantine — by-reference so mutations are visible to the caller
        self._quarantine: set[str] = quarantine if quarantine is not None else set()
        self._park_epoch: dict[str, int] = {}
        self._claimants: collections.deque[_SlotClaim] = collections.deque()
        self._handed_over: dict[str, HostLease] = {}

    @property
    def host_names(self) -> list[str]:
        """All managed host names in declaration order (local first, then remotes)."""
        return list(self._slots.keys())

    def _is_acquirable(self, name: str) -> bool:
        """FREE, and for a remote also not quarantined (local is the trust anchor)."""
        if self._slots[name] != _SLOT_FREE:
            return False
        return name == self._local_name or name not in self._quarantine

    def free_host_count(self) -> int:
        """Number of slots :meth:`acquire` could hand out right now."""
        return sum(1 for name in self._slots if self._is_acquirable(name))

    def is_busy(self, name: str) -> bool:
        """True when the slot for *name* is BUSY or PARKED (not FREE)."""
        return self._slots.get(name, _SLOT_FREE) != _SLOT_FREE

    def acquire_local(self, factory: Any) -> HostLease | None:
        """Try to acquire the local slot.  Returns None if the slot is not FREE."""
        if self._is_acquirable(self._local_name):
            runner = factory()
            self._slots[self._local_name] = _SLOT_BUSY
            return HostLease(name=self._local_name, runner=runner, is_local=True)
        return None

    def acquire_remote(self) -> HostLease | None:
        """Acquire the first FREE, non-quarantined, non-PARKED remote slot."""
        for name, runner in self._remote_runners.items():
            if self._is_acquirable(name):
                self._slots[name] = _SLOT_BUSY
                return HostLease(name=name, runner=runner, is_local=False)
        return None

    async def acquire(
        self, local_factory: Any, *, policy: VerifyHostPolicy,
    ) -> HostLease | None:
        """Acquire a host slot in the order *policy* asks for.

        'prefer_local' takes local when free and overflows to the first
        eligible remote; 'prefer_remote' takes the first eligible remote and
        falls back to local.  Either way, None means nothing was eligible.

        Eligibility is NOT re-checked here: acquire_remote() already demands a
        FREE, non-quarantined, non-PARKED slot, so a busy, quarantined or
        PARKED remote falls through to local on its own.

        The returned lease's ``reason`` records the decision as a
        :class:`~orchestrator.merge_verify_facts.RunnerReason`.
        """
        match policy:
            case 'prefer_local':
                local = self.acquire_local(local_factory)
                if local is not None:
                    return _with_reason(local, RunnerReason.PREFER_LOCAL_FREE)
                return _with_reason(self.acquire_remote(), RunnerReason.LOCAL_BUSY)
            case 'prefer_remote':
                remote = self.acquire_remote()
                if remote is not None:
                    return _with_reason(remote, RunnerReason.PREFER_REMOTE_FREE)
                fallback_reason = self._local_fallback_reason()
                return _with_reason(self.acquire_local(local_factory), fallback_reason)
            case _:
                assert_never(policy)

    async def acquire_local_when_free(self, local_factory: Any) -> HostLease:
        """Acquire the local slot, waiting for it to be released when it is held.

        For a local-only caller, whose work runs on this host whatever slot it
        held: leasing a remote would idle that remote and still run beside the
        local slot's holder.  A released local slot is handed to the
        longest-waiting claimant directly, so it never reads free in between and
        no :meth:`acquire` can take it first.  Cancelling the wait withdraws the
        claim, giving back a slot already handed over.
        """
        lease = _with_reason(self.acquire_local(local_factory), RunnerReason.LOCAL_ONLY_RULE)
        if lease is not None:
            return lease
        claim = _SlotClaim(local_factory, asyncio.get_running_loop().create_future())
        self._claimants.append(claim)
        try:
            return await claim.lease
        except asyncio.CancelledError:
            self._withdraw(claim)
            raise

    def _withdraw(self, claim: _SlotClaim) -> None:
        if claim in self._claimants:
            self._claimants.remove(claim)
        elif claim.lease.done() and not claim.lease.cancelled() and claim.lease.exception() is None:
            lease = claim.lease.result()
            if self._admits(lease):
                self._free(lease.name)

    def _offer(self, name: str) -> None:
        """Hand slot *name*, when it is the free local slot, to the longest-waiting live claimant."""
        while name == self._local_name and self._claimants and self._is_acquirable(name):
            claim = self._claimants.popleft()
            if claim.lease.done():
                continue
            try:
                lease = HostLease(
                    name=name, runner=claim.local_factory(), is_local=True, reason=RunnerReason.LOCAL_ONLY_RULE,
                )
            except Exception as exc:
                claim.lease.set_exception(exc)
                continue
            self._slots[name] = _SLOT_BUSY
            self._handed_over[name] = lease
            claim.lease.set_result(lease)

    def _admits(self, lease: HostLease) -> bool:
        """False for a superseded lease on a slot since handed to a claimant.

        A hand-over follows its release with no await, so a repeated release
        of the previous holder's lease would otherwise free the claimant's
        slot.  The claimant's own lease is admitted, by identity.
        """
        holder = self._handed_over.get(lease.name)
        if holder is None:
            return True
        if holder is lease:
            del self._handed_over[lease.name]
            return True
        logger.warning(
            'HostAllocator: ignoring a superseded lease on host %r, handed to a waiting claimant',
            lease.name,
        )
        return False

    def _free(self, name: str) -> None:
        """Set slot *name* FREE, unless a waiting claimant takes it first."""
        self._slots[name] = _SLOT_FREE
        self._offer(name)

    def _local_fallback_reason(self) -> RunnerReason:
        """Why no remote was taken; read before local is, so slot state is current."""
        if not self._remote_runners:
            return RunnerReason.LOCAL_ONLY_RULE
        if any(self._slots[name] == _SLOT_BUSY for name in self._remote_runners):
            return RunnerReason.REMOTE_BUSY
        return RunnerReason.REMOTE_QUARANTINED

    async def release(self, lease: HostLease) -> None:
        """Release a held slot: to a waiting claimant, else back to FREE.  Idempotent."""
        if not self._admits(lease):
            return
        if self._slots.get(lease.name) == _SLOT_BUSY:
            self._free(lease.name)
        else:
            self._unpark(lease.name, expect_epoch=None, source='release')

    async def quarantine_and_release(self, lease: HostLease) -> None:
        """Add a remote host to the shared quarantine set and free its slot.

        For a local lease only the slot is freed — local is the trust anchor
        and is never added to the shared quarantine set.

        Note: wired into production by task 1762.  Called in
        ``_finalize_inflight()`` on the RUNNER_UNAVAILABLE path — quarantine
        the unhealthy remote host and free its lease before re-merge.  It is
        exercised by :class:`TestHostAllocatorQuarantine` unit tests.
        """
        if not lease.is_local:
            self._quarantine.add(lease.name)
        await self.release(lease)

    def clear_quarantine(self, name: str) -> None:
        """Remove a host from the shared quarantine set (idempotent).

        Mirrors :meth:`VerifyRunnerPool.clear_quarantine`.  Because the
        quarantine set is shared by reference with
        ``merge_lane/host_quarantine.py::HostQuarantine``, discarding *name* here immediately makes the
        host eligible for :meth:`acquire_remote` again — no restart required.

        Clearing a name that is not in the quarantine (including names that
        were never quarantined) is a safe no-op.
        """
        self._quarantine.discard(name)

    def readmit(self, name: str, *, expect_epoch: int | None = None) -> bool:
        """Fully re-engage host *name* in the pool: un-quarantine AND un-PARK.

        This is the auto-reprobe re-engagement primitive (task 1795 recovery,
        task 3043 strand fix).  :meth:`clear_quarantine` alone cannot recover a
        host whose slot the cancel-fail path PARKed, because
        :meth:`acquire_remote` additionally requires ``_SLOT_FREE`` — so a
        recovery that only discards the quarantine can resolve the host's L1 and
        pop its unavailability-tracker entry while leaving it non-acquirable:
        unquarantined, untracked AND unusable, invisible to every recovery
        mechanism until an orchestrator restart.  That is how a host that was
        down at orchestrator start stays out of the pool indefinitely.

        BUSY carve-out: only a PARKED slot is reset.  A BUSY slot is left BUSY,
        so re-admission can never steal a verify that is genuinely in flight
        (cf. the "Known limitation (ABA)" note on :meth:`cancel_and_release`).
        An unknown name never fabricates a slot entry — the lookup uses
        ``.get``, never ``[]``/``setdefault`` — and the local host is unaffected
        because local is never PARKED by the remote cancel-fail path.

        Caller obligation: PARK means "the cancel RPC failed, so a stale verify
        process may still be running on that host".  Callers must therefore have
        probed the host clean first — the reprobe sweep gates re-admission on
        ``health()`` AND ``probe_clean()`` — so that freeing the slot cannot
        double-dispatch onto a host still churning on a previous merge.

        *expect_epoch* is the :meth:`park_epoch` the caller read before its
        probe.  When the slot's park episode has changed since (freed and
        re-PARKed across the probe's await), the probe vouched for an older
        episode: nothing is changed and False is returned, so the host stays
        quarantined and PARKED for the next sweep.

        Idempotent: a repeat call on an already-FREE, unquarantined host is a
        safe no-op.  Returns True when the host was re-admitted.
        """
        if expect_epoch is not None and self.park_epoch(name) != expect_epoch:
            logger.info(
                'HostAllocator: host %r not re-admitted — its park episode changed '
                'since the probe (expected epoch %d, now %s)',
                name, expect_epoch, self.park_epoch(name),
            )
            return False
        self._unpark(name, expect_epoch=expect_epoch, source='readmit')
        self.clear_quarantine(name)
        return True

    def is_quarantined(self, name: str) -> bool:
        """Return True if host *name* is currently quarantined.

        Mirrors :meth:`VerifyRunnerPool.is_quarantined`.  Because the
        quarantine set is shared **by reference** with
        ``merge_lane/host_quarantine.py::HostQuarantine``, this reflects every writer of that set — not
        just :meth:`quarantine_and_release`, but also the DriftDetector-driven
        verdict-divergence quarantines and the land-time per-land cross-check,
        which add names to the worker's set directly without going through the
        allocator.

        A name this allocator does not manage returns its membership in the
        shared set rather than raising — the read is pure set membership, not
        a slot lookup, so it answers for unmanaged names too (False for one
        that was never quarantined).  That is precisely why it exists
        alongside :meth:`host_states`: its production caller is
        ``merge_lane/host_quarantine.py::HostQuarantine.host_states``'s **orphan** arm (task
        3275), which classifies RU-tracked hosts that have no slot in this
        allocator.  :meth:`host_states` structurally cannot answer for those —
        it enumerates ``_slots`` — so the two are complementary, not redundant.
        """
        return name in self._quarantine

    def host_states(self) -> list[dict]:
        """Return per-host slot state + quarantine membership, one dict per host.

        Ordering matches the :attr:`host_names` property: ``_slots`` insertion
        order, i.e. local first, then remotes in declaration order.

        Each dict is ``{'name', 'is_local', 'slot_state', 'quarantined'}`` —
        a uniform schema, every key always present.

        Notes
        -----
        - The returned dicts are **plain data, not live views**: mutating them
          cannot affect allocator state, and they do not update as slots change.
        - ``slot_state`` is the lowercase wire vocabulary (``free`` / ``busy`` /
          ``parked``) from :data:`_SLOT_WIRE`, deliberately distinct from the
          internal ``_SLOT_*`` constants so a consumer can never come to depend
          on the internal spelling.
        - This is the sanctioned read path for
          :meth:`~orchestrator.merge_lane.worker.SpeculativeMergeWorker.snapshot`
          (task 3275), which must NOT reach into ``_slots`` / ``_quarantine``
          directly.  Pure read — no mutation, no I/O, no await — so it is safe
          to call from that synchronous method.
        """
        return [
            {
                'name': name,
                'is_local': name == self._local_name,
                'slot_state': _SLOT_WIRE[state],
                'quarantined': name in self._quarantine,
            }
            for name, state in self._slots.items()
        ]

    @property
    def local_name(self) -> str:
        """Name of the local (trust-anchor) host this allocator was built with.

        The O(1) read for "is this host the local anchor?".  Callers that need
        only the name must use this rather than scanning :meth:`host_states`
        for its ``is_local`` flag, which materialises one dict per host on
        every call (task 3043 amend).  :meth:`host_states` remains the
        sanctioned read when the *full* per-host block is wanted.

        Pure read of the constructor argument — never None, never mutated
        after construction.
        """
        return self._local_name

    def is_parked(self, name: str) -> bool:
        """Return True if host *name*'s slot is PARKED (held + non-acquirable).

        Exists because PARKED is a *strand* state no other accessor can cheaply
        answer for (task 3043).  When :meth:`cancel_and_release` runs against an
        unreachable host the cancel RPC returns rc != 0 and every
        ``probe_clean()`` poll fails, so on exhaustion the slot is deliberately
        left PARKED — the correct fail-closed state, since a stale verify
        process may still be running there.  But that path writes **only**
        ``_slots``: the host is NOT added to ``_quarantine``, so
        :meth:`quarantined_remote_runners` never yields it and the auto-reprobe
        path cannot even consider it.  ``SpeculativeMergeWorker`` uses this
        predicate on its release paths to detect exactly that strand and record
        the host in its unavailability tracker.

        Deliberately consistent with :meth:`host_states`'s
        ``slot_state == 'parked'`` — both read ``_slots``, and ``_SLOT_WIRE`` is
        just the wire spelling of the same state.  This is the cheap per-host
        boolean for the hot path; ``host_states()`` remains the sanctioned
        list-shaped read for snapshot consumers.

        A name this allocator does not manage returns False rather than raising.
        """
        return self._slots.get(name) == _SLOT_PARKED

    def park_epoch(self, name: str) -> int | None:
        """The current park episode of host *name*, or None unless its slot is PARKED."""
        if self._slots.get(name) != _SLOT_PARKED:
            return None
        return self._park_epoch[name]

    def unpark(self, name: str, *, expect_epoch: int | None = None) -> bool:
        """Free host *name*'s PARKED slot without a restart; never touches the quarantine.

        Caller obligation: probe the host clean first, since PARK means a stale
        verify may still be running there.  Pass the :meth:`park_epoch` read
        before that probe as *expect_epoch* so a newer PARK is never freed.

        Returns True only when this call transitioned the slot PARKED→FREE.
        """
        return self._unpark(name, expect_epoch=expect_epoch, source='unpark')

    def _park(self, name: str, cancel_rc: int) -> int:
        """The single PARK writer; returns the slot's park episode.

        A genuine transition opens a new episode and logs the lost capacity.
        Re-parking an already-PARKED slot (a cancel retry) stays in the current
        episode, silently, so the log never over-counts.
        """
        if self._slots.get(name) != _SLOT_PARKED:
            self._park_epoch[name] = self._park_epoch.get(name, 0) + 1
            self._slots[name] = _SLOT_PARKED
            logger.warning(
                'HostAllocator: host %r slot PARKED (cancel rc=%s, park epoch %d) — '
                'verify capacity lost until a probe finds it clean',
                name, cancel_rc, self._park_epoch[name],
            )
        return self._park_epoch[name]

    def _unpark(
        self, name: str, *, expect_epoch: int | None, source: UnparkSource,
    ) -> bool:
        """The single PARKED→FREE writer, refusing when *expect_epoch* is stale."""
        epoch = self.park_epoch(name)
        if epoch is None:
            return False
        if expect_epoch is not None and expect_epoch != epoch:
            logger.info(
                'HostAllocator: host %r stays PARKED — its park episode changed '
                '(expected epoch %d, now %d)',
                name, expect_epoch, epoch,
            )
            return False
        logger.info('HostAllocator: host %r slot un-PARKED (source=%s)', name, source)
        self._free(name)
        return True

    def remote_runner(self, name: str) -> Any | None:
        """Return the runner object declared for remote host *name*, else None.

        Exists because reprobe candidacy is TRACKER-driven (task 3043): the
        sweep iterates the worker's ``_runner_unavailable`` tracker and must
        resolve a runner for hosts that are unavailable but **not** in the
        quarantine set — the escaping-exception and PARKED-strand shapes.
        :meth:`quarantined_remote_runners` structurally cannot supply those; it
        filters on quarantine membership by construction.

        Resolution is independent of slot state and of quarantine membership —
        it is a pure declaration lookup.  Returns None for the local host name
        (``_remote_runners`` holds only remotes; local is the trust anchor and
        is never probed for re-admission) and None for an unknown name.
        """
        return self._remote_runners.get(name)

    def quarantined_remote_runners(self) -> list[tuple[str, Any]]:
        """Return (name, runner) pairs for remote runners currently in quarantine.

        Only remotes present in ``_remote_runners`` are checked — the local
        host is never included.  The result is in the same declaration order
        as the original ``remote_runners`` list.  Returns ``[]`` when nothing
        is quarantined.

        Used by the auto-reprobe path (task 1795) to identify candidates for
        health probing: only RU-quarantined hosts (those also in
        ``merge_lane/host_quarantine.py::HostQuarantine``'s RunnerUnavailable tracker) are ultimately probed and cleared.
        """
        return [
            (name, runner)
            for name, runner in self._remote_runners.items()
            if name in self._quarantine
        ]

    async def cancel_and_release(
        self,
        lease: HostLease | None,
        *,
        sleep: Any | None = None,
        max_attempts: int = CANCEL_PROBE_ATTEMPTS,
    ) -> bool:
        """Cancel an in-flight verify and release the slot.

        Local lease:
            Release the slot immediately and return True.

        Remote lease:
            await lease.runner.cancel_verify()
            rc == 0  → release the slot, return True   (clean cancel)
            rc != 0  → PARK the slot (held + non-acquirable) and poll
                       lease.runner.probe_clean() until clean or max_attempts
                       exhausted.  Un-park + free the slot when probe returns
                       True, unless another writer has meanwhile freed or
                       re-parked it.  Return False on the cancel-fail path
                       regardless of probe outcome.

        Parameters
        ----------
        sleep       : injected async sleep callable (defaults to asyncio.sleep).
                      Tests pass a no-op to drive the probe loop synchronously.
        max_attempts: maximum number of probe polls before giving up (slot stays
                      PARKED on exhaustion).

        Idempotency: a repeat call on a lease whose slot is already FREE
        (i.e. a prior cancel_and_release/release already ran) is a no-op
        that returns True WITHOUT re-issuing the remote cancel RPC. This
        matters because several call sites in SpeculativeMergeWorker can
        invoke cancel_and_release on the same lease (shutdown drain,
        cascade abandon, resolve/release, finalize-inflight); without this
        guard a second call would re-issue cancel_verify() on a host with
        nothing left to cancel, and a non-zero rc from that redundant call
        would PARK an already-healthy, released slot. A PARKED slot is NOT
        short-circuited — re-invoking on a PARKED slot is a legitimate
        recovery retry (re-cancel + re-probe). A ``None`` lease is also a
        no-op returning True (defensive guard for already-cleared callers).

        Known limitation (ABA): every PARKED→FREE write that crosses an await
        is guarded by the park epoch, so the probe loop never frees a slot that
        another writer freed, re-acquired or re-parked while it was probing.
        What remains needs lease identity, which ``HostLease`` does not carry:
        a stale ``cancel_and_release(old_lease)`` or ``release(old_lease)``
        arriving after the slot was freed and re-acquired BUSY by a *different*
        verify sees BUSY and acts on the new occupant.  Callers must never
        present a lease whose slot may already have been released and
        re-acquired elsewhere.

        Note: wired into production by tasks 1757 & 1762.  Called in
        ``stop()`` (shutdown drain of ``_inflight`` in-flight entries), in
        ``_verifier_loop()`` (head-failure cascade / operator-halt REQUEUED
        abandon path), and in ``_finalize_inflight()`` (finalize-head
        ``finally`` cancel-release path).  It is exercised by
        :class:`TestHostAllocatorCancelRelease`,
        :class:`TestHostAllocatorCancelFail`, and
        :class:`TestHostAllocatorCancelReleaseIdempotent` unit tests.
        """
        if lease is None or not self._admits(lease):
            return True

        if sleep is None:
            import asyncio as _asyncio
            sleep = _asyncio.sleep

        if self._slots.get(lease.name) == _SLOT_FREE:
            # Already released — nothing to cancel. Short-circuit before any
            # RPC so a double-release cannot re-issue cancel_verify() and
            # PARK a healthy slot. This keys on slot state, not lease
            # identity — see the docstring's "Known limitation (ABA)" note.
            return True

        if lease.is_local:
            await self.release(lease)
            return True

        rc = await lease.runner.cancel_verify()
        if rc == 0:
            await self.release(lease)
            return True

        # Cancel failed: PARK the slot and poll until the host is clean,
        # for as long as this park episode is still the current one.
        episode = self._park(lease.name, rc)

        async def clean_or_superseded() -> bool:
            return self.park_epoch(lease.name) != episode or await lease.runner.probe_clean()

        if await poll_until_clean(clean_or_superseded, attempts=max_attempts, sleep=sleep):
            self._unpark(lease.name, expect_epoch=episode, source='inline_probe')
        return False

    async def reprobe_parked_slots(
        self, *, exclude: frozenset[str] = frozenset(),
    ) -> list[str]:
        """Free every PARKED remote that now probes clean; return the names freed.

        The recovery for a PARK whose inline probe gave up, whoever parked it.
        *exclude* names hosts the caller recovers itself (the merge worker's
        unavailability tracker), so each host keeps one recovery owner.  The
        park epoch read before each probe guards the await window: an episode
        freed or re-parked meanwhile is left alone.  Never touches the
        quarantine.
        """
        freed: list[str] = []
        for name, runner in list(self._remote_runners.items()):
            epoch = self.park_epoch(name)
            if epoch is None or name in exclude:
                continue
            if await self._reprobe_one_parked(name, runner, epoch):
                freed.append(name)
        return freed

    async def _reprobe_one_parked(self, name: str, runner: Any, epoch: int) -> bool:
        try:
            clean = await runner.probe_clean()
        except Exception:
            logger.warning(
                'HostAllocator: reprobe of PARKED host %r failed; it stays PARKED',
                name, exc_info=True,
            )
            return False
        if not clean:
            logger.debug('HostAllocator: PARKED host %r still not clean', name)
            return False
        return self._unpark(name, expect_epoch=epoch, source='reprobe_sweep')
