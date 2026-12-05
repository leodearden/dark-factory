"""Test/lint/typecheck runner for verification stages."""

import asyncio
import concurrent.futures
import contextlib
import errno
import fnmatch
import gzip
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, is_dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, TypedDict, TypeVar, assert_never

if TYPE_CHECKING:
    from shared.psi import PsiSample

    from orchestrator.event_store import EventStore
    from orchestrator.git_ops import GitOps, WorktreeKind

from shared.asyncio_tasks import gather_unwound
from shared.cgroup_slice import project_slice_name
from shared.defect_plugin_location import DEFECT_PLUGIN_DIR
from shared.proc_group import terminate_process_group
from shared.psi import cpu_some10_or_none, read_psi_sample
from shared.python_env import without_python_env_selection
from shared.secret_env import without_account_pool
from shared.verify_admission import acquire_task_slot, is_gated_role, nice_prefix
from shared.verify_scope_tag import scope_tag_for, verify_scope_unit_name

from orchestrator import (
    narrow_gate_delta,
    narrow_gate_plan,
    remote_gate,
    verify_evidence,
    verify_fallback_floor,
    verify_plan,
)
from orchestrator.cargo_scope import discover_workspace_crates, files_to_crates
from orchestrator.config import ModuleConfig, OrchestratorConfig

# The discriminator's VOCABULARY only (flake-ledger PRD task β). Deliberately
# NOT record_flake_occurrence / open_debt: `confirm_isolated_rerun_verdict` is
# PURE (INV-5), and keeping every side-effecting name out of this import
# surface is what makes that structural rather than a reviewing burden.
# flake_ledger depends only on shared.sqlite_sync_base, so there is no cycle.
from orchestrator.flake_ledger import FlakeCallSite, FlakeSuppression, FlakeVerdict
from orchestrator.leg_timings import JunitReportRef, LegCaseTimings
from orchestrator.main_tip_sweep_cadence import SweepSeedMode
from orchestrator.narrow_gate_class import (
    ChangedPath,
    GateClassification,
    GateMiss,
    MergeGateResolution,
    MissReason,
    classify_docs_change,
)
from orchestrator.narrow_gate_plan import NarrowGateDecision
from orchestrator.pytest_temp_root import private_pytest_temp_root
from orchestrator.pytest_timeout_plugin import pytest_timeout_ruled_out
from orchestrator.relocated_scopes import relocated_scopes
from orchestrator.scope_launch_handshake import ScopeLaunchHandshake
from orchestrator.tree_removal import remove_tree
from orchestrator.uv_run_sync_flags import peel_uv_run_sync_flags
from orchestrator.verify_admission_gate import (
    AdmissionGrant,
    AdmissionPlan,
    AdmissionPolicy,
    AdmissionRequest,
    gate_for,
    report_pick,
)
from orchestrator.verify_admission_record import (
    AdmissionLeg,
    begin_plan,
    emit_admission_plan,
    legs_from_wire,
    plan_request,
)
from orchestrator.verify_cache import per_test
from orchestrator.verify_cache.modes import CacheMode, VerifyRole
from orchestrator.verify_cache.per_test import PerTestDecisions
from orchestrator.verify_cache.policy import LegResult
from orchestrator.verify_cache.recorder import CacheRecord, CacheReport, LegRun, PerTestVerdict
from orchestrator.verify_cache.registry import Candidate, Entry
from orchestrator.verify_cache.replay import CacheAccess, ReplayPlan, plan_replay
from orchestrator.verify_categories import (
    ARCHIVE_DENY_LIST as _ARCHIVE_DENY_LIST,  # noqa: F401 — re-exported for external consumers
)
from orchestrator.verify_categories import (
    CATEGORY_PRIORITY as _CATEGORY_PRIORITY,  # already list[str] — see verify_categories
)
from orchestrator.verify_categories import (
    INFRA_TRANSIENT_CATEGORIES,
    PREEXISTING_BREAK_SKIP_CATEGORIES,  # noqa: F401 — re-exported for external consumers
    FailureCategory,
    _assert_sentinels_disjoint,
    should_archive,
)
from orchestrator.verify_classify import (
    classify_failure,
    is_external_kill_rc,
    is_interpreter_missing_workspace_packages,
    is_partially_provisioned_venv_type_failure,
    is_shell_reported_external_kill,
    output_proves_no_finding,
    unresolved_top_level_modules,
)
from orchestrator.verify_cmd import (
    _XDIST_N_FLAGS as _XDIST_N_FLAGS,  # re-exported for test_verify_load_stamp.py
)
from orchestrator.verify_cmd import (
    ChainSegment,
    ToolKind,
    VerifyCmd,
    _unspliceable_pytest_spans,
    applied_worker_count,
    apply_pytest_numprocesses,
    cargo_scope,
    carries_defect_plugin,
    govern_cpu,
    parse_config_command,
    render,
    reproject,
    serial_confirm_pytest,
    serial_pytest,
    split_and_chain_segments,
    split_chain_tail,
    with_defect_plugin,
    with_junitxml,
    with_pytest_timeout,
)
from orchestrator.verify_command_resources import (
    CommandCapture,
    CommandResources,
    allocate_command_capture,
    watch_relocations,
)
from orchestrator.verify_event_channel import VerifyEventChannel, allocate_verify_event_log

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Suppressed-flake audit registry (run_main_tip_sweep retry-on-flake)
# ---------------------------------------------------------------------------

#: In-process registry of flakes suppressed by run_main_tip_sweep's retry-on-
#: flake mechanism.  Each entry is a dict with keys ``sha`` (full hex),
#: ``first_pass_category``, and ``first_pass_cause_hint``.  Accumulates for
#: the lifetime of the process, making suppressed-but-possibly-real failures
#: observable from tests and from any operator inspecting the live object graph
#: — a durable complement to the WARNING log lines that otherwise live only in
#: the log stream.
_suppressed_flake_records: list[dict] = []

# ---------------------------------------------------------------------------
# Infra-class OSError classification (step-1/step-2)
# ---------------------------------------------------------------------------

#: Errno values that indicate a transient infrastructure failure (disk
#: pressure, quota, read-only fs, I/O error, fd exhaustion).  Mirrors the
#: set used in git_ops.WarmLaneDiskPressure; disk-full detection in tool
#: OUTPUT is verify_classify.py::reports_disk_full.
_INFRA_ERRNOS: frozenset[int] = frozenset({
    errno.ENOSPC,   # No space left on device
    errno.EDQUOT,   # Quota exceeded
    errno.EROFS,    # Read-only file system
    errno.EIO,      # I/O error
    errno.EMFILE,   # Too many open files (process)
    errno.ENFILE,   # File table overflow (system)
})


def _is_infra_oserror(exc: object) -> bool:
    """Return True iff *exc* is an OSError whose errno is in _INFRA_ERRNOS."""
    return isinstance(exc, OSError) and exc.errno in _INFRA_ERRNOS


class VerifyInfraError(Exception):
    """A transient infrastructure failure detected during the verify phase.

    Raised when an infra-class OSError (ENOSPC, EDQUOT, EROFS, EIO, EMFILE,
    ENFILE) is encountered at a well-known verify call site.  Unlike a bare
    OSError, this typed exception:

    * Is NOT an OSError subclass — caught distinctly before the broad
      ``except Exception`` handler in workflow.run().
    * Carries ``phase`` (which verify sub-step failed) and ``errno`` (the
      original errno value) for structured logging and metadata stamping.

    Modelled on WarmLaneDiskPressure (git_ops.py) but intentionally does NOT
    map to WorkflowOutcome.REQUEUED; it routes to the bounded in-process retry
    / infra_hold path instead.
    """

    def __init__(self, phase: str, errno: int | None, message: str = '') -> None:
        self.phase = phase
        self.errno = errno
        msg = message or f'infra OSError during verify phase={phase!r} errno={errno}'
        super().__init__(msg)


def _scope_to_keyword(cmd: str | None, keyword: str, files: list[str]) -> str | None:
    """*cmd* narrowed to *files* and rendered back to a shell string; ``None`` passes through.

    The string form of ``verify_plan.py::scope_prefix_to_keyword``, which owns the scoping
    rule (keyword truncation, chain-tail preservation, bail-outs, and the dropped-clause record).
    """
    return None if cmd is None else render(verify_plan.scope_prefix_to_keyword(cmd, keyword, files))


def _reproject_str(cmd: str | None, project: str) -> str | None:
    """Reproject a bare ``uv run <tool>`` command string into *project*'s uv context.

    Thin string-level wrapper around ``parse_config_command`` ->
    ``reproject`` -> ``render`` (replaces ``_reproject_bare_uv_run``): a
    no-op when *cmd* is ``None`` or does not parse into a structured,
    non-OPAQUE VerifyCmd (covers ``'true'``/``mypy``-based commands, which
    ``reproject`` would never touch anyway).

    A gated trailing ``&&``-chained clause is carried through VERBATIM and is
    NOT itself reprojected — it is a sibling checker, not a uv invocation
    (see ``split_chain_tail``). Without this, a chain reaching here would
    re-parse as OPAQUE and the ``--project`` injection would be SILENTLY
    dropped; per the fallback path's own comment (and task 2036) the depless
    workspace-root project cannot spawn ruff/pyright, so that is an exit-127
    breakage rather than a cosmetic diff.

    The gate is driven with the keyword ``'uv run'`` because that is exactly
    the head phrase ``reproject`` rewrites: "the thing I am about to rewrite
    lives in segment 0, no later segment invokes it, and there is no ``cd``
    sequencing" is precisely the right admission test here too. ``'uv run'``
    is therefore one of the three keywords on the gate's
    ``_TAIL_PRESERVING_KEYWORDS`` allowlist, and it is there because
    preservation here is LOAD-BEARING rather than merely desirable — see the
    exit-127 paragraph above. (``split_chain_tail`` tests index 0 as an
    argv-head position BEFORE peeling any wrapper, which is what keeps this
    two-token keyword matchable at the front of a ``uv run ... ruff check``
    segment 0.)

    This helper is only ever called on a ``lint_command`` /
    ``type_check_command`` (the fallback path's three call sites), never on a
    ``test_command``. That is a convention, though, not something the gate can
    check — and ``'uv run'`` is a WRAPPER phrase, so a caller who did point it
    at ``'uv run pytest tests/ && python3 check.py tests'`` would clear the
    keyword allowlist and hand the pytest slot a preserved tail, resurrecting
    the exact no-op task 3218 closed. The gate therefore does not rely on the
    convention: its condition 0b independently refuses a tail to any first
    clause that INVOKES pytest, whatever keyword it was called with, so this
    entry is closed against that misuse structurally. When the gate
    rejects, ``head is cmd`` and ``tail == ''``, so the body below collapses
    to its pre-gate form byte-for-byte. All three bail-outs return *cmd* —
    the full original, never ``head`` — so a rejected command can never be
    silently truncated.

    A tail is carried ONLY when the parsed head has no ``cwd_rel``, because
    ``render()`` re-emits ``cwd_rel`` as a leading ``cd X &&`` — a cwd shift
    the preserved tail was never written for. ``split_chain_tail``'s
    ``cd``-TOKEN rejection cannot see it: that gate inspects the INPUT
    string, where the shift is still spelled ``--directory X``. All seven
    module ``lint_command``s are exactly that shape, and the introduced
    ``cd fused-memory &&`` would make their tail's
    ``fused-memory/scripts/check_*.py`` resolve as
    ``fused-memory/fused-memory/scripts/...`` (exit 2) — a spurious RED
    verify on a clean tree.

    The bail forfeits nothing: ``reproject`` is a documented no-op when
    ``cwd_rel is not None`` ("an explicit ``--directory`` is already set"),
    so in exactly the bailed case the discarded expression was a pure
    re-render with no ``--project`` injection to lose. Note this asymmetry
    against the scoper (``verify_plan.py::scope_prefix_to_keyword``, and its
    string rendering ``_scope_to_keyword``): it applies ``strip_cwd``, so its
    ``cwd_rel`` is always already ``None`` at render time and it needs no
    such guard. ``strip_cwd`` is deliberately NOT used here — unlike the
    scoper, which re-targets to worktree-root-relative files, this helper
    acts on an unscoped/bail-through command whose ``--directory`` is load-bearing (it
    selects the directory ruff/pyright run in and find their config from).
    Bail, do not rewrite. Guarding on *tail* first keeps the pre-existing
    no-tail ``--directory`` -> ``cd`` renormalisation byte-identical.
    """
    if cmd is None:
        return None
    head, tail = split_chain_tail(cmd, 'uv run')
    parsed = parse_config_command(head)
    if parsed.tool is ToolKind.OPAQUE or parsed.raw is not None:
        return cmd
    if tail and parsed.cwd_rel is not None:
        return cmd
    rendered = render(reproject(parsed, project))
    return f'{rendered} {tail}' if tail else rendered


def _cargo_scope_str(cmd: str | None, crates: list[str]) -> str | None:
    """Rewrite a cargo ``--workspace`` command to per-crate ``-p`` scoping via VerifyCmd.

    Thin string-level wrapper around ``parse_config_command`` ->
    ``cargo_scope`` -> ``render`` (replaces ``_scope_cargo_workspace``).
    Mirrors ``_scope_to_keyword``/``_reproject_str``'s guard style: a cheap
    ``'--workspace'`` substring pre-check (identical to the old helper's)
    skips parsing entirely for a command with plainly nothing for
    ``cargo_scope`` to act on, and an identity check after mutating skips
    rendering when ``cargo_scope`` legitimately no-ops (a non-cargo
    ToolKind, including OPAQUE — P1) — so such commands come back
    byte-identical rather than reformatted (``render``'s canonical
    flags-then-targets ordering is not guaranteed byte-identical to
    arbitrary input token ordering). This is also what keeps an
    unparseable-but-``--workspace``-bearing command from being mangled: it
    parses OPAQUE, ``cargo_scope`` no-ops on it, and the identity check
    short-circuits before ``render`` is ever called.

    Returns *cmd* unchanged when: *cmd* is ``None``; *crates* is empty;
    ``'--workspace'`` is not a substring of *cmd*; or ``cargo_scope``
    no-ops (non-cargo ToolKind/OPAQUE, or a raw-retained chain with no
    ``--workspace`` in it).
    """
    if cmd is None or not crates or '--workspace' not in cmd:
        return cmd
    parsed = parse_config_command(cmd)
    scoped = cargo_scope(parsed, crates)
    if scoped is parsed:
        return cmd
    return render(scoped)


# Task γ (2126): file classification lives in exactly ONE place —
# verify_plan.classify_file's precedence ladder (CONFTEST > COLLECTABLE_TEST
# > TEST_DATA > STRUCTURAL > SOURCE > INERT). This closes the "same
# file-classification bug independently fixed in both scope_module_config AND
# _build_fallback_config" class by construction (task-1077 conftest,
# task-1852 data-module): both functions call these same four names, so a
# fix (or a future D-invariant) here is automatically visible in both.
#
# _is_conftest / _is_collectable_test_file / _is_test_file are direct
# identity re-exports — step-3/4 (TestDerivedPredicates) already proved them
# behaviorally equivalent to the predicates they replace, across a path
# table covering conftest at various depths, test_*/*_test files, data
# modules under tests/, and plain source — all of that table is ``.py``
# paths, which is what every current caller in this module pre-filters to
# before calling any of these three. The equivalence does NOT extend to
# non-``.py`` paths: classify_file maps any non-``.py`` path to INERT
# regardless of directory, so e.g. _is_test_file('tests/fixture.json') is
# False here, whereas a hypothetical bare "is this under tests/" predicate
# would say True. See verify_plan._is_test_file's docstring for the full
# narrowed contract.
_is_conftest = verify_plan._is_conftest
_is_collectable_test_file = verify_plan._is_collectable_test_file
_is_test_file = verify_plan._is_test_file


def _is_structural_python_file(path: str, content: str) -> bool:
    """Return True when *path* defines a Protocol or TypedDict subclass.

    Delegates to :func:`verify_plan.classify_file`'s precedence ladder: a
    CONFTEST / COLLECTABLE_TEST / TEST_DATA file is never STRUCTURAL even
    when its content defines a Protocol/TypedDict — those classifications
    outrank STRUCTURAL (see ``FileKind``'s docstring; TEST_DATA outranking
    STRUCTURAL is what keeps a Protocol-defining data module under ``tests/``
    triggering the full pytest suite rather than merely widening pyright).
    This only differs from the pre-task-γ content-only check for that
    conftest/test-tree edge case — every existing non-test-tree caller
    (``scope_module_config``'s ``has_structural`` loop, and now
    ``_build_fallback_config``'s) sees identical results, including the
    documented ``.pyi``-exclusion and type-argument false-positive behavior
    (``TestIsStructuralPythonFile``).

    Coverage trade-off, signed off (task γ review, robustness finding #1): a
    test-tree file that defines a Protocol/TypedDict implemented by non-test
    source elsewhere no longer widens pyright to a package-wide run on its
    own change — narrower than the pre-task-γ content-only check for that
    case. See :class:`verify_plan.FileKind`'s docstring for the full
    rationale and the pinning test (``TestVerifyPlanClassificationDelegation
    .test_is_structural_python_file_matches_classify_file``).
    """
    return verify_plan.classify_file(path, content) is verify_plan.FileKind.STRUCTURAL


# Workspace member whose venv declares ``ruff`` (shared/pyproject.toml: ``ruff>=0.4``).
# Used by :func:`_reproject_str` to reproject a bare ``uv run <tool>`` fallback
# command into a uv context that can actually spawn the tool.  Mirrors the proven
# ``uv run --project shared pytest tests/scripts/`` pattern in scripts/orchestrator.yaml
# for this exact repo-root directory.
_FALLBACK_UV_PROJECT = 'shared'

# The repo-root-owning test suite: validates repo-root files (workspace
# registration, config, service scripts) that are not owned by any
# subproject.  Mirrors the same ``uv run --project shared pytest
# tests/scripts/`` pattern as _FALLBACK_UV_PROJECT above and config.yaml's
# own tests/scripts fanout segment.  Used by :func:`_build_fallback_config`'s
# mixed root+single-subproject branch to cover the root-owning portion of a
# diff that also touches exactly one real subproject.
_ROOT_OWNING_TEST_COMMAND = 'uv run --project shared pytest tests/scripts/'


# Splits a `&&`-chained command on each `&&` separator while preserving the
# separator (with its surrounding whitespace) verbatim as its own token: the
# capturing group makes `re.split` yield ``[clause, sep, clause, sep, ...,
# clause]``, so untouched clauses/separators round-trip byte-for-byte when
# rejoined via ``''.join`` (task 3022).
_AND_CLAUSE_SPLIT_RE = re.compile(r'(\s*&&\s*)')


def _cd_clause_target(clause: str) -> str | None:
    """Return *clause*'s target directory when it is a bare ``cd <dir>`` clause.

    Used by :func:`_scope_fallback_tool_to_subproject` (task 3022 amendment)
    to track the net effect of the ``cd`` clauses interleaved through a
    chained ``type_check_command`` (e.g. ``cd fused-memory && npx pyright &&
    cd ../orchestrator && npx pyright && ...``), so a uv ``--project``
    inserted into a LATER clause can be computed relative to where the
    chain actually is at that point — uv resolves a relative ``--project``
    against the shell's current directory, not the worktree root, so
    inserting the bare touched-subproject name unconditionally would
    silently resolve inside the wrong fleet member's directory.

    Returns ``None`` (leaving cwd-tracking unchanged) for anything that
    isn't exactly a two-token ``cd <dir>`` — an unparseable clause
    (unbalanced quotes), a no-op ``cd`` with no argument, or a clause that
    contains more than a lone ``cd``. None of these shapes occur in any
    current config; this mirrors the module's pre-existing `&&`-inside-a-
    quoted-argument boundary (not a new gap introduced here).
    """
    try:
        tokens = shlex.split(clause)
    except ValueError:
        return None
    if len(tokens) == 2 and tokens[0] == 'cd':
        return tokens[1]
    return None


def _rescope_clause_to_subproject(clause: str, project: str) -> str:
    """Reproject a single ``&&``-clause into uv context *project*.

    Extracted from :func:`_scope_fallback_tool_to_subproject` (task 3022) so
    the same parse -> reproject -> render pipeline can be applied to every
    keyword-bearing clause of a chained command, not just one. *project* is
    whatever uv ``--project`` value the caller has already computed for
    THIS clause's position in the chain (task 3022 amendment) — the touched
    subproject's bare name, or that name's path relative to any ``cd`` the
    chain has already executed by this clause (see :func:`_cd_clause_target`)
    — not necessarily the bare subproject name itself.

    Returns *clause* verbatim when it does not parse into a single
    structured tool invocation (P1 — an OPAQUE/unparseable clause, or one
    with ``raw`` retained, is left untouched), or when reprojecting it is a
    no-op (it already carries an explicit ``--project``/``--directory`` —
    don't second-guess an already-set uv context). Otherwise returns the
    clause rendered with its uv context set to *project*.
    """
    parsed = parse_config_command(clause)
    if parsed.tool is ToolKind.OPAQUE or parsed.raw is not None:
        return clause
    reprojected = reproject(parsed, project)
    if reprojected == parsed and parsed.uv_project is None:
        # Not uv-wrapped at all — reproject() deliberately no-ops on this
        # (it only reprojects an ALREADY-bare `uv run <tool>`), but this
        # helper's own job additionally covers "no uv context whatsoever"
        # by prepending one, closing the cold-verify dev-dep race described
        # on :func:`_scope_fallback_tool_to_subproject`.
        reprojected = replace(parsed, uv_project=project)
    if reprojected == parsed:
        return clause
    return render(reprojected)


def _scope_fallback_tool_to_subproject(cmd: str | None, tool_keyword: str, sub: str) -> str | None:
    """Rescope a fallback TYPE/LINT command into subpackage *sub*'s own uv context.

    Cold-verify dev-dep race (task 2355): on a cold throwaway merge-verify
    worktree (:func:`create_ephemeral_verify_worktree`) the shared ``.venv``
    starts empty. When a diff lives entirely under a single real subpackage
    (see :func:`_single_subproject_prefix`), the TEST command is already
    scoped to run *inside* that subpackage via ``uv run`` (task 2344), which
    syncs the subpackage's deps — including its dev group (e.g.
    ``hypothesis``) — as a side effect. TYPE and LINT, however, were left
    running in the worktree-root uv context (``_reproject_str``'s hardcoded
    ``_FALLBACK_UV_PROJECT``, or no uv context at all for a non-uv-run
    runner like ``npx pyright``). Because verify runs test/lint/type
    concurrently via one ``asyncio.gather``, TYPE/LINT would race the TEST
    command's sync and could deterministically fail to resolve a dev-only
    import (esc-2293-20). Rescoping TYPE/LINT to ``uv run --project <sub>``
    makes each self-sync *sub*'s deps before the tool runs, closing that race
    regardless of a warm or cold venv.

    *cmd* is expected to already be scoped to the touched files and stripped
    of any leading ``cd`` (i.e. :func:`_scope_to_keyword` has already run) —
    this helper only adds/adjusts the uv context. A multi-subproject
    ``type_check_command`` (``cd X && npx pyright && cd Y && npx pyright &&
    ...``) DOES reach this helper via the has_structural widening path (task
    3022), so EVERY ``&&``-clause carrying *tool_keyword* is rescoped via
    :func:`_rescope_clause_to_subproject` — not just the first — while every
    other clause and ``&&`` separator is left byte-identical.

    uv resolves a relative ``--project`` against the shell's CURRENT
    directory at the point that clause runs, not the worktree root — so for
    a keyword clause that runs after one or more ``cd`` clauses earlier in
    the SAME chain (e.g. the second/third ``npx pyright`` in ``cd
    fused-memory && npx pyright && cd ../orchestrator && npx pyright &&
    ...``), inserting the bare *sub* would resolve inside the wrong fleet
    member's directory instead of *sub* (task 3022 amendment). This helper
    therefore tracks the net effect of every ``cd`` clause seen so far via
    :func:`_cd_clause_target` and passes :func:`_rescope_clause_to_subproject`
    *sub*'s path relative to that tracked position (e.g. ``--project
    ../cockpit`` from inside ``fused-memory``) rather than always the bare
    *sub* — a no-op when no ``cd`` clause precedes the keyword clause (the
    tracked position is still the worktree root, so *sub* relative to it is
    *sub* itself).

    Returns:
        ``None`` when *cmd* is ``None``.
        *cmd* unchanged when *tool_keyword* is not present anywhere (no-op
        ``true``, an unrelated tool like ``mypy``), or when rescoping every
        keyword-bearing clause was a no-op for each of them (each such
        clause is OPAQUE/unparseable, or already carries an explicit
        ``--project``/``--directory`` — don't second-guess it; this
        deliberately also covers a clause explicitly pre-scoped to a
        *different* member than *sub*, which is left alone rather than
        re-targeted).
        *cmd* with every keyword-bearing clause reprojected (bare ``uv run
        <tool_keyword>`` gains ``--project <sub>`` — or *sub*'s path
        relative to any preceding ``cd`` clause in the same chain — or, when
        a clause carries no ``uv run`` wrapper at all, e.g. a bare ``npx
        pyright`` or bare ``pyright`` invocation — with that same ``uv run
        --project <...>`` prepended to it) otherwise.
    """
    if cmd is None:
        return None
    if tool_keyword not in cmd:
        return cmd
    parts = _AND_CLAUSE_SPLIT_RE.split(cmd)
    changed = False
    # Tracks, as a path relative to the worktree root, the net effect of
    # every `cd` clause encountered so far — '.' (the root itself) until the
    # first one. See the uv-resolves-against-cwd paragraph above.
    cwd = '.'
    for i in range(0, len(parts), 2):
        clause = parts[i]
        cd_target = _cd_clause_target(clause)
        if cd_target is not None:
            cwd = os.path.normpath(os.path.join(cwd, cd_target))
            continue
        if tool_keyword not in clause:
            continue
        project = os.path.relpath(sub, cwd)
        rescoped = _rescope_clause_to_subproject(clause, project)
        if rescoped != clause:
            parts[i] = rescoped
            changed = True
    return ''.join(parts) if changed else cmd


# Non-.rs file extensions that are safe to ignore when deciding whether to scope
# cargo commands to individual crates.  These are pure config/data files that
# do not contain executable source code and therefore don't require running a
# non-Rust toolchain alongside cargo.  Any extension NOT in this set (including
# the empty string for files like Dockerfile or LICENSE) triggers a fallthrough
# to ``--workspace`` — the conservative default protects chained commands such
# as ``cargo test --workspace && uv run pytest``.
_CARGO_SCOPE_SAFE_NON_RS_EXTS = frozenset({'.toml', '.yaml', '.yml', '.json', '.md'})

# Rust-specific filenames whose extensions can't be globally whitelisted.
# ``Cargo.lock`` has the ``.lock`` extension, which is also used by non-Rust
# ecosystem lockfiles (``yarn.lock``, ``poetry.lock``, ``uv.lock``), so adding
# ``.lock`` to ``_CARGO_SCOPE_SAFE_NON_RS_EXTS`` would silently admit those
# files and break the polyglot guard for mixed-ecosystem diffs.
# ``rust-toolchain`` is a rustup toolchain pin file with no extension (unlike
# ``rust-toolchain.toml``, which is already handled by the ``.toml`` whitelist).
_CARGO_SCOPE_SAFE_NON_RS_NAMES = frozenset({'Cargo.lock', 'rust-toolchain'})


# Pytest-aware cause-hint patterns. Anchored to whole lines so they don't
# false-match prose. ``_PYTEST_PROGRESS_BARE_RE``/``_FILE_RE`` filter the
# fallback (last-non-blank-line) path so a pytest run killed mid-progress
# doesn't surface "...." dots as the cause hint.
_PYTEST_FAILED_LINE_RE = re.compile(r'^FAILED .+$', re.MULTILINE)
_PYTEST_INTERNALERROR_RE = re.compile(r'^INTERNALERROR>.+$', re.MULTILINE)
# The ``=+`` decoration is OPTIONAL (task 4066): pytest prints the tally line
# with no ``=`` bars in two real, observed situations — (1) when an
# ``INTERNALERROR`` aborts the session before the terminal reporter can write
# its decorated stats line, which is exactly what verify-log 2829 captured
# (``8 failed, 6971 passed, 216 warnings in 131.42s (0:02:11)``), and (2)
# under ``-q`` (verbosity < 0), where the reporter writes the stats line
# without a separator (``1 failed, 1 passed in 0.02s``). Requiring the bars is
# what made this pattern decoration-dependent, so the trailing ``=+$`` is
# dropped too: a line opening ``=== N failed`` is a failure summary whether or
# not its bars are balanced.
#
# What replaces ``=+$`` as the discriminator is pytest's OWN tally SHAPE, not
# ``.*$``: comma-joined ``<N> <word>`` parts (terminal.py's
# build_summary_stats_line) followed by a ``in <N>s`` duration. Dropping the
# bars WITHOUT keeping that shape would make rung 3 of _extract_cause_hint
# match any line opening ``<digits> failed`` — e.g. a chained
# ``cargo … && uv run pytest`` command's retry chatter
# (``2 failed to fetch dependencies; retrying in 30s``) — which would pre-empt
# the more informative rungs 4-8 below it. Two further deliberate details:
# ``\b`` after ``failed`` rejects ``0 failedcases``, and the optional
# decoration group uses ``[ \t]`` rather than ``\s`` because ``\s`` matches a
# NEWLINE — under re.MULTILINE that let the group span a bar-only separator
# line into the tally below it, and _extract_cause_hint returns group(0), so a
# hint it documents as single-line would have arrived with a line break in it.
#
# Two consumers, both of which benefit — kept as ONE constant deliberately, a
# parallel undecorated-only pattern would recreate the very
# two-places-that-must-stay-in-sync drift task 4066 exists to fix:
#   * _carries_pytest_failure_verdict's veto set, where a wider match strictly
#     INCREASES strictness (it can only flip True -> False, never mask more).
#   * _extract_cause_hint's ladder rung 3, where it upgrades an undecorated
#     tally from the generic last-non-blank-line fallback to a real rung-3
#     match.
_PYTEST_TALLY_DECORATION = r'^(?:=+[ \t]+)?'
_PYTEST_TALLY_TAIL = r'(?:, \d+ \w+)* in \d+(?:\.\d+)?s\b.*$'
_PYTEST_FAILURE_SUMMARY_RE = re.compile(
    rf'{_PYTEST_TALLY_DECORATION}\d+ failed\b{_PYTEST_TALLY_TAIL}',
    re.MULTILINE,
)
# The outcome word that leads a stats line: `_pytest/terminal.py::KNOWN_TYPES`
# in pytest's own order and plural forms, plus pytest-rerunfailures' `rerun`.
_PYTEST_OUTCOME_WORD = (
    r'(?:failed|passed|skipped|deselected|xfailed|xpassed|warnings?|errors?|rerun)'
)
# Any outcome's stats line, the line that ends a pytest session's report.
_PYTEST_STATS_LINE_RE = re.compile(
    rf'{_PYTEST_TALLY_DECORATION}(?:\d+ {_PYTEST_OUTCOME_WORD}|no tests ran){_PYTEST_TALLY_TAIL}',
)
_PYTEST_SESSION_START_RE = re.compile(r'^=+ test session starts =+$')
# `_pytest/terminal.py::TerminalReporter._report_keyboardinterrupt`'s banner, written
# only when the run loop ended by an exception: xdist.dsession.Interrupted (-x or
# --maxfail under xdist) or KeyboardInterrupt. Not `stopping after N failures`:
# a genuine xdist bailout under -x prints that one too.
_PYTEST_INTERRUPTED_BANNER_RE = re.compile(
    r'^!+ (?:[\w.]+\.)?(?:KeyboardInterrupt|Interrupted)(?:: .+)? !+$',
    re.MULTILINE,
)
_SEGMENT_BLOCK_HEADER_LEAD = '===== segment '
_SEGMENT_BLOCK_HEADER_RE = re.compile(rf'^{re.escape(_SEGMENT_BLOCK_HEADER_LEAD)}\d+/\d+ ')
_PYTEST_BARRED_HEADER = r'=+ .+ =+'
_PYTEST_SECTION_HEADER_RE = re.compile(rf'^{_PYTEST_BARRED_HEADER}$')
_PYTEST_TRACEBACK_E_RE = re.compile(r'^E   .+$', re.MULTILINE)
_PYTEST_STATUS_CHAR_CLASS = r'[.FsxXEPp]'
_PYTEST_PERCENT_FIELD = r'\[ *(\d+)%\]'
_PYTEST_PROGRESS_BARE_RE = re.compile(
    rf'^{_PYTEST_STATUS_CHAR_CLASS}+(?:\s+{_PYTEST_PERCENT_FIELD})?$',
)
_PYTEST_PROGRESS_FILE_RE = re.compile(
    rf'^\S+\.py {_PYTEST_STATUS_CHAR_CLASS}+(?:\s+{_PYTEST_PERCENT_FIELD})?$',
)
# Captures a progress line's percentage for _crashed_session_stop_percent and
# _reported_every_collected_test.
_PYTEST_PROGRESS_PERCENT_RE = re.compile(
    rf'^(?:\S+\.py )?{_PYTEST_STATUS_CHAR_CLASS}*[ \t]*{_PYTEST_PERCENT_FIELD}$',
    re.MULTILINE,
)
# A killed session's final progress line is unterminated, so the next writer's
# text is glued on (bash's `Terminated` or job report, a worker's warning path,
# `Traceback`): all start uppercase or '/'; F/E-led prose continues lowercase.
_PYTEST_PROGRESS_FAILURE_RE = re.compile(
    rf'^(?:\S+\.py )?{_PYTEST_STATUS_CHAR_CLASS}*[FE]{_PYTEST_STATUS_CHAR_CLASS}*'
    rf'(?:[ \t]+{_PYTEST_PERCENT_FIELD}|[A-Z/].*)?$',
    re.MULTILINE,
)
# pytest -v prints each finished test's outcome on its own line: serially
# `<nodeid> FAILED  [ 40%]`, under xdist `[gw0] [ 40%] FAILED <nodeid>`.
_PYTEST_VERBOSE_FAILURE_RE = re.compile(
    rf'^(?:\[gw\d+\] (?:{_PYTEST_PERCENT_FIELD} )?(?:FAILED|ERROR) '
    r'|\S+::.*? (?:FAILED|ERROR)\b)',
    re.MULTILINE,
)
# Captures any -v xdist outcome line's percentage, the same floored progress
# field a progress line ends with.
_XDIST_VERBOSE_OUTCOME_PERCENT_RE = re.compile(
    rf'^\[gw\d+\] {_PYTEST_PERCENT_FIELD} [A-Z]+ ',
    re.MULTILINE,
)


# Bare pytest-xdist worker-crash signature (task 2365). Grounded in
# config.yaml's task-2361 comment: under host CPU oversubscription a starved
# xdist worker crosses the per-test wall-clock ceiling, gets os._exit()'d by
# pytest-timeout's thread method, and --max-worker-restart=0 (kept
# intentionally at 0 — task 1907) turns that into a false-failing per-test
# "node down" attributed to whatever test happens to be running, not a real
# per-test defect. Not anchored to line-start/end (unlike the _PYTEST_* line
# patterns above) since xdist's crash notices can be prefixed by pytest's own
# progress/worker-id decoration.
_XDIST_WORKER_CRASH_RE = re.compile(
    r"node down: Not properly terminated|worker '?gw\d+'? crashed|\[gw\d+\] node down",
    re.MULTILINE,
)


# pytest-xdist's BAILOUT marker (task 5082). Deliberately DISTINCT FROM
# _XDIST_WORKER_CRASH_RE above: that says "a worker died", this says "and xdist
# therefore gave up". `xdist/dsession.py::DSession.worker_errordown` prints one
# of these literals only once the `--max-worker-restart` cap is exceeded, then
# calls `triggershutdown()` and abandons every queued test — so the tally
# printed afterwards is PARTIAL. Below the cap it prints ``replacing crashed
# worker gwN`` instead and the run COMPLETES, so a crash signature alone must
# never label a session aborted (verify.py serves projects whose cap may be
# non-zero).
#
# xdist prints the message bare on its own line through `report_line`, and
# again as ``=== xdist: <msg> ===`` in its terminal summary:
# _XDIST_BAILOUT_LINE_RE matches exactly those two whole lines, and truncation
# evidence searches it over each session's own stream only, because
# assertion text, captured output and INTERNALERROR lines can quote the
# literal (task 5891). The bare line is the witness in practice: pytest runs
# plugin terminal summaries after its FAILURES section, whose body the own
# stream drops, so the barred form counts only when no report section
# precedes it. The unanchored _XDIST_SESSION_ABORTED_RE serves only
# _shows_xdist_worker_death, which is deliberately wider.
#
# Both emissions are gated on ``verbose >= 0``, so under ``-q`` (every
# module-scoped leg in dark-factory-orchestrator.yaml) the literal is absent;
# _crashed_session_stop_percent below is the ``-q``-robust second witness. The
# absence of ``replacing crashed worker`` is no substitute (``-q`` suppresses it
# too), and the crash signature alone never labels a session aborted.
_XDIST_BAILOUT_MESSAGE = (
    r"worker gw\d+ crashed and worker restarting disabled"
    r"|maximum crashed workers reached: \d+"
)
_XDIST_SESSION_ABORTED_RE = re.compile(_XDIST_BAILOUT_MESSAGE)
_XDIST_BAILOUT_LINE_RE = re.compile(
    rf'^(?:=+ xdist: )?(?P<message>{_XDIST_BAILOUT_MESSAGE})(?: =+)?$',
    re.MULTILINE,
)


# xdist workers outliving a signalled controller each fail to send at
# pytest_sessionfinish (esc-4071-1, esc-4808-1). Requiring the two lines to be
# adjacent keeps prose that merely quotes either one out.
_XDIST_CHANNEL_COLLAPSE_RE = re.compile(
    r'^Plugin: \S+, Hook: pytest_sessionfinish\nOSError: cannot send \(already closed\?\)$',
    re.MULTILINE,
)


def _pytest_session_own_streams(output: str) -> list[str]:
    """Return one own stream per pytest session in *output*, minus report sections.

    Report-section bodies (FAILURES, ERRORS, captured output, warnings) carry
    test-controlled text: a nested run's progress, a quoted crash notice. A
    body opens at a ``=``-barred header and closes at the session's stats
    line or at pytest's interrupted-run banner, both written by pytest's
    terminal reporter after its report sections. A session starts at pytest's
    ``test session starts`` header or at a ``_run_segmented`` block header,
    because each segment is its own pytest process. Header-less text, such as
    the ``-q`` per-module join in ``_aggregate_results``, stays ONE stream,
    where a stats line closing a body keeps last-module semantics.

    Known limitations: a nested run's own stats line or interrupted-run banner
    inside a body closes it early, and a nested default-verbosity session
    header starts a new session.
    In a header-less join, a body that never reaches a stats line (a module
    killed mid-summary, or a non-pytest ``=``-barred banner) hides the run
    stream of every chunk after it, so a truncated module there goes
    unlabelled.
    """
    streams: list[list[str]] = [[]]
    in_body = False
    for line in output.splitlines():
        if _PYTEST_SESSION_START_RE.match(line) or _SEGMENT_BLOCK_HEADER_RE.match(line):
            streams.append([])
            in_body = False
        elif _PYTEST_STATS_LINE_RE.match(line) or _PYTEST_INTERRUPTED_BANNER_RE.match(line):
            in_body = False
        elif in_body:
            continue
        elif _PYTEST_SECTION_HEADER_RE.match(line):
            in_body = True
        streams[-1].append(line)
    return ['\n'.join(stream) for stream in streams]


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    """Return *pattern*'s last match in *text*, or ``None``."""
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def _reported_every_collected_test(stream: str) -> bool:
    """Whether *stream*'s final progress percentage reads 100.

    A progress line and a ``-v`` xdist outcome line carry the same floored
    percentage, which reads 100 exactly when every collected test reported
    (see ``_crashed_session_stop_percent`` for why).
    """
    final_lines = [
        line
        for line in (
            _last_match(_PYTEST_PROGRESS_PERCENT_RE, stream),
            _last_match(_XDIST_VERBOSE_OUTCOME_PERCENT_RE, stream),
        )
        if line is not None
    ]
    if not final_lines:
        return False
    final_line = max(final_lines, key=lambda line: line.start())
    return int(final_line.group(1)) == 100


# One outcome count of a stats line that names a collected test's outcome:
# not `deselected`, `warnings` or `rerun`.
_PYTEST_COLLECTED_OUTCOME_RE = re.compile(r'(\d+) (?:passed|failed|errors?|skipped|xfailed|xpassed)\b')


def pytest_reported_when_complete(output: str) -> int | None:
    """The tests *output*'s pytest sessions reported, when every session reported all it collected.

    Under ``-q`` pytest prints no ``collected N`` line. A final ``[100%]``
    progress line above a session's tally is pytest's own attestation that the
    tally counts every collected test. None when any session lacks one, when a
    session never printed its tally, or when there is no session at all.
    """
    total = 0
    tallies = 0
    final_percent: int | None = None
    for line in '\n'.join(_pytest_session_own_streams(output)).splitlines():
        progress = _PYTEST_PROGRESS_PERCENT_RE.match(line)
        if progress is not None:
            final_percent = int(progress.group(1))
        elif _PYTEST_STATS_LINE_RE.match(line):
            if final_percent != 100:
                return None
            total += sum(int(count) for count in _PYTEST_COLLECTED_OUTCOME_RE.findall(line))
            tallies += 1
            final_percent = None
    return total if tallies and final_percent is None else None


def _crashed_session_stop_percent(stream: str) -> int | None:
    """Return the percentage of collected tests a crashed session stopped at.

    The ``-q``-robust truncation witness. All four facts must hold, each
    read from *stream*, one session's own stream
    (``_pytest_session_own_streams``):

    * An xdist crash signature (``_XDIST_WORKER_CRASH_RE``): progress below
      100% alone also describes ``-x``/``--maxfail`` stops and killed runs.
    * The FINAL progress line reads below ``[100%]``: pytest counts the report
      ``xdist/dsession.py::DSession.handle_crashitem`` synthesizes for the
      crashed test, and
      ``_pytest/terminal.py::TerminalReporter._get_progress_information_message``
      floors ``reported*100//collected``, so only an abandoned queue stays
      short; a recovering run reaches ``[100%]``.
    * A pytest failure tally AFTER that line: pytest printed its summary,
      rather than being killed mid-run.
    * No interrupted-run banner (``_PYTEST_INTERRUPTED_BANNER_RE``) after that
      line. An ``-x``/``--maxfail`` stop or a KeyboardInterrupt after xdist
      replaced a crashed worker prints one, while xdist's
      ``triggershutdown()`` bailout ends the loop without one, unless an
      ``-x``/``--maxfail`` stop also fires while the surviving workers drain
      (then the label is missed, never invented).

    Returns ``None`` when any fact is missing, including when *stream* has no
    percentage progress line at all (``-v``, or the ``count``/``times``
    console styles): the bailout literal is then the only witness.
    """
    if not _XDIST_WORKER_CRASH_RE.search(stream):
        return None
    final_line = _last_match(_PYTEST_PROGRESS_PERCENT_RE, stream)
    if final_line is None:
        return None
    stop_percent = int(final_line.group(1))
    after_final_line = final_line.end()
    pytest_printed_its_tally = (
        _PYTEST_FAILURE_SUMMARY_RE.search(stream, after_final_line) is not None
    )
    pytest_interrupted_its_loop = (
        _PYTEST_INTERRUPTED_BANNER_RE.search(stream, after_final_line) is not None
    )
    if stop_percent < 100 and pytest_printed_its_tally and not pytest_interrupted_its_loop:
        return stop_percent
    return None


def _worker_death_truncation_evidence(output: str) -> str | None:
    """Return the quotable fact proving xdist abandoned the rest of the suite.

    That is the bailout literal when xdist printed it, else where the run
    stopped (``_crashed_session_stop_percent``, the ``-q``-robust witness).
    Returns ``None`` when truncation is unproven. The literal is checked
    first, so every output it fires on keeps its evidence byte-for-byte.

    Each pytest session is judged alone, and the first one with evidence
    wins: the segmented fallback (``_run_segmented``) runs every segment, so
    a truncated session need not be the last.

    A final progress percentage reading 100 in that session's own stream
    (``_reported_every_collected_test``) disproves truncation for both
    witnesses, even when the literal printed.
    """
    if not output:
        return None
    for stream in _pytest_session_own_streams(output):
        evidence = _session_truncation_evidence(stream)
        if evidence is not None:
            return evidence
    return None


def _session_truncation_evidence(stream: str) -> str | None:
    """Return one session's truncation evidence, read from its own *stream*."""
    if _reported_every_collected_test(stream):
        return None
    bailout = _XDIST_BAILOUT_LINE_RE.search(stream)
    if bailout is not None:
        return bailout.group('message')
    stop_percent = _crashed_session_stop_percent(stream)
    if stop_percent is None:
        return None
    return f'run stopped at {stop_percent}% of collected tests'


def _is_worker_death_truncated_session(output: str) -> bool:
    """Return True when *output* shows xdist ABANDONING the rest of the suite.

    True means: a worker died, the `--max-worker-restart` cap was exceeded,
    and `xdist/dsession.py` called `triggershutdown()` — so every test still
    queued never ran and any pass/fail/skip tally in *output* is PARTIAL.

    This is NOT the same question as "did a worker crash"
    (``_XDIST_WORKER_CRASH_RE``): a target configured with
    ``--max-worker-restart > 0`` takes xdist's sibling branch, replaces the
    worker, and completes normally.

    See ``_worker_death_truncation_evidence`` for the two witnesses: the
    bailout literal, and a progress-line witness that also holds under ``-q``.

    Returns ``False`` for falsy *output*.
    """
    return _worker_death_truncation_evidence(output) is not None


def _shows_xdist_worker_death(output: str) -> bool:
    """Return True when *output* carries ANY xdist worker-death marker.

    Deliberately WIDER than ``_is_worker_death_truncated_session``: under
    ``--max-worker-restart=0`` every worker death aborts the session, and the
    ``-q`` witness reads only the FINAL progress line, which
    ``_aggregate_results``'s per-module join can hand to a later, completed
    module. The accepted costs, both keeping the merge red (the safe
    direction): a crash xdist recovered from (cap > 0) is refused, and so is
    a session whose assertion diff or captured output merely quotes a marker,
    since the search spans all of *output*. The first is pinned in
    test_flake_discriminator.py::TestTruncatedSessionIsUnconfirmable.
    """
    if not output:
        return False
    return bool(_XDIST_WORKER_CRASH_RE.search(output) or _XDIST_SESSION_ABORTED_RE.search(output))


def _crash_attributed_nodeids(output: str) -> set[str]:
    """Return the node-ids *output* attributes to a dead worker, not to a verdict.

    When a worker dies, `xdist/dsession.py::handle_crashitem` FABRICATES a
    report for whatever test that worker had in flight::

        rep = pytest.TestReport(nodeid=..., outcome="failed",
                                longrepr=f"worker {gw!r} crashed while "
                                         f"running {nodeid!r}",
                                when="???")

    pytest's terminal reporter then prints an ordinary-looking ``FAILED
    <nodeid>`` short-summary line for it and counts it in the tally — but that
    report is not the test's own verdict. The worker died before producing
    one; ``when="???"`` is xdist's own admission of exactly that, and the
    longrepr is the crash message rather than a traceback. A node-id in this
    set is therefore POSITIVE EVIDENCE that no verdict was reached for it.

    The union of the two extractors already used by
    ``_extract_failing_test_ids`` — ``_XDIST_CRASH_NODEID_RE`` (the explicit
    ``crashed while running '<nodeid>'`` notice) and
    ``_XDIST_NODE_DOWN_PRECEDING_NODEID_RE`` (the in-progress node-id line
    immediately preceding ``node down: Not properly terminated``, for the runs
    where the explicit phrasing is absent). No new regex: both already cover
    the shapes xdist emits and both are already quote-tolerant (esc-2971-13).

    Correlation against those UNTRIMMED notices in the FAILURES-section body
    is deliberate, and the reason this helper exists at all rather than the
    caller simply parsing the FAILED line's own `` - worker 'gwN' crashed
    while running ...`` suffix. pytest renders that suffix through
    ``_pytest/terminal.py::_format_trimmed``, which ellipsizes it to the
    remaining terminal width and, per its own docstring, "Returns None if even
    the ellipsis can't fit". It survives intact only under ``running_on_ci()``
    or ``-vv``; at a default 80-column non-tty width a realistic ``FAILED
    orchestrator/tests/test_x.py::test_y`` line leaves far too few columns for
    the ~85-character message. A parser keyed on it would work in CI and
    silently fail locally.

    Returns an empty set for falsy *output* or output carrying no crash notice
    — never guess.
    """
    if not output:
        return set()
    return {
        m.group(1)
        for pattern in (_XDIST_CRASH_NODEID_RE, _XDIST_NODE_DOWN_PRECEDING_NODEID_RE)
        for m in pattern.finditer(output)
    }


def _failed_lines_not_crash_attributed(output: str) -> list[str]:
    """Return *output*'s ``FAILED`` lines, minus the dead worker's artefacts.

    A line is dropped only when its node-id is crash-attributed AND no other
    ``FAILED`` line names that node-id. `handle_crashitem` synthesizes at most
    one report per crashed node-id, so a second line for the same node-id is
    a genuine verdict — the test failed, and THEN its worker died in teardown
    — and both lines are kept. A line with no extractable node-id is kept
    too: never guess.

    Membership is EXACT, never prefix- or suffix-tolerant.
    The FAILED line's node-id can differ from the crash notice's by an
    invocation-dir prefix, but module-relative node-ids collide across this
    repo's suites, so suffix matching could bind a crash to another test's
    real failure (esc-5082-3). A miss only restores pre-task routing.
    """
    failed_lines = _PYTEST_FAILED_LINE_RE.findall(output)
    matches = [_FAILED_LINE_NODEID_RE.match(line) for line in failed_lines]
    nodeids = [m.group(1) if m else None for m in matches]
    lines_per_nodeid = Counter(nodeids)
    crash_attributed = _crash_attributed_nodeids(output)
    return [
        line
        for line, nodeid in zip(failed_lines, nodeids, strict=True)
        if nodeid not in crash_attributed or lines_per_nodeid[nodeid] > 1
    ]


def _first_surviving_failure_line(output: str) -> str | None:
    """Return the first failure line in *output* that a dead worker did not fake.

    Checks a ``FAILED`` line from ``_failed_lines_not_crash_attributed``
    first, then the first ``INTERNALERROR>`` or ``ERROR`` short-summary line
    (a fixture/setup error or a module that failed to collect) — xdist never
    synthesizes either of those for a crash item. Returns ``None`` when no
    failure line survives: there is none, or each is the crash's own artefact.
    """
    survivors = _failed_lines_not_crash_attributed(output)
    if survivors:
        return survivors[0].strip()
    for line in output.splitlines():
        if (
            _PYTEST_INTERNALERROR_RE.match(line)
            or _ERROR_LINE_NODEID_RE.match(line)
            or _ERROR_LINE_FILE_RE.match(line)
        ):
            return line.strip()
    return None


def _carries_pytest_failure_verdict(output: str) -> bool:
    """Return True when *output* shows pytest reached a failure verdict.

    The surfaces are one flat veto set: a ``^FAILED `` line, an ``^E   ``
    traceback line, a failure summary, an ``INTERNALERROR>`` line, or either
    ``ERROR`` short-summary form (node-id or bare-file). It is the single
    veto set of every pytest verdictless-exit recogniser
    (``_is_bare_xdist_worker_crash``, ``_pytest_session_aborted_without_verdict``).

    The set is flat on purpose. It used to be two branches keyed on whether
    a ``FAILED`` line was present, and they drifted (task 4066): verify-log
    2829 — 8 genuine failures, 47 ``^INTERNALERROR>`` lines, and zero
    ``^FAILED ``/``^E   `` lines because the INTERNALERROR aborted the
    session before pytest printed its short summary — was reclassified as
    transient infra by the branch that lacked the INTERNALERROR veto.

    ONE EXEMPTION (task 5082, esc-4292-3): a ``FAILED`` line that
    ``_failed_lines_not_crash_attributed`` drops — the one
    ``xdist/dsession.py::handle_crashitem`` SYNTHESIZED for the test the dead
    worker had in flight — is not a verdict (``when="???"`` is xdist's own
    admission that none was reached), so it does not veto, and neither does
    the ``N failed`` tally when every ``FAILED`` line is such an artefact.
    This is STRUCTURAL attribution, not a judgement about which tests are
    flaky. It stays strict: a second ``FAILED`` line for the same node-id,
    a ``FAILED`` line for any other test, an ``^E   `` traceback line, and
    every INTERNALERROR / ERROR surface still veto.
    """
    surviving_failed_lines = _failed_lines_not_crash_attributed(output)
    only_crash_artefacts_failed = (
        not surviving_failed_lines and _PYTEST_FAILED_LINE_RE.search(output) is not None
    )
    return bool(
        surviving_failed_lines
        or _PYTEST_TRACEBACK_E_RE.search(output)
        or (
            _PYTEST_FAILURE_SUMMARY_RE.search(output)
            and not only_crash_artefacts_failed
        )
        or _PYTEST_INTERNALERROR_RE.search(output)
        or _ERROR_LINE_NODEID_RE.search(output)
        or _ERROR_LINE_FILE_RE.search(output)
    )


def _is_bare_xdist_worker_crash(output: str) -> bool:
    """Return True when *output* is a bare xdist worker crash with no real failure.

    A hard ``os._exit()`` worker kill (task 2361) produces no assertion
    traceback, so ANY genuine pytest failure surface alongside the crash
    signature (``_carries_pytest_failure_verdict``) means a real failure
    occurred and this returns ``False`` — never mask a real failure.

    Accepted tradeoff, deliberately taken by task 4066: the
    ``INTERNALERROR>`` veto keys on a surface the worker crash can itself
    PRODUCE. Under ``--max-worker-restart=0`` a
    node-down can trip xdist's own scheduler — verify-log 2829's is
    ``xdist/scheduler/loadscope.py … KeyError: <WorkerController gwNN>``,
    an artefact of the node-down handling, not of any test. So a truly
    bare crash carrying zero real failures, which happens to trip that
    same loadscope KeyError, now returns ``False`` and routes to the
    debugger rather than to the bounded infra-retry — i.e. the very case
    this helper exists to recognize. That cost is accepted, not
    overlooked. The veto is deliberately NOT narrowed to exclude
    xdist-scheduler-origin frames, because 2829's INTERNALERROR *is*
    scheduler-origin: narrowing would leave the motivating case resting
    on the failure-summary marker alone, which is exactly the
    single-point-of-failure that billed for this bug. The failure
    direction is also the safe one — an infra crash sent to the debugger
    is loud and self-correcting (the debugger re-runs and finds nothing),
    whereas the bug being fixed sent 8 real failures to a silent retry.
    ``test_crash_induced_loadscope_internalerror_is_false_by_design``
    pins this verdict so a future reader knows it is a decision.

    The opposite-direction case — a load flake co-occurring with the crash,
    whose ``FAILED`` line defeats this veto (esc-2496-3, esc-3514-2) — is
    deliberately NOT fixed by exempting named tests here: no test is exempt.
    See ``_main_probe_failure_is_isolated_flake`` (task 3597) for the
    downstream confirm gate that catches it instead.

    Returns ``False`` for falsy *output* or when the crash signature itself
    is absent.
    """
    if not output:
        return False
    if not _XDIST_WORKER_CRASH_RE.search(output):
        return False
    return not _carries_pytest_failure_verdict(output)


def _pytest_session_aborted_without_verdict(rc: int, output: str) -> bool:
    """Return True when a pytest leg was torn down before reaching any verdict.

    Two arms: a shell-reported SIGTERM/SIGINT/SIGHUP exit status, or the
    channel-collapse signature (``_XDIST_CHANNEL_COLLAPSE_RE``). Decoding
    ``128 + N`` is sound only here: every rc a leg classifier sees comes from
    ``_run_cmd``'s ``/bin/bash`` wrapper, directly or as ``_run_segmented``'s
    first nonzero rc, so verify knows the shell is its own.

    Any failure evidence vetoes both arms, because a killed session prints no
    short summary: an ``F`` or ``E`` in a progress line, including the
    unterminated final one whatever another writer glued onto it, or a
    ``FAILED``/``ERROR`` outcome on a ``-v`` line.
    """
    if (
        _carries_pytest_failure_verdict(output)
        or _PYTEST_PROGRESS_FAILURE_RE.search(output)
        or _PYTEST_VERBOSE_FAILURE_RE.search(output)
    ):
        return False
    return is_shell_reported_external_kill(rc) or bool(_XDIST_CHANNEL_COLLAPSE_RE.search(output))


def _leg_aborted_without_verdict(tool: ToolKind, rc: int, output: str) -> bool:
    """Return True when a leg was torn down before reaching any verdict.

    A pytest leg answers through ``_pytest_session_aborted_without_verdict``.
    Any other leg needs a shell-reported kill and output proving no finding
    was reached (``verify_classify.py::output_proves_no_finding``).
    """
    if tool is ToolKind.PYTEST:
        return _pytest_session_aborted_without_verdict(rc, output)
    return is_shell_reported_external_kill(rc) and output_proves_no_finding(tool, output)


# Pytest node-id extraction for the main-tip-sweep isolated-rerun confirm gate
# (task 2370). Three failure surfaces produce a recoverable node-id:
#   1. A genuine assertion/collection-level test failure: the ``FAILED
#      <nodeid>`` summary line pytest prints per failing test (optionally
#      followed by a trailing `` - <reason>``, e.g. `` - AssertionError:
#      ...``).
#   2. A fixture/teardown/collection ERROR: the ``ERROR <nodeid>`` short
#      summary line pytest prints for a test whose setup/teardown raised
#      (test-level, ``::``-qualified), or the bare ``ERROR <file.py>`` form
#      pytest prints when an entire module fails to collect (no single test
#      to name, so the whole file becomes the isolation target). Without
#      this surface, a failing_result mixing a genuine ERROR with one or
#      more load-induced FAILED flakes would extract only the FAILED
#      node-ids, re-run just those, see them pass, and suppress — masking
#      the ERROR, which is never re-run.
#   3. An xdist worker crash (task 1907's --max-worker-restart=0): either an
#      explicit ``crashed while running '<nodeid>'`` notice, or — when that
#      phrasing is absent — the in-progress ``<nodeid>`` line pytest-xdist
#      prints immediately before reporting ``[gwN] node down: Not properly
#      terminated`` for the worker that was running it.
# The FAILED/ERROR summary-line patterns and the node-down-preceding pattern
# are all line-anchored (``^``), like the _PYTEST_* patterns above, so they
# don't false-match indented traceback prose. _XDIST_CRASH_NODEID_RE is the
# one exception: the crash notice is not line-anchored (it can appear
# mid-line), so it instead relies on its distinctive literal "crashed while
# running" prefix to avoid false matches.
# Every extracted id passes through ``strip_xdist_group_suffix``.
_FAILED_LINE_NODEID_RE = re.compile(r'^FAILED\s+(\S+\.py::\S+)', re.MULTILINE)
_ERROR_LINE_NODEID_RE = re.compile(r'^ERROR\s+(\S+\.py::\S+)', re.MULTILINE)
_ERROR_LINE_FILE_RE = re.compile(r'^ERROR\s+(\S+\.py)(?:\s|$)', re.MULTILINE)
_XDIST_CRASH_NODEID_RE = re.compile(
    r"crashed while running '?([^'\s]+\.py::[^'\s]+)'?", re.MULTILINE,
)
_XDIST_NODE_DOWN_PRECEDING_NODEID_RE = re.compile(
    r'^(\S+\.py::\S+?)\s*\n\[gw\d+\] node down: Not properly terminated',
    re.MULTILINE,
)


def strip_xdist_group_suffix(node_id: str) -> str:
    """*node_id* without the ``@<groups>`` suffix xdist appends under ``--dist loadgroup``.

    The suffix comes from ``xdist/remote.py::WorkerInteractor.pytest_collection_modifyitems``
    and is not an id plain pytest accepts.  An id with no ``::`` or with an unclosed
    ``[`` in its final segment is returned unchanged.
    """
    head, sep, name = node_id.rpartition('::')
    if not sep:
        return node_id
    params_end = name.rfind(']')
    if name.rfind('[') > params_end:
        return node_id
    at = name.find('@', params_end + 1)
    return node_id if at < 0 else f'{head}{sep}{name[:at]}'


class FailureKind(StrEnum):
    FAILED = 'failed'
    ERROR = 'error'


@dataclass(frozen=True)
class PytestFailure:
    node_id: str
    kind: FailureKind
    first_line: str


@dataclass(frozen=True)
class _FailureMatch:
    position: int
    node_id: str
    kind: FailureKind
    summary_reason: str | None  # None: the surface is not a short-summary line


_SUMMARY_LINE_SURFACES = (
    (_FAILED_LINE_NODEID_RE, FailureKind.FAILED),
    (_ERROR_LINE_NODEID_RE, FailureKind.ERROR),
    (_ERROR_LINE_FILE_RE, FailureKind.ERROR),
)
_XDIST_CRASH_SURFACES = (
    (_XDIST_CRASH_NODEID_RE, FailureKind.FAILED),
    (_XDIST_NODE_DOWN_PRECEDING_NODEID_RE, FailureKind.FAILED),
)
_SUMMARY_REASON_SEPARATOR = ' - '
_SECTION_HEADER_RE = re.compile(r'^_+ (.+?) _+$', re.MULTILINE)
_SECTION_END_RE = re.compile(rf'^(?:_+ .+ _+|{_PYTEST_BARRED_HEADER})$', re.MULTILINE)
_ERROR_SECTION_PREFIX_RE = re.compile(r'^ERROR (?:at (?:setup|teardown) of|collecting) ')
_TRACEBACK_E_PREFIX = 'E   '


def _summary_reason(test_output: str, match: re.Match[str]) -> str:
    line_end = test_output.find('\n', match.end(1))
    rest = test_output[match.end(1) : len(test_output) if line_end < 0 else line_end]
    return rest.partition(_SUMMARY_REASON_SEPARATOR)[2].strip()


def _failure_matches(test_output: str) -> list[_FailureMatch]:
    matches = [
        _FailureMatch(
            m.start(1), strip_xdist_group_suffix(m.group(1)), kind, _summary_reason(test_output, m),
        )
        for pattern, kind in _SUMMARY_LINE_SURFACES
        for m in pattern.finditer(test_output)
    ]
    matches += [
        _FailureMatch(m.start(1), strip_xdist_group_suffix(m.group(1)), kind, None)
        for pattern, kind in _XDIST_CRASH_SURFACES
        for m in pattern.finditer(test_output)
    ]
    return sorted(matches, key=lambda match: match.position)


def _section_title(node_id: str) -> str:
    return '.'.join(node_id.split('::')[1:]) or node_id


_SectionBodies = dict[tuple[str, FailureKind], list[str]]


def _section_bodies(test_output: str) -> _SectionBodies:
    """Every FAILURES/ERRORS section body, keyed by its ``(title, kind)``, in output order."""
    bodies: _SectionBodies = {}
    for header in _SECTION_HEADER_RE.finditer(test_output):
        title = _ERROR_SECTION_PREFIX_RE.sub('', header.group(1))
        kind = FailureKind.ERROR if title != header.group(1) else FailureKind.FAILED
        section_end = _SECTION_END_RE.search(test_output, header.end())
        body = test_output[header.end() : section_end.start() if section_end else len(test_output)]
        bodies.setdefault((title, kind), []).append(body)
    return bodies


def _section_body_of(sections: _SectionBodies, node_id: str, kind: FailureKind) -> str | None:
    candidates = sections.get((_section_title(node_id), kind), [])
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    path_line = re.compile(rf'^{re.escape(node_id.partition("::")[0])}:\d+:', re.MULTILINE)
    naming_path = [body for body in candidates if path_line.search(body)]
    return naming_path[0] if len(naming_path) == 1 else None


def _section_first_error_line(sections: _SectionBodies, node_id: str, kind: FailureKind) -> str:
    """First ``E   `` line of the FAILURES/ERRORS section pytest printed for the test."""
    body = _section_body_of(sections, node_id, kind)
    traceback_line = _PYTEST_TRACEBACK_E_RE.search(body) if body is not None else None
    if traceback_line:
        return traceback_line.group(0).removeprefix(_TRACEBACK_E_PREFIX).strip()
    return ''


def _stated_first_line(matches: list[_FailureMatch]) -> str | None:
    """The summary-line reason, ``''`` when no surface can carry one, ``None`` when the sections must be read."""
    stated_reasons = [m.summary_reason for m in matches if m.summary_reason]
    if stated_reasons:
        return stated_reasons[0]
    if any(m.summary_reason is not None for m in matches):
        return None
    return ''


def parse_pytest_failures(test_output: str) -> tuple[PytestFailure, ...]:
    """Parse the failing, errored and crashed tests named in pytest *test_output*.

    Reads the five surfaces documented above ``_FAILED_LINE_NODEID_RE``, in
    first-seen (leftmost-match) order, de-duplicated on ``(node_id, kind)``: a
    node that is both FAILED and ERROR yields two entries.  ``first_line`` is the
    reason on the short-summary line, else the first ``E   `` line of the test's
    own FAILURES/ERRORS section, else ``''``; it is not length-capped.  Sections
    sharing a title are told apart by the ``path:line:`` lines naming the test's
    file; if that does not single one out, ``first_line`` is ``''``.  Returns
    ``()`` for falsy *test_output*.
    """
    if not test_output:
        return ()
    by_identity: dict[tuple[str, FailureKind], list[_FailureMatch]] = {}
    for match in _failure_matches(test_output):
        by_identity.setdefault((match.node_id, match.kind), []).append(match)
    stated = {identity: _stated_first_line(matches) for identity, matches in by_identity.items()}
    sections = _section_bodies(test_output) if None in stated.values() else {}
    return tuple(
        PytestFailure(
            node_id, kind,
            _section_first_error_line(sections, node_id, kind) if line is None else line,
        )
        for (node_id, kind), line in stated.items()
    )


def failure_sections(test_output: str, failures: Iterable[PytestFailure]) -> dict[PytestFailure, str]:
    """Each of *failures*' own FAILURES/ERRORS section body in *test_output*, for those a section singles out.

    A failure whose section is absent, or shares its title with another it cannot be told
    apart from (see ``parse_pytest_failures``), has no entry.
    """
    sections = _section_bodies(test_output)
    return {
        failure: body
        for failure in failures
        if (body := _section_body_of(sections, failure.node_id, failure.kind)) is not None
    }


def node_ids_of(failures: Iterable[PytestFailure]) -> list[str]:
    """Node ids in order, de-duplicated on ``node_id`` alone."""
    return list(dict.fromkeys(failure.node_id for failure in failures))


def reproduced_failures(
    original: Sequence[PytestFailure], rerun: Sequence[PytestFailure],
) -> tuple[PytestFailure, ...]:
    """The *rerun* failures that confirm a failure of *original*, in *rerun* order.

    A re-run failure confirms an original for the same node id only, and a
    setup or collection ERROR confirms only an original ERROR of that node: a
    FAILED original is not reproduced by an ERROR the re-run's own form can
    produce.  Both outputs must come from the same command run from the same
    cwd, because pytest's summary ids are cwd-relative.
    """
    original_kinds: dict[str, set[FailureKind]] = {}
    for failure in original:
        original_kinds.setdefault(failure.node_id, set()).add(failure.kind)
    return tuple(
        failure
        for failure in rerun
        if failure.node_id in original_kinds
        and (failure.kind is FailureKind.FAILED or FailureKind.ERROR in original_kinds[failure.node_id])
    )


def _extract_failing_test_ids(test_output: str) -> list[str]:
    """Node-ids of failing/errored/crashed tests in first-seen order, de-duplicated.

    ``[]`` when *test_output* is falsy or names no recoverable node-id; the
    caller (``confirm_main_tip_failure_is_real``) treats that as "unconfirmable"
    and fails safe to alarm.  Byte-identical to the pre-typed-parse scan.
    """
    return list(dict.fromkeys(match.node_id for match in _failure_matches(test_output)))


def _xdist_crash_message(
    test_output: str,
    worktree_log_paths: list[str],
    archive_log_paths: list[str],
) -> str:
    """The VerifyInfraError message for a bare worker crash: what crashed, and where its logs are.

    Names only paths the persistence step returned, so every named file exists.
    """
    crashed = ', '.join(_extract_failing_test_ids(test_output)) or 'no node-id in the crash notice'
    if archive_log_paths:
        where = f'logs archived: {", ".join(archive_log_paths)}'
    elif worktree_log_paths:
        where = (
            'logs NOT archived, worktree copies only (lost with the worktree): '
            f'{", ".join(worktree_log_paths)}'
        )
    else:
        where = (
            'no log was persisted for this verify (no attempt id/task id or no '
            '.task/ dir; a persistence error is in the orchestrator log)'
        )
    return f'bare pytest-xdist worker crash reclassified as transient infra; crashed: {crashed}; {where}'


class _JunitTestIds(NamedTuple):
    """One junitxml report's test ids, split by what the report says happened.

    ``failing`` holds testcases with a ``<failure>`` or ``<error>`` child;
    ``skipped`` holds testcases the run NEVER EXECUTED.  The two are disjoint,
    and a testcase in neither ran and passed — the only state from which a
    caller may conclude "main ran it and it was green".
    """

    failing: list[str]
    skipped: list[str]
    testcases: int


# pytest's junitxml records two outcomes of tests that DID run as a
# ``<skipped>`` child: an xfail (typed ``pytest.xfail``) and a strict XPASS
# (untyped, with this fixed message) — see
# ``_pytest/junitxml.py::_NodeReporter.append_skipped`` and ``::append_failure``.
# Neither belongs in the never-executed population.
_PYTEST_XFAIL_SKIP_TYPE = 'pytest.xfail'
_PYTEST_STRICT_XPASS_SKIP_MESSAGE = 'xfail-marked test passes unexpectedly'


def _junit_testcase_id(testcase: ET.Element) -> str:
    """``classname::name``, else ``file::name``, else the bare ``name``.

    The ONE id spelling for every vector parsed from a report.  The vectors are
    set-differenced against each other and against main's baselines, so two
    spellings would make every such comparison silently miss.
    """
    name = testcase.get('name', '')
    owner = testcase.get('classname') or testcase.get('file')
    return strip_xdist_group_suffix(f'{owner}::{name}' if owner else name)


def _junit_dotted_path(path: str) -> str:
    """A node id's file *path* as a junit classname spells it.

    The path half of ``_pytest/junitxml.py::mangle_test_address``.
    """
    return path.replace('/', '.').removesuffix('.py')


def _junit_spelling(node_id: str) -> str:
    """*node_id* as :func:`_junit_testcase_id` spells its testcase, when the rootdir is the id's root.

    Mirrors ``_pytest/junitxml.py::mangle_test_address``.
    """
    path, bracket, params = node_id.partition('[')
    names = path.split('::')
    names[0] = _junit_dotted_path(names[0])
    names[-1] += bracket + params
    return f"{'.'.join(names[:-1])}::{names[-1]}"


def _junit_container(node_id: str) -> str:
    """The junit classname of *node_id* read as a module or class, when the rootdir is the id's root."""
    path, *names = node_id.partition('[')[0].split('::')
    return '.'.join([_junit_dotted_path(path), *names])


def _junit_classname_under(classname: str, containers: Collection[str]) -> bool:
    return any(classname == container or classname.startswith(f'{container}.') for container in containers)


def _junit_testcase_never_ran(testcase: ET.Element) -> bool:
    skipped = testcase.find('skipped')
    return (
        skipped is not None
        and skipped.get('type') != _PYTEST_XFAIL_SKIP_TYPE
        and skipped.get('message') != _PYTEST_STRICT_XPASS_SKIP_MESSAGE
    )


def _extract_test_ids_from_junit(path: Path) -> _JunitTestIds | None:
    """Parse the pytest junitxml report at *path* ONCE into failing and skipped ids.

    Task μ (verify-scope-inversion-prd.md) introduced the failing vector as the
    STRUCTURED baseline-attribution signal (the stdout-regex counterpart is
    :func:`_extract_failing_test_ids`); task 3226 added the skipped vector,
    because the failing vector alone cannot tell "main ran it and it passed"
    from "main never ran it".  The SAME parser feeds both the per-main-SHA
    baseline probe and a branch's merge-gate result, so diff consistency — not
    exact pytest-node-id fidelity — is what matters.  ``root.iter('testcase')``
    handles a ``<testsuites>`` wrapper, a bare ``<testsuite>`` root, and several
    ``<testsuite>`` blocks alike; ids are sorted and de-duplicated.

    Returns ``None`` when *path* is missing, empty or malformed — "no junit
    collected", the B3 degrade signal.  Never ``([], [])`` for that case: an
    empty pair claims "main ran everything and nothing failed", the very
    conclusion a missing report must not license.  Never raises.
    """
    try:
        tree = ET.parse(path)
    except (OSError, ET.ParseError):
        return None
    root = tree.getroot()
    if root is None:
        return None

    failing: set[str] = set()
    skipped: set[str] = set()
    testcases = 0
    for testcase in root.iter('testcase'):
        testcases += 1
        if testcase.find('failure') is not None or testcase.find('error') is not None:
            failing.add(_junit_testcase_id(testcase))
        elif _junit_testcase_never_ran(testcase):
            skipped.add(_junit_testcase_id(testcase))
    return _JunitTestIds(failing=sorted(failing), skipped=sorted(skipped), testcases=testcases)


def extract_test_outcomes_from_junit(path: Path) -> dict[str, str] | None:
    """``{junit id: 'passed' | 'skipped'}`` for every testcase of the report at *path* that did not fail.

    Ids use the spelling of :func:`_extract_test_ids_from_junit`.  ``'skipped'``
    means the test never executed; an xfail or a strict XPASS ran and counts as
    ``'passed'``.  A testcase with a ``<failure>`` or ``<error>`` child is
    absent.  ``None`` when *path* is missing, empty or malformed; never raises.
    """
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    if root is None:
        return None
    return {
        _junit_testcase_id(testcase): 'skipped' if _junit_testcase_never_ran(testcase) else 'passed'
        for testcase in root.iter('testcase')
        if testcase.find('failure') is None and testcase.find('error') is None
    }


NodeIdStatus = Literal['pass', 'fail', 'error', 'skipped']

#: The status of an id named by several testcases (its parametrizations, or a
#: test that failed and then errored in teardown): the first of these any has.
_NODE_ID_STATUS_PRECEDENCE: tuple[NodeIdStatus, ...] = ('fail', 'error', 'skipped', 'pass')


#: Bound on a ``NodeIdResult.detail``: a long traceback keeps its head, where
#: the assertion message is.
_NODE_ID_DETAIL_MAX_CHARS = 4000


@dataclass(frozen=True)
class NodeIdResult:
    """One node id's outcome from ``run_node_id_results``.

    ``detail`` is the junit ``<failure>``/``<error>`` message attribute and
    text, which carry the assertion message and traceback, bounded by
    ``_NODE_ID_DETAIL_MAX_CHARS``; ``''`` for a pass, a skip, or an id no
    testcase reported. It is NOT pytest's captured stdout/stderr:
    ``junit_logging`` is not enabled.
    """

    status: NodeIdStatus
    detail: str = ''


def _by_node_id_precedence(result: NodeIdResult) -> int:
    return _NODE_ID_STATUS_PRECEDENCE.index(result.status)


def _junit_outcome_detail(outcome: ET.Element) -> str:
    parts = (outcome.get('message', ''), (outcome.text or '').strip())
    return '\n'.join(part for part in parts if part)[:_NODE_ID_DETAIL_MAX_CHARS]


def _junit_testcase_result(testcase: ET.Element) -> NodeIdResult:
    failure = testcase.find('failure')
    if failure is not None:
        return NodeIdResult('fail', _junit_outcome_detail(failure))
    error = testcase.find('error')
    if error is not None:
        return NodeIdResult('error', _junit_outcome_detail(error))
    return NodeIdResult('skipped' if _junit_testcase_never_ran(testcase) else 'pass')


def _junit_testcase_results(path: Path) -> dict[str, NodeIdResult] | None:
    """``{junit id: result}`` for every testcase of the report at *path*; ``None`` when no report parsed.

    A ``<failure>`` is ``'fail'``. An ``<error>`` without one, a setup or
    teardown error, is ``'error'``: the test got no verdict. A test that never
    executed is ``'skipped'``; any other testcase ran and passed. Ids use the
    spelling of :func:`_extract_test_ids_from_junit`. pytest writes a test that
    fails and then errors in teardown as two testcases with one id; repeats
    fold by ``_NODE_ID_STATUS_PRECEDENCE``, keeping the winning testcase's
    detail, so that test stays ``'fail'`` with its failure text.
    """
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    if root is None:
        return None
    results: dict[str, NodeIdResult] = {}
    for testcase in root.iter('testcase'):
        testcase_id = _junit_testcase_id(testcase)
        result = _junit_testcase_result(testcase)
        prior = results.get(testcase_id)
        results[testcase_id] = result if prior is None else min(prior, result, key=_by_node_id_precedence)
    return results


def _extract_failing_test_ids_from_junit(path: Path) -> list[str] | None:
    """The failing half of :func:`_extract_test_ids_from_junit`; ``None`` when no report parsed."""
    ids = _extract_test_ids_from_junit(path)
    return None if ids is None else ids.failing


def _worker_death_cause_hint(output: str, truncation_evidence: str) -> str:
    """Rung 0 of ``_extract_cause_hint``: the hint for a truncated session.

    Reports BOTH facts, never just one: the abort marker, then the first
    failure that is not the dead worker's own artefact
    (``_first_surviving_failure_line``). Suppressing every failure on
    truncation would recreate task 4066's incident (8 real failures silently
    hidden), while naming only the survivor would let the ladder quote a
    partial tally as though it were complete. When nothing survives, the
    *truncation_evidence* is quoted (the bailout line, or under ``-q`` where
    the run stopped), so the hint always says WHY there is no verdict.
    """
    survivor = _first_surviving_failure_line(output)
    detail = (
        f'first surviving failure: {survivor}' if survivor is not None
        else truncation_evidence
    )
    return f'{WORKER_DEATH_SUMMARY_MARKER}; {detail}'.strip()[:200]


def _extract_cause_hint(output: str) -> str:
    """Extract a one-line failure hint from command output.

    Uses a pattern ladder (first match wins):
    0. xdist WORKER-DEATH TRUNCATION — see below; pre-empts the whole ladder
    1. ``FAILED test::name`` — pytest failure lines (start of line), a dead
       worker's fabricated one only when no other exists
    2. ``INTERNALERROR>`` — pytest collection / plugin errors
    3. ``===== N failed in Xs =====`` — pytest summary line
    4. ``error: …``         — cargo/clippy surface errors
    5. ``… FAILED``         — Rust test runner failure lines
    6. ``Command timed out after Ns: …`` — our own timeout wrapper
    7. ``ERROR: …``         — flock/script wrapper errors
    8. ``… npm (ERR!|error) …`` — npm errors
    9. last ``E   …`` line  — pytest traceback (last match wins; most specific)
    10. fallback: last non-blank line of output, with pytest progress lines
        filtered. If only progress lines remain, returns an opaque-exit message.

    RUNG 0 (task 5082, ``_worker_death_cause_hint``) fires only when
    `_is_worker_death_truncated_session` confirms xdist ABANDONED the rest of
    the suite, and it must precede two specific rungs for two specific
    reasons:

    * Ahead of RUNG 1, because the ``FAILED`` line a truncated session carries
      is typically the one xdist FABRICATED for the test the dead worker had
      in flight (`dsession.py::handle_crashitem`, ``outcome="failed"`` /
      ``when="???"``).  That test is innocent — esc-4292-3 measured that it
      passes in isolation — so rung 1 would name it as the cause and send the
      debugger after a failure that never happened.
    * Ahead of RUNG 3, because the tally after `triggershutdown()` counts only
      the tests that had already run.  Quoting it reads as a complete result
      (esc-4176-6: ``1 failed, 728 passed`` truncated vs ``19622 passed`` on a
      clean re-run of the identical command).

    RUNG 1 itself skips that fabricated line (``_failed_lines_not_crash_attributed``)
    for the same reason, outside a truncation too: after a RECOVERED crash, an
    ``-x``/``--maxfail`` stop's real failure is named instead (task 5905). A
    fabricated line is named only when no genuine ``FAILED`` line exists, and
    output with no crash notice takes an unchanged path.

    Returns ``''`` for None, empty, or whitespace-only input.
    Result is stripped to a single line and capped at 200 chars.
    """
    if not output or not output.strip():
        return ''

    truncation_evidence = _worker_death_truncation_evidence(output)
    if truncation_evidence is not None:
        return _worker_death_cause_hint(output, truncation_evidence)

    failed_lines = (
        _failed_lines_not_crash_attributed(output) or _PYTEST_FAILED_LINE_RE.findall(output)
    )
    if failed_lines:
        return failed_lines[0].strip()[:200]

    _HINT_PATTERNS = [
        _PYTEST_INTERNALERROR_RE,
        _PYTEST_FAILURE_SUMMARY_RE,
        re.compile(r'^error: .+$', re.MULTILINE),
        re.compile(r'^.+\s+FAILED$', re.MULTILINE),
        re.compile(
            r'^Command (?:timed out after \d+s|clock-stop timed out[^:]+):.+$',
            re.MULTILINE,
        ),
        re.compile(r'^ERROR: .+$', re.MULTILINE),
        re.compile(r'^.*npm (ERR!|error).*$', re.MULTILINE),
    ]

    for pattern in _HINT_PATTERNS:
        m = pattern.search(output)
        if m:
            return m.group(0).strip()[:200]

    # Pytest traceback E-line — capture LAST one (most specific).
    e_matches = _PYTEST_TRACEBACK_E_RE.findall(output)
    if e_matches:
        return e_matches[-1].strip()[:200]

    # Filtered fallback: drop pytest progress lines before the last-non-blank.
    # Without this, a killed-mid-run pytest surfaces lines like
    # "orchestrator/tests/test_scheduler.py .." as the cause hint.
    meaningful = [
        line for line in reversed(output.splitlines())
        if line.strip()
        and not _PYTEST_PROGRESS_BARE_RE.match(line)
        and not _PYTEST_PROGRESS_FILE_RE.match(line)
    ]
    if not meaningful:
        return 'opaque test exit (no failure markers in output)'
    return meaningful[0].strip()[:200]


# ---------------------------------------------------------------------------
# Failure-anchored excerpting (PART 1, task 2549) — VerifyResult.failure_report
# used to slice a fixed test_output[-3000:] tail for its "## Test Failures"
# section. For a long suite that tail is a PASS-wall that elides the actual
# failing test, so downstream block reports/investigators chase the wrong
# thing. _failure_anchored_excerpt locates failure markers instead and
# excerpts bounded context windows around them, falling back to the tail
# only when no marker is found. A separate, deliberately independent concern
# from _extract_cause_hint (the one-line human hint ladder above) and from
# verify_classify.classify_failure (the machine FailureCategory) — this only
# decides what raw text goes into the report's code block.
# ---------------------------------------------------------------------------

# "Strong" markers: structurally specific to a real failure line, effectively
# never emitted by unrelated prose or fixture/decoy data (e.g. a test whose
# body happens to print the literal string "FAIL:" to demonstrate parsing
# behavior). Reuses the existing _PYTEST_FAILED_LINE_RE / _PYTEST_INTERNALERROR_RE
# constants above so the excerpt anchors on the same grounded pytest-line
# shapes _extract_cause_hint already relies on.
_TRAILING_FAILED_RE = re.compile(r'^.+\s+FAILED\s*$', re.MULTILINE)
_TRACEBACK_HEADER_RE = re.compile(r'Traceback \(most recent call last\)')
_RUST_PANIC_RE = re.compile(r'\bpanicked\b')
_RUSTC_ERROR_CODE_RE = re.compile(r'error\[E\d+\]:')

_STRONG_FAILURE_MARKER_RE = re.compile(
    '|'.join(p.pattern for p in (
        _PYTEST_FAILED_LINE_RE,
        _TRAILING_FAILED_RE,
        _PYTEST_INTERNALERROR_RE,
        _TRACEBACK_HEADER_RE,
        _RUST_PANIC_RE,
        _RUSTC_ERROR_CODE_RE,
    )),
    re.MULTILINE,
)

# "Weak" markers: real failure signal, but generic enough that fixture/decoy
# output can emit lookalikes (a test asserting on parser behavior might print
# a literal "FAIL:" line; a benign log line can start with "error:"). Only
# consulted for anchoring windows — never preferred over a strong marker's
# window when the excerpt must be capped (see _failure_anchored_excerpt).
_BARE_FAIL_COLON_RE = re.compile(r'^FAIL:\s', re.MULTILINE)
_GENERIC_ERROR_LINE_RE = re.compile(r'^error:', re.MULTILINE)

_WEAK_FAILURE_MARKER_RE = re.compile(
    '|'.join(p.pattern for p in (
        _BARE_FAIL_COLON_RE,
        _GENERIC_ERROR_LINE_RE,
        _PYTEST_TRACEBACK_E_RE,
    )),
    re.MULTILINE,
)

# Union of strong+weak, plus a trailing bare "FAILED" substring alternative —
# used by failure_report() to pick the test section's HEADING: a match is
# headed ## Test Failures, no match is the labelled ## Test Output. It no
# longer decides whether the section appears; any non-empty test output does
# (task 5357). (Broadened from the legacy `'FAILED' in test_output` substring
# check to "any failure marker present, OR that legacy substring itself".) The
# trailing `FAILED` alternative is what makes this a *genuine* superset: a
# structurally-anchored marker alone is NOT one, since e.g. a cargo summary
# line like "test result: FAILED. 3 passed; 1 failed" has no line-start/
# line-end FAILED (see _PYTEST_FAILED_LINE_RE / _TRAILING_FAILED_RE) and no
# strong/weak marker at all, yet still contains the old substring — without
# this alternative such output would be headed as marker-less.
# Note this union is the heading *selector* only; _failure_anchored_excerpt anchors
# windows using _STRONG_FAILURE_MARKER_RE/_WEAK_FAILURE_MARKER_RE directly
# (not this pattern), so a gate-only match like the cargo line above falls
# back to _failure_anchored_excerpt's tail slice — identical to pre-anchoring
# (legacy) behavior for that case, i.e. no regression there either.
_FAILURE_MARKER_RE = re.compile(
    _STRONG_FAILURE_MARKER_RE.pattern + '|' + _WEAK_FAILURE_MARKER_RE.pattern + '|FAILED',
    re.MULTILINE,
)


def _failure_anchored_excerpt(output: str, *, cap: int = 3000, window: int = 10) -> str:
    """Excerpt *output* around failure markers instead of a fixed tail slice.

    Locates every failure-marker line (FAILED / trailing "... FAILED" /
    INTERNALERROR> / Traceback / panicked / error[E..]: / bare FAIL: /
    generic error: / pytest "E   " lines), builds a *window*-line context
    block around each, and merges overlapping/adjacent blocks into one
    contiguous excerpt (joining any remaining disjoint blocks with a short
    "..." elision separator). Falls back to ``output[-cap:]`` (today's
    behavior) when no marker is found at all. Pure string function, no I/O.

    Decoy suppression (best-effort): when the merged excerpt exceeds *cap*,
    windows anchored ONLY on a "weak" marker (bare ``FAIL:``, generic
    ``error:``, or a lone pytest ``E   `` line — patterns fixture/decoy data
    can emit incidentally) are dropped before falling back to hard
    tail-truncation, so a "strong" structured marker (FAILED <path>::<test>,
    trailing "... FAILED", Traceback, panicked, error[E..]:, INTERNALERROR>)
    is preferred to survive the cap.

    Short-circuit: when *output* already fits within *cap*, it is returned
    unchanged (byte-identical to today's tail slice, which is a no-op for
    anything shorter than the cap) — windowing only matters once *output*
    is long enough to need trimming in the first place.
    """
    if len(output) <= cap:
        return output

    lines = output.split('\n')
    strong_idxs = {i for i, ln in enumerate(lines) if _STRONG_FAILURE_MARKER_RE.search(ln)}
    weak_idxs = {
        i for i, ln in enumerate(lines)
        if i not in strong_idxs and _WEAK_FAILURE_MARKER_RE.search(ln)
    }
    marker_idxs = strong_idxs | weak_idxs
    if not marker_idxs:
        return output[-cap:]

    # One window per marker line, sorted by start so overlap-merging is a
    # single left-to-right sweep.
    raw_windows = sorted(
        (max(0, i - window), min(len(lines), i + window + 1), i in strong_idxs)
        for i in marker_idxs
    )
    merged: list[list] = []
    for start, end, is_strong in raw_windows:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] = merged[-1][2] or is_strong
        else:
            merged.append([start, end, is_strong])

    def _render(windows: list[list]) -> str:
        blocks = []
        prev_end = None
        for start, end, _is_strong in windows:
            if prev_end is not None and start > prev_end:
                blocks.append('...')
            blocks.append('\n'.join(lines[start:end]))
            prev_end = end
        return '\n'.join(blocks)

    excerpt = _render(merged)
    if len(excerpt) <= cap:
        return excerpt

    # Over budget: drop windows with no strong marker (decoy de-prioritization).
    strong_only = [w for w in merged if w[2]]
    if strong_only:
        excerpt = _render(strong_only)
        if len(excerpt) <= cap:
            return excerpt

    # Still over cap (or no strong windows survived) — hard tail-truncate.
    return excerpt[-cap:]


_NO_FAILURE_MARKER_NOTE = (
    'No failure marker matched in this output; the block above is its raw '
    'tail, unfiltered.'
)


def _render_output_section(
    heading: str, output: str, *, cap: int, note: str | None = None,
    logs_listed: bool = False,
) -> str:
    """Render one leg's captured output as a failure-report section.

    Serves failure_report's invariant that a non-empty leg output is never
    silently dropped: every leg goes through this one renderer, which excerpts
    with :func:`_failure_anchored_excerpt` and labels what it shows, including
    when the excerpt is shorter than the output. Shape contract: the fence
    sits directly under the heading and every annotation follows the closing
    fence, because
    ``orchestrator/src/orchestrator/b3_gate.py::_strip_captured_output`` strips
    only a fence opened directly under a heading listed in
    ``_FAILURE_REPORT_CAPTURED_HEADINGS``, which must name every heading this
    helper renders.
    """
    excerpt = _failure_anchored_excerpt(output, cap=cap)
    annotations = [note] if note else []
    if len(excerpt) < len(output):
        truncation = f'Excerpt: {len(excerpt):,} of {len(output):,} characters shown.'
        if logs_listed:
            truncation += ' Full output: the log files listed under Verify Logs.'
        annotations.append(truncation)
    section = f'{heading}\n\n```\n{excerpt}\n```'
    if annotations:
        section += '\n\n' + '\n'.join(annotations)
    return section


# _ARCHIVE_DENY_LIST, _CATEGORY_PRIORITY, and PREEXISTING_BREAK_SKIP_CATEGORIES
# are re-exported (imported above) from orchestrator.verify_categories, the
# single source of truth for the per-category policy (archive / priority /
# preexisting-probe / infra-transient) — see CATEGORY_POLICY there for the
# full table and the rationale behind each category's flags. Previously these
# were three hand-written literals that had to be kept in sync by hand (see
# bug_history: task 2048, one category change required 4 registry edits + 2
# inline sets); deriving them from one table eliminates that hazard.

# Process-wide caches for main-probe results: avoid redundant worktree-add +
# full-build/test re-runs when the same task retries (helper returned False, debugger
# ran, verify failed again) or when sibling tasks probe the same unchanged main.
# Key: (main_sha, category, normalised_cause_hint); Value: (probe_time, is_preexisting).
# One signature cache per caller role, because the role sets the probe's breadth:
# under breadth='full' a merge-role probe runs every registered module and a
# task-role probe only the task-scoped set, so a verdict answers only its own role
# (_signature_probe_cache picks the cache; PRD §10). _PROBE_CACHE is the merge
# role's, and also holds the merge-only mu-fork's confirmed reds.
_PROBE_CACHE: dict[tuple[str, str, str], tuple[float, bool]] = {}
_TASK_PROBE_CACHE: dict[tuple[str, str, str], tuple[float, bool]] = {}
_PROBE_CACHE_TTL: float = 300.0  # 5 minutes; main_sha changes on every hotfix merge


# ---------------------------------------------------------------------------
# Task μ (verify-scope-inversion-prd.md) — per-main-SHA baseline attribution:
# pure failing-test-id diff helpers.  Both operate on plain iterables of test
# ids (typically VerifyResult.failing_test_ids) and are entirely side-effect
# free — no cache, no I/O.  They are the decision core of B1 ("a broad gate
# blocks a branch only for failing test ids NOT already red on main"); the
# surrounding cache/probe machinery (_BASELINE_FAILING_IDS_CACHE and friends,
# added alongside verify_failure_is_preexisting_on_main) feeds them a
# *baseline* set collected from a real main-tip probe.
# ---------------------------------------------------------------------------


def diff_new_failures(branch: Iterable[str], baseline: Iterable[str]) -> frozenset[str]:
    """Return the ids present in *branch* but absent from *baseline*.

    Plain set difference (``frozenset(branch) - frozenset(baseline)``), just
    named/typed for the baseline-attribution call sites.  Pure; no I/O, no
    caching, no ordering guarantee beyond frozenset's own (callers that need
    a stable order should ``sorted()`` the result).
    """
    return frozenset(branch) - frozenset(baseline)


def is_wholly_preexisting(branch: Iterable[str], baseline: Iterable[str]) -> bool:
    """True iff *branch* is non-empty and every id in it already appears in *baseline*.

    An empty *branch* (no failing ids at all) returns False — "wholly
    preexisting" is meaningless with nothing to attribute; a passing verify
    is the caller's concern, not this classifier's.
    """
    branch_set = frozenset(branch)
    if not branch_set:
        return False
    return not diff_new_failures(branch_set, baseline)


# Process-wide per-main-SHA failing-test-id BASELINE (task μ,
# verify-scope-inversion-prd.md, B2). An entry is determined by its SHA (and,
# per module, by that module's registered command), so it stays valid for as
# long as that SHA can be main's tip; the cache is bounded by recency of
# write/use instead of by wall-clock (task 5627). The signature caches above are
# not keyed on everything that shapes their value (the requesting task's files
# scope a task-role probe), so they keep their TTL. Neither is immune to flakes: each probe is
# one unretried run, so a flaky red here stays known until main moves past the
# SHA or the entry is evicted; known_failing_ids_on_main states what that costs.
@dataclass(frozen=True)
class _MainShaBaseline:
    """What is known to fail at one main SHA. Rebuilt, never mutated."""

    # The whole tree's failing ids, from a gate-pass seed or a full probe.
    every_module: frozenset[str] | None = None
    # Module prefix -> that module's failing ids, from narrowed probes.
    by_module: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def complete_for(self, prefixes: frozenset[str] | None) -> frozenset[str] | None:
        """Main's failing ids, complete for the scope *prefixes* (None: whole tree), or None."""
        if self.every_module is not None:
            return self.every_module
        if prefixes is None or not prefixes <= self.by_module.keys():
            return None
        return frozenset().union(*(self.by_module[p] for p in prefixes))

    def known_failing(self) -> frozenset[str]:
        """Every id known to fail; a lower bound, so empty is not evidence of green."""
        if self.every_module is not None:
            return self.every_module
        return frozenset().union(*self.by_module.values())


_BASELINE_CACHE_MAX_SHAS = 16
_BASELINE_FAILING_IDS_CACHE: OrderedDict[str, _MainShaBaseline] = OrderedDict()


def _remember_main_baseline(main_sha: str, record: _MainShaBaseline) -> None:
    _BASELINE_FAILING_IDS_CACHE[main_sha] = record
    _BASELINE_FAILING_IDS_CACHE.move_to_end(main_sha)
    while len(_BASELINE_FAILING_IDS_CACHE) > _BASELINE_CACHE_MAX_SHAS:
        evicted_sha, _ = _BASELINE_FAILING_IDS_CACHE.popitem(last=False)
        _BASELINE_SKIPPED_IDS_CACHE.pop(evicted_sha, None)


def _recall_main_baseline(main_sha: str, *, touch: bool) -> _MainShaBaseline | None:
    record = _BASELINE_FAILING_IDS_CACHE.get(main_sha)
    if record is not None and touch:
        _BASELINE_FAILING_IDS_CACHE.move_to_end(main_sha)
    return record


# Process-wide cache for the per-main-SHA SKIPPED-test-id baseline (task
# 3226).  Deliberately a PARALLEL dict rather than a field on _MainShaBaseline:
# narrowed per-module probes rebuild that record (task 5627) with no skip
# evidence of their own, and a whole-tree skipped vector must survive those
# rebuilds unchanged.  Written only by seed_main_baseline, so a skipped entry
# only ever sits beside a whole-tree failing entry seeded by the same call —
# see that function for the rule — and _remember_main_baseline evicts it with
# that entry, so both sides share one recency bound.
#
# WHY a second baseline at all: the failing baseline can only say "id X was
# red on main".  Its ABSENCE is ambiguous — it conflates "main RAN X and it
# passed" (evidence the branch broke it) with "main NEVER RAN X" (evidence of
# nothing at all).  Only the first licenses the confident task-fault verdict
# in verify_failure_is_preexisting_on_main's id-diff fast path.  This cache
# holds the second population so the two can be told apart; see the
# 2026-07-29 reify-allowlist incident, where a sibling repo's mutable state
# made a whole guard skip on one side of a comparison and pass-shaped on the
# other.
_BASELINE_SKIPPED_IDS_CACHE: dict[str, frozenset[str]] = {}


def seed_main_baseline(
    main_sha: str, ids: Iterable[str], *, skipped: Iterable[str] | None = None,
) -> None:
    """Seed (or refresh) the per-main-SHA baselines — failing, and skipped when known.

    *ids* is the whole tree's failing set at *main_sha*; ``frozenset()``
    means every module is green there. Called from the PASS path of a
    merge+full gate run (merge_sha IS the merged tree that is about to
    CAS-advance to become the next main tip — see merge_lane/post_merge_verify.py::run_post_merge_verify), so in steady state
    ``main_baseline_failing_ids`` below is a cache hit for as long as that
    SHA is main's tip and never pays for a probe (B2); and from that
    function's own whole-tree cold-start probe.

    THE SKIPPED-SIDE RULE (task 3226), stated here and nowhere else: the
    skipped entry for *main_sha* describes the same whole-tree run as its
    failing entry, or is absent.  A *skipped* of ``None`` means that run
    collected no skip evidence — "unknown", which is NOT "nothing skipped" —
    so it removes any skipped entry rather than recording an empty set, and
    :func:`cached_main_baseline_skipped_ids` then reads ``None``.  A run that
    parsed its junit report always supplies both vectors, so in steady state
    both sides are warm.  Callers pass *skipped* verbatim: a run genuinely
    did skip those tests, whereas the pass path overrides *ids* to empty
    because a passing run has no live failures (task 2590).  A narrowed
    per-module probe (task 5627) never writes the skipped side: it has skip
    evidence for part of the tree only, and a partial vector would read as
    "main skipped nothing else".
    """
    _remember_main_baseline(main_sha, _MainShaBaseline(every_module=frozenset(ids)))
    if skipped is None:
        _BASELINE_SKIPPED_IDS_CACHE.pop(main_sha, None)
    else:
        _BASELINE_SKIPPED_IDS_CACHE[main_sha] = frozenset(skipped)


async def main_baseline_failing_ids(
    config: 'OrchestratorConfig',
    module_configs: 'list[ModuleConfig]',
    git_ops: object,
    main_sha: str,
    *,
    red_module_prefixes: frozenset[str] | None = None,
) -> 'frozenset[str] | None':
    """Return the set of test ids already failing on *main_sha*, cache-first.

    *red_module_prefixes* names the modules holding the caller's red ids.
    ``None`` asks about the whole tree. A set asks only about those modules:
    each one the cache does not know yet is probed with its registered
    merge-role command, the identical per-module run a whole-tree probe
    makes, so its selection context is unchanged. It is never narrowed to
    single test ids, because module granularity keeps the identical command
    and selection context (task 4585 measured selection-dependent failures).
    An empty set needs no probe. A prefix outside
    ``verify_plan.effective_merge_module_configs`` falls back to the whole
    tree.

    Cache hit: a whole-tree entry (a gate-pass seed or a whole-tree probe of
    this sha) answers any request; per-module entries answer the modules
    they cover. No probe, no worktree.

    Cache miss: probes bare main inside ONE
    ``ephemeral_worktree(WorktreeKind.MAIN_PROBE, ..., warm_seed=True)`` —
    a leaseless, local-only probe that NEVER routes through
    :class:`~orchestrator.verify_runner.HostAllocator` or
    :class:`~orchestrator.verify_runner.RemoteRunner` (see
    :func:`verify_failure_is_preexisting_on_main`'s docstring for the full
    LEASE-SAFETY & HOST-AFFINITY rationale, which applies identically here).
    The whole-tree probe is one ``run_scoped_verification`` with no
    ``task_files``; the narrowed probe is one ``run_verification`` per
    missing red module.

    B3: when the whole tree, or any requested module, yields no junit-derived
    id set (``failing_test_ids is None`` — OPAQUE/non-pytest command, or the
    probe itself errored), the answer is ``None`` and that part is
    deliberately **not** cached, so the next caller retries rather than
    being stuck with a falsely-empty baseline for the life of the SHA.
    A probe whose run hit an ``INFRA_TRANSIENT_CATEGORIES`` leg likewise
    answers ``None`` and is not cached.

    Does not alter deferred-probe scheduling/transport (G4, task 2564).
    """
    if not main_sha:
        return None
    if red_module_prefixes is None:
        return await _whole_tree_main_baseline(config, module_configs, git_ops, main_sha)
    return await _red_module_main_baseline(
        config, module_configs, git_ops, main_sha, red_module_prefixes,
    )


def red_module_prefixes_of(result: 'VerifyResult') -> frozenset[str] | None:
    """The modules holding *result*'s red ids; None when they are not all attributed."""
    by_module = result.failing_test_ids_by_module
    if not isinstance(by_module, dict) or result.failing_test_ids is None:
        return None
    if _module_attribution_mismatch(result.failing_test_ids, by_module):
        return None
    return frozenset(prefix for prefix, ids in by_module.items() if ids)


_ProbeOutcome = TypeVar('_ProbeOutcome')


def _host_failure_categories(result: 'VerifyResult') -> list[str]:
    """The infra-transient categories a main probe's run or failing legs hit; any makes it evidence about the host, not main.

    It takes the union with the run-wide category on purpose: ``category`` is the
    severity-worst leg, and ranks env_transient below test_failure.
    """
    return sorted(
        {result.category, *(result.failing_leg_categories or ())} & INFRA_TRANSIENT_CATEGORIES
    )


async def _on_main_probe_worktree(
    git_ops: object,
    main_sha: str,
    body: Callable[[Path], Awaitable[_ProbeOutcome]],
    *,
    log_label: str,
) -> _ProbeOutcome | None:
    """*body*'s answer in a MAIN_PROBE worktree of *main_sha*; None when the worktree or *body* raised.

    *log_label* names the caller in the failure log line.

    warm_seed=True: the probe shares the rolling warm-lane CoW base with the
    ordinary task verifies it adjudicates, so any warm-base artifact bias is
    common-mode across both sides of the comparison; the COLD ground truth is
    the main-tip sweep's periodic cold control plus the '_mainsweepconfirm-'
    confirm worktree (task 5812, superseding the 2026-08-12 ruling).
    """
    from orchestrator.git_ops import EphemeralWorktreeError, WorktreeKind

    try:
        async with git_ops.ephemeral_worktree(  # type: ignore[union-attr]
            WorktreeKind.MAIN_PROBE, main_sha, warm_seed=True,
        ) as worktree:
            return await body(worktree)
    except EphemeralWorktreeError as e:
        logger.warning('%s: %s — main probe disabled for this attempt', log_label, e)
    except Exception:
        logger.warning('%s: main probe raised', log_label, exc_info=True)
    return None


async def _whole_tree_main_baseline(
    config: 'OrchestratorConfig',
    module_configs: 'list[ModuleConfig]',
    git_ops: object,
    main_sha: str,
) -> 'frozenset[str] | None':
    _cached = _recall_main_baseline(main_sha, touch=True)
    _hit = _cached.complete_for(None) if _cached is not None else None
    if _hit is not None:
        logger.debug(
            'main_baseline_failing_ids: cache hit (main_sha=%.8s, %d id(s))',
            main_sha, len(_hit),
        )
        return _hit

    probe_result = await _on_main_probe_worktree(
        git_ops, main_sha,
        lambda worktree: run_scoped_verification(
            worktree, config, module_configs, task_files=None, max_retries=0, role='merge',
        ),
        log_label='main_baseline_failing_ids',
    )
    if probe_result is None:
        return None
    if probe_result.failing_test_ids is None:
        # OPAQUE / non-pytest / probe-side failure to collect a junit
        # report — degrade (B3). Deliberately not cached: a transient
        # probe hiccup shouldn't pin "no baseline" for the SHA's life.
        logger.debug(
            'main_baseline_failing_ids: probe collected no junit ids '
            '(main_sha=%.8s) — degrading to None (B3)', main_sha,
        )
        return None
    host_categories = _host_failure_categories(probe_result)
    if host_categories:
        logger.warning(
            'main_baseline_failing_ids: probe hit a host failure %s (main_sha=%.8s) '
            '— unconfirmable, not cached', host_categories, main_sha,
        )
        return None
    ids = frozenset(probe_result.failing_test_ids)
    seed_main_baseline(main_sha, ids, skipped=probe_result.skipped_test_ids)
    return ids


async def _red_module_main_baseline(
    config: 'OrchestratorConfig',
    module_configs: 'list[ModuleConfig]',
    git_ops: object,
    main_sha: str,
    prefixes: frozenset[str],
) -> 'frozenset[str] | None':
    if not prefixes:
        return frozenset()
    registered = {
        mc.prefix: mc
        for mc in verify_plan.effective_merge_module_configs(config, module_configs)
    }
    unresolved = prefixes - registered.keys()
    if unresolved:
        logger.info(
            'main_baseline_failing_ids: red module(s) %s are not merge modules '
            '(main_sha=%.8s) — probing the whole tree', sorted(unresolved), main_sha,
        )
        return await _whole_tree_main_baseline(config, module_configs, git_ops, main_sha)

    known = _recall_main_baseline(main_sha, touch=True) or _MainShaBaseline()
    hit = known.complete_for(prefixes)
    if hit is not None:
        return hit
    missing = prefixes - known.by_module.keys()
    probed = await _probe_modules_on_main(
        config, git_ops, main_sha, [registered[p] for p in sorted(missing)],
    )
    if probed:
        current = _recall_main_baseline(main_sha, touch=False) or _MainShaBaseline()
        _remember_main_baseline(
            main_sha, replace(current, by_module={**current.by_module, **probed}),
        )
    if probed is None:
        return None
    learned = _recall_main_baseline(main_sha, touch=False) or _MainShaBaseline()
    return learned.complete_for(prefixes)


async def _probe_modules_on_main(
    config: 'OrchestratorConfig',
    git_ops: object,
    main_sha: str,
    module_configs: 'list[ModuleConfig]',
) -> dict[str, frozenset[str]] | None:
    """Each module's failing ids on bare *main_sha*, keyed by prefix.

    A module whose run collected no junit is absent from the result; the
    whole answer is ``None`` when the worktree or any run raised, or any run
    hit an ``INFRA_TRANSIENT_CATEGORIES`` leg.
    """
    sem = _module_fanout_semaphore(config, 'merge')

    async def _probe(worktree: Path, mc: 'ModuleConfig') -> VerifyResult:
        async with sem:
            return await run_verification(worktree, config, mc, max_retries=0, role='merge')

    async def _probe_each(worktree: Path) -> list[VerifyResult | BaseException]:
        # return_exceptions: no sibling may outlive the worktree it runs in.
        return await asyncio.gather(
            *(_probe(worktree, mc) for mc in module_configs), return_exceptions=True,
        )

    results = await _on_main_probe_worktree(
        git_ops, main_sha, _probe_each, log_label='main_baseline_failing_ids',
    )
    if results is None:
        return None

    collected: dict[str, frozenset[str]] = {}
    for mc, result in zip(module_configs, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning(
                'main_baseline_failing_ids: probe of module %s raised', mc.prefix,
                exc_info=result,
            )
            return None
        host_categories = _host_failure_categories(result)
        if host_categories:
            logger.warning(
                'main_baseline_failing_ids: probe of module %s hit a host failure %s '
                '(main_sha=%.8s) — the whole probe is unconfirmable, not cached',
                mc.prefix, host_categories, main_sha,
            )
            return None
        if result.failing_test_ids is not None:
            collected[mc.prefix] = frozenset(result.failing_test_ids)
    return collected


def cached_main_baseline_failing_ids(
    main_sha: str, *, red_module_prefixes: frozenset[str] | None = None,
) -> 'frozenset[str] | None':
    """Cache-ONLY peek at main's failing ids for a scope — never probes (G4, task 2564).

    *red_module_prefixes* means what it means to ``main_baseline_failing_ids``:
    ``None`` is the whole tree, a set is just those modules. The answer is
    COMPLETE for that scope or ``None``, never partial, so a caller may diff a
    branch's ids against it. Side-effect-free: it never reorders the recency bound.
    """
    _cached = _recall_main_baseline(main_sha, touch=False)
    return _cached.complete_for(red_module_prefixes) if _cached is not None else None


def known_failing_ids_on_main(main_sha: str) -> frozenset[str]:
    """The ids KNOWN to fail at *main_sha*, from any probe or seed — never probes.

    A lower bound: empty means none known, not green. It answers "is main known
    red?" (the task-2823 trivial-pass gate) and must never be diffed against.

    A known red lasts as long as its SHA's baseline. A probe is one unretried
    run, so a flaky red withholds config-only trivial passes at this SHA until
    main moves past it (a trivial pass cannot move it) or the entry is evicted.
    That is the accepted price of the gate staying armed for as long as a
    genuinely red SHA stays main's tip. A probe that hit a host failure never
    seeds it.
    """
    _cached = _recall_main_baseline(main_sha, touch=False)
    return _cached.known_failing() if _cached is not None else frozenset()


def cached_main_baseline_skipped_ids(main_sha: str) -> 'frozenset[str] | None':
    """Cache-ONLY peek at the per-main-SHA SKIPPED-id baseline — never probes.

    Mirror of :func:`cached_main_baseline_failing_ids` for the skipped
    population: pure, synchronous, side-effect-free, and bounded by the same
    SHA recency as the failing side (see :func:`_remember_main_baseline`).

    Read the return values precisely — the whole point of this cache is that
    they are NOT interchangeable:

    - ``None``      — no skip evidence for this sha: never probed, evicted,
                      or seeded by a run that collected none (see
                      :func:`seed_main_baseline`).  No verdict may be derived
                      from it.
    - ``frozenset()`` — main WAS probed and skipped nothing.
    - non-empty     — main NEVER RAN these tests.  Their absence from the
                      failing baseline is therefore not evidence that the
                      branch broke them.

    Used on the critical path by ``verify_failure_is_preexisting_on_main``'s
    id-diff fast path and by ``merge_queue._run_post_merge_verify``'s
    branch-block reason enrichment, both of which must NEVER trigger a probe
    (G4, task 2564) — hence cache-only.
    """
    return _BASELINE_SKIPPED_IDS_CACHE.get(main_sha)


class NewFailingIds(NamedTuple):
    """Branch-failing ids absent from main's failing baseline, split by attribution.

    ``unattributable`` ids are in main's SKIPPED baseline: main never ran them,
    so their absence from its failing baseline is evidence of nothing.
    ``attributable`` ids are the rest — main ran them green, or (cold skipped
    baseline) nothing says otherwise — and they blame the branch.
    """

    attributable: frozenset[str]
    unattributable: frozenset[str]


def partition_new_failing_ids(new_ids: Iterable[str], main_sha: str) -> NewFailingIds:
    """Split *new_ids* against main *main_sha*'s skipped baseline (task 3226).

    The ONE attribution rule for ids absent from main's failing baseline:
    ``verify_failure_is_preexisting_on_main`` blames the branch iff any id is
    attributable, and :func:`describe_new_failing_ids` counts only attributable
    ids as new failures.  Cache-only (via
    :func:`cached_main_baseline_skipped_ids`), so it never probes on the
    critical path (G4, task 2564); a cold skipped baseline makes every id
    attributable, which is the pre-3226 behaviour exactly.
    """
    new = frozenset(new_ids)
    unattributable = new & (cached_main_baseline_skipped_ids(main_sha) or frozenset())
    return NewFailingIds(attributable=new - unattributable, unattributable=unattributable)


SKIPPED_ON_MAIN_REASON_CLAUSE = (
    'test(s) SKIPPED on main (main never ran them — not evidence of a branch fault)'
)


def describe_new_failing_ids(new_ids: Iterable[str], main_sha: str) -> str:
    """Word the failing ids absent from main's failing baseline for a block reason.

    Partitioned by :func:`partition_new_failing_ids`: only attributable ids are
    counted as new failures; unattributable ones are named under
    :data:`SKIPPED_ON_MAIN_REASON_CLAUSE`.  With no unattributable id the
    wording is the pre-3226 one byte for byte.
    """
    attributable, unattributable = partition_new_failing_ids(new_ids, main_sha)
    clauses = []
    if attributable:
        clauses.append(
            f'{len(attributable)} new failing test(s) not present on main: '
            f"{', '.join(sorted(attributable))}"
        )
    if unattributable:
        clauses.append(
            f'{len(unattributable)} {SKIPPED_ON_MAIN_REASON_CLAUSE}: '
            f"{', '.join(sorted(unattributable))}"
        )
    return '; plus '.join(clauses)


def clear_main_probe_caches() -> None:
    """Forget every process-wide main-probe verdict and per-main-SHA baseline.

    The single reset for :data:`_PROBE_CACHE`, :data:`_TASK_PROBE_CACHE`,
    :data:`_BASELINE_FAILING_IDS_CACHE` and :data:`_BASELINE_SKIPPED_IDS_CACHE`;
    a cache added beside them belongs here too, so every caller that resets one
    resets all of them.
    """
    _PROBE_CACHE.clear()
    _TASK_PROBE_CACHE.clear()
    _BASELINE_FAILING_IDS_CACHE.clear()
    _BASELINE_SKIPPED_IDS_CACHE.clear()


def _worst_category(categories: list[str]) -> str:
    """Return the highest-severity category from *categories*.

    Priority is defined by ``_CATEGORY_PRIORITY``; a category not in the list
    sorts below all listed entries.  Returns ``''`` when *categories* is empty.
    """
    def _rank(cat: str) -> int:
        try:
            return _CATEGORY_PRIORITY.index(cat)
        except ValueError:
            return len(_CATEGORY_PRIORITY)  # unknown → lowest priority

    return min(categories, key=_rank, default='')


#: An out-of-band category, like the UNSCOPED_TYPECHECK_* gate signals and
#: verify_fallback_floor.NO_TESTS_RAN_CATEGORY: a verdict replayed from recorded
#: greens. Never a FailureCategory, ranked lowest by _worst_category as an
#: unknown, and never archived.
CACHE_HIT_CATEGORY = 'cache_hit'
_assert_sentinels_disjoint((CACHE_HIT_CATEGORY,), FailureCategory)


def _should_archive_category(category: str) -> bool:
    """Return True when the failure category warrants durable archival.

    Archival means the log is copied to ``data/verify-logs/<task_id>/`` for
    human triage — categories where the debugger can self-correct (compile
    errors, known test failures, timeouts) are excluded.

    Pure delegation to ``verify_categories.should_archive`` — a CATEGORY_POLICY
    table lookup, no ``endswith('_error')`` heuristic.  An unrecognized
    category (e.g. a verify_runner UNSCOPED_TYPECHECK_* sentinel) defaults to
    False rather than auto-archiving on a bare '_error' suffix match.
    """
    return should_archive(category)


def _serial_pytest_str(cmd: str | None, *, invocation_dir: Path | None) -> str | None:
    """Rewrite every ``pytest`` invocation in *cmd* to run serially, via VerifyCmd.

    Thin string-level wrapper around ``parse_config_command`` ->
    ``serial_pytest`` -> ``render`` (replaces ``_force_serial_pytest``): the
    recovery task 2045 proved for a shared-venv-mutation transient, applied
    structurally rather than by gambling on the concurrent ``uv sync`` window
    having closed. What the rewrite appends, and which addopts it keeps, is
    ``verify_cmd.py::serial_pytest``'s contract. This wrapper supplies its
    *ini_addopts*: those of the config pytest reads for *cmd* run from
    *invocation_dir* (``verify_plan.py::governing_addopts``). Every caller
    must name that directory; ``None`` resolves no config, so addopts are
    blanked.

    Returns *cmd* unchanged when it is ``None`` or does not parse/chain into
    a PYTEST ToolKind (e.g. a ``cargo test --workspace`` command — covers
    OPAQUE too, P1).

    **Why an unchanged raw chain logs (task 4121).** A raw-retained PYTEST
    chain comes back unchanged for any reason on
    ``verify_cmd.py::serial_pytest``'s raw no-op list; the quoted chain
    operator (``-k 'a && b'``) this was written for is now recovered. A
    SILENT no-op is its own defect — the ENV_TRANSIENT retry re-runs the
    ORIGINAL command and fails for its own reason, and an operator reading
    that log cannot tell "recovery ran without its flags" from "recovery
    ran". One WARNING makes the difference legible, the same reasoning
    ``_with_junitxml_str`` records for its own suppressed injection (task
    3218). This is the single string-level wrapper behind every
    serial-recovery call site, so one record here covers them all. When
    ``_unspliceable_pytest_spans`` finds an offending span the record names
    it, so the message states what was measured instead of asserting a
    cause.

    The gate is STRUCTURAL (``parsed.tool is ToolKind.PYTEST and parsed.raw
    is not None``): a structured PYTEST command always gains ``base_flags``,
    so it never reaches ``rewritten is parsed`` at all, and a non-PYTEST or
    OPAQUE command is an expected, benign no-op.
    """
    return _apply_serial_form(
        cmd, invocation_dir=invocation_dir, mutator=serial_pytest, flags='-p no:xdist -o addopts=',
    )


def _serial_confirm_pytest_str(cmd: str | None, *, invocation_dir: Path | None) -> str | None:
    """``_serial_pytest_str`` for a confirm re-run: ``verify_cmd.py::serial_confirm_pytest``."""
    return _apply_serial_form(
        cmd,
        invocation_dir=invocation_dir,
        mutator=serial_confirm_pytest,
        flags='-n 0 (or -p no:xdist -o addopts= where xdist is not in play)',
    )


def _apply_serial_form(
    cmd: str | None,
    *,
    invocation_dir: Path | None,
    mutator: Callable[[VerifyCmd, Sequence[str]], VerifyCmd],
    flags: str,
) -> str | None:
    """Apply a serial-form *mutator* to *cmd* under the addopts governing *invocation_dir*.

    The one body behind ``_serial_pytest_str`` and ``_serial_confirm_pytest_str``,
    whose docstring holds the contract: an unchanged raw PYTEST chain WARNs,
    naming the *flags* that could not be placed, and comes back as *cmd* itself.
    """
    if cmd is None:
        return None
    parsed = parse_config_command(cmd)
    ini_addopts = verify_plan.governing_addopts(parsed, _worktree_reader(invocation_dir))
    rewritten = mutator(parsed, ini_addopts)
    if rewritten is parsed:
        if parsed.tool is ToolKind.PYTEST and parsed.raw is not None:
            _warn_serial_flags_unapplied(cmd, parsed.raw, flags=flags)
        return cmd
    return render(rewritten)


def _warn_serial_flags_unapplied(cmd: str, raw: str, *, flags: str) -> None:
    """The WARNING ``_serial_pytest_str``'s docstring explains, naming the *flags* not placed."""
    refused = _unspliceable_pytest_spans(raw)
    reason = (
        f'the matched pytest span {refused[0]!r} ends inside an unclosed '
        f'quote, so nowhere in it could take {flags} without '
        'landing inside a live quoted argument and silently running the '
        'wrong tests'
        if refused
        else 'no pytest invocation could be located outside a quoted '
        f'argument, so there was nowhere to put {flags}'
    )
    logger.warning(
        'serial re-run flags could not be applied to %s: %s. The ORIGINAL '
        'command is being re-run unchanged instead of serially',
        cmd,
        reason,
    )


def _with_pytest_timeout_str(cmd: str | None, secs: int, *, invocation_dir: Path | None) -> str | None:
    """Inject a ``--timeout <secs>`` per-test timeout into every structured
    ``pytest`` invocation in *cmd*, via VerifyCmd.

    Thin string-level wrapper around ``parse_config_command`` ->
    ``with_pytest_timeout`` -> ``render`` (mirrors ``_serial_pytest_str``):
    appends ``--timeout <secs>`` to a structured PYTEST command's ``base_flags``.
    Returns *cmd* unchanged when it is ``None`` or does not parse into a
    structured PYTEST command (an OPAQUE / raw-retained chain / non-pytest
    command — covers the same no-op surface as ``with_pytest_timeout``, P1).

    The α confirm gate composes this OUTSIDE ``_serial_confirm_pytest_str`` —
    the generous explicit ``--timeout`` is required because the
    ``[tool.pytest.ini_options] timeout`` default is its own ini key, which
    addopts never carries, so neither serial form touches it and it would
    otherwise starve the isolated confirm run into a false non-suppression.

    No ``--timeout`` is added where pytest-timeout is ruled out for *cmd* run
    from *invocation_dir* (``pytest_timeout_plugin.py::pytest_timeout_ruled_out``);
    the run is then bounded by the verify command's own wall clock. Every
    caller must name that directory; ``None`` reads nothing, so nothing is
    ruled out.
    """
    if cmd is None:
        return None
    parsed = parse_config_command(cmd)
    rewritten = with_pytest_timeout(parsed, secs)
    if rewritten is parsed:
        return cmd
    if pytest_timeout_ruled_out(parsed, _worktree_reader(invocation_dir)):
        logger.info(
            'Per-test timeout: --timeout omitted from %r because pytest-timeout is not in play there',
            cmd,
        )
        return cmd
    return render(rewritten)


def _with_pytest_numprocesses_str(cmd: str | None, n: str) -> str | None:
    """Inject a ``-n <n>`` pytest-xdist worker cap into *cmd*, via VerifyCmd.

    Thin string-level wrapper around ``parse_config_command`` ->
    ``apply_pytest_numprocesses`` -> ``render`` (mirrors
    ``_with_pytest_timeout_str`` / ``_with_junitxml_str``). Returns *cmd*
    unchanged — BYTE-identically, via the ``is`` identity check, since a
    from-scratch render of an untouched parse is only argv-equivalent — when
    it is ``None`` or when the mutation is a no-op.

    All three of ``apply_pytest_numprocesses``' fail-safe guards ride along
    unchanged: a non-PYTEST tool (which covers OPAQUE), *n* in ``{'',
    'auto'}`` (the shipped default, so this is inert until an operator
    configures a numeric cap), and an already-serial-forced command (``-p
    no:xdist`` — injecting ``-n`` there would fail the run with
    ``unrecognized arguments: -n`` and defeat the serial-recovery safety
    net). Task 4121 adds a fourth, now defence in depth: the raw-chain
    appender REFUSES rather than splice ``-n`` into an unclosed quote,
    returning the command untouched (see
    ``verify_cmd._unspliceable_pytest_spans``).

    Unlike ``_with_junitxml_str`` — and unlike ``_serial_pytest_str``, which
    logs a raw chain it hands back unchanged — this does NOT log any of its
    no-ops. A suppressed junit injection means an expected report will not
    be written, and suppressed serial-recovery flags mean a recovery attempt
    runs without the thing that makes it a recovery; both degrade named
    capabilities. A suppressed ``-n`` just leaves the command at its
    configured worker count, which is the pre-cap status quo and not a lost
    capability.

    Task 3478 extracted this so the cap has ONE rewrite site with two
    callers — ``_run_or_skip_timed``'s non-segmented branch and the
    per-segment application inside ``_run_one_segment``. Two copies of the
    parse/mutate/identity/render dance would be free to drift (INV-5
    no-lockstep-duplication).
    """
    if cmd is None:
        return None
    parsed = parse_config_command(cmd)
    rewritten = apply_pytest_numprocesses(parsed, n)
    if rewritten is parsed:
        return cmd
    return render(rewritten)


def _with_junitxml_str(cmd: str | None, junit_path: str) -> str | None:
    """Inject ``--junitxml <junit_path>`` into a structured ``pytest`` command, via VerifyCmd.

    Thin string-level wrapper around ``parse_config_command`` ->
    ``with_junitxml`` -> ``render`` (mirrors ``_with_pytest_timeout_str``).
    Returns *cmd* unchanged — BYTE-identically, via the ``is`` identity check,
    since a from-scratch render is only argv-equivalent — when it is ``None``
    or does not parse into a structured PYTEST command.

    **Why this logs (task 3218).** The no-op is not always benign. The caller
    only injects when a junit report WAS expected: at a full-breadth merge
    verify it drives ``_extract_failing_test_ids_from_junit``, the α
    flake-confirmation gate and the per-test timeout floor, and on a task
    leg with an archive it is the leg's cost record (task 5671). Silently skipping it there degrades those
    downstream capabilities with no record anywhere — the failure mode the
    reverse-dependency widening already avoids by logging its own no-op
    (see the ``logger.warning`` in ``reverse_dependent_test_targets``'s
    caller). So a suppressed injection on a command that IS pytest is
    reported at INFO, naming the path that will not be written.

    The INFO is gated on ``parsed.tool is ToolKind.PYTEST`` deliberately: a
    lint/type/OPAQUE command was never eligible to produce junit, and logging
    those would fire on legs that were never going to collect a report,
    training operators to ignore the record.

    Siting the log HERE rather than in ``split_chain_tail`` covers every
    cause of the no-op — a raw-retained ``&&``-chain, an OPAQUE command, a
    non-pytest tool — rather than only the tail-preservation one. As of task
    3218 step-2 the tail-preservation cause is no longer reachable through
    the scoper (``verify_plan.py::scope_prefix_to_keyword``, and its string
    rendering ``_scope_to_keyword``) at all (``'pytest'`` is off
    ``_TAIL_PRESERVING_KEYWORDS``, so a chained pytest slot now comes back
    structured); this remains as
    defence in depth for a hand-written multi-clause ``test_command`` that
    reaches the injection site directly.

    *junit_path* should be absolute: the rendered command may run with a
    shifted cwd (a structured command's own ``cd <cwd_rel> &&``), so a
    relative value would land in the wrong directory.
    """
    if cmd is None:
        return None
    parsed = parse_config_command(cmd)
    rewritten = with_junitxml(parsed, junit_path)
    if rewritten is parsed:
        if parsed.tool is ToolKind.PYTEST:
            logger.info(
                'junitxml injection suppressed: %s is pytest but not structured '
                '(raw-retained &&-chain or unparseable), so no junit report will be '
                'collected at %s for this run — junit-driven failing-test extraction, '
                'flake confirmation and the per-test timeout floor are unavailable',
                cmd,
                junit_path,
            )
        return cmd
    return render(rewritten)


def _with_defect_plugin_str(cmd: str | None) -> str | None:
    """Inject ``-p _df_defect_plugin`` into a structured ``pytest`` command, via VerifyCmd.

    The string-level parse -> ``with_defect_plugin`` -> identity -> render
    wrapper, shaped like ``_with_junitxml_str``: an untouched command comes
    back BYTE-identical. A raw-retained pytest chain is the one suppression
    logged at INFO (plans/defect-tests-prd.md B22), because that leg loses a
    named capability. An OPAQUE, non-pytest or already-injected command was
    never going to gain the plugin here, so it is not logged.
    """
    if cmd is None:
        return None
    parsed = parse_config_command(cmd)
    rewritten = with_defect_plugin(parsed)
    if rewritten is parsed:
        if parsed.tool is ToolKind.PYTEST and parsed.raw is not None:
            logger.info(
                'defect plugin injection suppressed: %s is a raw-retained pytest '
                'command, so no collection map is written for this leg, and its '
                'defect proof and keep-check record unsupported',
                cmd,
            )
        return cmd
    return render(rewritten)


def _tool_for_cmd(cmd: str | None) -> ToolKind:
    """Resolve *cmd*'s ``ToolKind`` for ``classify_failure`` dispatch (task δ).

    ``None`` (the module doesn't define this check) resolves to
    ``ToolKind.OPAQUE``. In practice this default is never actually consulted
    by ``classify_failure``: every caller checks ``rc == 0`` before
    classifying, and a ``None`` command's check is always skipped (rc stays
    0) — so a failing check always has a real, non-``None`` command string.

    NOTE: this resolution is also what gates env_transient auto-recovery
    (below, ``category == FailureCategory.ENV_TRANSIENT``) — that category is
    only ever produced when a command resolves here to ``ToolKind.PYTEST``
    (see verify_classify.py's "BEHAVIORAL NARROWING" note above
    ``_ENV_TRANSIENT_PATTERNS``). A test command wrapped such that
    ``parse_config_command`` can't see a literal ``pytest`` token (e.g. a
    ``make test`` / shell-script / bare tox-nox indirection) resolves to
    ``ToolKind.OPAQUE`` here and so cannot trigger env_transient recovery,
    even if the underlying tool is in fact pytest. Not a concern for any
    test_cmd shape in production today (all contain a literal ``pytest``
    token).

    The same gating applies unconditionally to the lint/type checks: their
    commands resolve here to ``ToolKind.RUFF``/``ToolKind.PYRIGHT`` (chained
    ones too, since task 4843 — identity only, raw retained) or to
    ``ToolKind.OPAQUE``, never to ``ToolKind.PYTEST``, so the pytest-scoped
    shared-venv-mutation signatures can never fire for them — unlike the pre-δ
    tool-blind ladder, which consulted these signatures for every check's
    output (see the env-recovery retry's comment in ``run_verification`` for
    the fuller note on this narrowing).

    That is a statement about THIS pattern source only, NOT about the category
    (task 3367 correction — this NOTE previously over-claimed that a lint/type
    output "can never classify as env_transient either"). ``classify_failure``
    guard 3 (``_classify_environmental``) is tool-blind and has three
    ToolKind-independent ``ENV_TRANSIENT`` producers: task 2756's broken
    ``_merge-verify`` worktree, task 2831's restart collateral, and task 3367's
    mis-resolved pyright interpreter. A TYPE check therefore CAN classify
    ``ENV_TRANSIENT`` today, which is exactly why the env-recovery retry gate
    below now checks ``attempt.test.rc != 0`` explicitly rather than inferring
    the failing leg from the category.
    """
    if not cmd:
        return ToolKind.OPAQUE
    return parse_config_command(cmd).tool


# The wire format between `_summarize_checks`, which joins a summary's
# fragments with it, and `_aggregate_results`, which splits them back out.
_SUMMARY_FRAGMENT_SEPARATOR = ', '

# task 3173: the substring that marks a summary fragment as a signal-kill
# note.  Shared by `_killed_leg_note` (producer) and `_aggregate_results`
# (consumer), so multi-module aggregation — which rebuilds the summary by
# substring-scanning child summaries for 'tests failed'/'lint issues'/
# 'type errors' — cannot silently drop the one fact that says the run means
# nothing.  Any new consumer should match on this constant, never a literal.
#
# CONSTRAINT ON PRODUCERS: a marker-bearing fragment must not contain
# `_SUMMARY_FRAGMENT_SEPARATOR`, or `_aggregate_results`'s split cuts it in
# two and only the marker-bearing half survives — silently truncating the
# sentence, which is the exact degradation the carry-through exists to
# prevent.  Separate clauses with '; ', and pass every interpolated value
# through `_without_fragment_separator`.  Pinned by
# test_verify.py::TestKillNoteIsOneAggregationFragment, which fails at the
# producer rather than letting the consumer degrade quietly.
SIGNAL_KILL_SUMMARY_MARKER = 'killed by signal'

# The SECOND cause of a verdict-less leg (task 5082).  An external kill
# (above) means the process was stopped before it could emit a single
# diagnostic.  This one means something narrower but just as
# verdict-destroying: a pytest-xdist worker died, the `--max-worker-restart`
# cap was exceeded, and `xdist/dsession.py` called `triggershutdown()` — so
# every test still queued on every worker was ABANDONED and the tally pytest
# printed counts only what had already run.  Measured (esc-4176-6): a
# truncated run reported ``1 failed, 728 passed, 1 skipped`` where a clean
# re-run of the identical command reported ``19622 passed, 17 skipped``.
#
# Same CONSTRAINT ON PRODUCERS as above.  See `_worker_death_leg_note`.
WORKER_DEATH_SUMMARY_MARKER = 'session aborted after worker death'

# The THIRD (task 5653): a merge verify replayed a recorded green, but the
# dispatcher could not write that replay's consumption record (I6), so the
# verdict rests on evidence nothing will ever audit. Same CONSTRAINT ON
# PRODUCERS as above. See `unconsumed_replay_result`.
UNCONSUMED_REPLAY_SUMMARY_MARKER = 'replayed verdict without a consumption record'

# The FOURTH (task 5657): a module's tests were decided one by one, but what
# the pytest plugin reported of them is unusable, being unreadable or at odds
# with those decisions, so nothing says which of them ran. Same CONSTRAINT ON
# PRODUCERS as above. See `_replay_verdict_result`.
REPLAY_VERDICT_SUMMARY_MARKER = 'per-test replay verdict unusable'

# Every marker that makes a summary fragment a no-verdict note.
# `_aggregate_results` carries each such fragment through verbatim, so a new
# no-verdict note needs only its marker added here.
_NO_VERDICT_SUMMARY_MARKERS = (
    SIGNAL_KILL_SUMMARY_MARKER, WORKER_DEATH_SUMMARY_MARKER, UNCONSUMED_REPLAY_SUMMARY_MARKER,
    REPLAY_VERDICT_SUMMARY_MARKER,
)


def is_no_verdict_summary(summary: str) -> bool:
    """True when *summary* carries a no-verdict note — a signal-killed leg, an xdist-truncated session, an unconsumed replay or an unusable per-test replay verdict — so it records no verdict on the code."""
    return any(marker in summary for marker in _NO_VERDICT_SUMMARY_MARKERS)


def unconsumed_replay_result(result: 'VerifyResult', reason: str) -> 'VerifyResult':
    """*result* failed as no verdict: it replayed greens whose consumption could not be recorded (I6)."""
    return replace(
        result,
        passed=False,
        summary=f'Failures: {UNCONSUMED_REPLAY_SUMMARY_MARKER}: {_without_fragment_separator(reason)}',
        category='',
        cause_hint=reason,
    )


def _replay_verdict_result(result: 'VerifyResult', unit_id: str, reason: str) -> 'VerifyResult':
    """*result* once the plugin's verdict on test unit *unit_id* proved unusable, for
    *reason*. Which of its tests ran is unknown, so its leg leaves the cache record
    and records no green. A red keeps its verdict, since a test that ran and failed
    is evidence whatever replayed; a green fails as no verdict, since it may rest
    on replays nothing confirms."""
    record = result.cache_record
    unrecorded = replace(result, cache_record=None if record is None else replace(
        record, legs=tuple(leg for leg in record.legs if leg.unit_id != unit_id),
    ))
    if not result.passed:
        return unrecorded
    hint = f'{unit_id}: {reason}'
    return replace(
        unrecorded,
        passed=False,
        summary=f'Failures: {REPLAY_VERDICT_SUMMARY_MARKER}: {_without_fragment_separator(hint)}',
        category='',
        cause_hint=hint,
    )


def _without_fragment_separator(text: str) -> str:
    """*text* with each separator collapsed, so an interpolated value cannot split its note across the wire join."""
    return text.replace(_SUMMARY_FRAGMENT_SEPARATOR, _SUMMARY_FRAGMENT_SEPARATOR.strip())


def _leg_name(label: str, module: str | None) -> str:
    """How a no-verdict note names its leg: the module prefix, when there is one, then the slot."""
    if module is None:
        return f'{label} leg'
    return f'{_without_fragment_separator(module)} {label} leg'


def _killed_leg_note(
    label: str, rc: int, duration: float | None, *, module: str | None = None,
) -> str:
    """Describe a leg that was terminated by an external signal.

    Every clause is a MEASURED fact: which leg (its module, when given, and
    its slot), which signal delivered it, how long the process survived, and
    — the point of the whole exercise — that no verdict exists.  ``duration``
    is ``None`` (not ``0.0``) when the caller has no timing in scope, in which
    case the "after N.NNs" clause is omitted rather than fabricating "after
    0.00s".

    ``rc`` is asyncio's returncode, i.e. the NEGATIVE signal number, so the
    signal is ``-rc``.

    Clauses are separated by ``'; '``: the note must stay one fragment, per
    ``SIGNAL_KILL_SUMMARY_MARKER``'s producer constraint.
    """
    after = f' after {duration:.2f}s' if duration is not None else ''
    return (
        f'{_leg_name(label, module)} {SIGNAL_KILL_SUMMARY_MARKER} {-rc}{after}; '
        f'no diagnostics produced; verdict indeterminate'
    )


_MAX_NAMED_CRASHED_NODEIDS = 3


def _worker_death_leg_note(
    label: str, *, module: str | None = None, crashed_nodeids: Iterable[str] = (),
) -> str:
    """Describe a leg whose pytest session was TRUNCATED by a worker death.

    The sibling of ``_killed_leg_note`` above, for the second cause of a
    verdict-less leg (task 5082).  There the process was stopped before it
    could emit a single diagnostic; here it ran, printed a plausible-looking
    tally, and that tally is a LIE OF OMISSION — `xdist/dsession.py` called
    `triggershutdown()` when the ``--max-worker-restart`` cap was exceeded, so
    every test still queued on every worker was abandoned and the counts cover
    only what had already finished.

    Every clause is a MEASURED fact, as ``_killed_leg_note``'s are: which leg
    (its module, when given, and its slot), which test each dead worker had
    in flight (that it was running, not a verdict on it), that the remaining
    tests never ran, and that the tally is partial.  It deliberately does NOT
    quote the tally, and deliberately does not take a duration — the
    wall-clock time of a truncated run measures nothing anyone should act on.

    The note travels into the bench reason and the escalation title, so it
    names at most ``_MAX_NAMED_CRASHED_NODEIDS`` in-flight tests and counts
    the rest.

    Clauses are separated by ``'; '``: the note must stay one fragment, per
    ``SIGNAL_KILL_SUMMARY_MARKER``'s producer constraint.  Pinned by
    test_verify.py::TestWorkerDeathLegSummary.
    """
    in_flight = sorted({
        _without_fragment_separator(strip_xdist_group_suffix(nodeid)) for nodeid in crashed_nodeids
    })
    clauses = [f'{_leg_name(label, module)} {WORKER_DEATH_SUMMARY_MARKER}']
    if in_flight:
        named = in_flight[:_MAX_NAMED_CRASHED_NODEIDS]
        unnamed = len(in_flight) - len(named)
        more = f' (+{unnamed} more)' if unnamed else ''
        clauses.append('worker died running ' + ' and '.join(f"'{nodeid}'" for nodeid in named) + more)
    clauses += ['remaining tests never ran', 'tally is partial']
    return '; '.join(clauses)


class LegSlot(StrEnum):
    """Which of a module's three verify commands a leg ran."""

    TEST = 'test'
    LINT = 'lint'
    TYPE = 'type'


def _red_gate_category(slot: LegSlot) -> FailureCategory:
    match slot:
        case LegSlot.TEST:
            return FailureCategory.UNKNOWN_TEST_FAILURE
        case LegSlot.LINT:
            return FailureCategory.LINT_ERROR
        case LegSlot.TYPE:
            return FailureCategory.TYPE_ERROR
        case _:
            assert_never(slot)


def _require_launch_refusal_is_red(
    label: str, rc: int, timed_out: bool, cmd: str | None,
) -> None:
    if cmd is None or rc == 0 or timed_out:
        raise ValueError(
            f'leg {str(label)!r}: scope_launch_refused requires a red leg whose '
            'launch was attempted (cmd set, rc != 0, not timed out); '
            f'got cmd={cmd!r}, rc={rc}, timed_out={timed_out}'
        )


def classify_leg(
    slot: LegSlot, rc: int, output: str, timed_out: bool, cmd: str | None, *,
    event_channel: VerifyEventChannel | None = None,
    scope_launch_refused: bool = False,
) -> FailureCategory:
    """The ONE per-leg classifier. ``classify_failure`` answers what the tool's
    OUTPUT says (and the leg's *event_channel*, when present); this adds what
    only verify knows: the leg's slot, that verify interposed the shell, and
    that verify's scope launcher refused to start the command
    (*scope_launch_refused*, from ``ScopeLaunchRefused``). A refused leg is
    ENV_TRANSIENT before any output is read: the output is the launcher's, not
    the command's. Otherwise this rewrites only the UNKNOWN_TEST_FAILURE
    fall-through, so every more specific diagnosis survives.
    """
    if scope_launch_refused:
        _require_launch_refusal_is_red(slot, rc, timed_out, cmd)
        return FailureCategory.ENV_TRANSIENT
    tool = _tool_for_cmd(cmd)
    category = classify_failure(tool, rc, output, timed_out, event_channel=event_channel)
    if category != FailureCategory.UNKNOWN_TEST_FAILURE:
        return category
    if _leg_aborted_without_verdict(tool, rc, output):
        return FailureCategory.INFRA_ABORT
    return _red_gate_category(slot)


def _classify_failing_legs(
    legs: Iterable[tuple[LegSlot, int, str, bool, str | None, VerifyEventChannel | None, bool]],
) -> dict[LegSlot, FailureCategory]:
    """Each failing leg's own category, keyed by slot, in *legs* order.

    The TYPE leg alone takes a cross-leg refinement (task 6127): a type
    failure that the same run's passing pytest leg shows to be a partially
    provisioned venv is ENV_TRANSIENT, not TYPE_ERROR.
    """
    by_slot = {leg[0]: leg for leg in legs}
    _, test_rc, _, _, test_cmd, _, _ = by_slot[LegSlot.TEST]
    categories: dict[LegSlot, FailureCategory] = {}
    for slot, rc, output, timed_out, cmd, event_channel, scope_launch_refused in by_slot.values():
        if rc == 0:
            continue
        if (
            slot is LegSlot.TYPE
            and not scope_launch_refused
            and _type_leg_read_partially_provisioned_venv(
                rc, output, timed_out, cmd, test_rc=test_rc, test_cmd=test_cmd,
                event_channel=event_channel,
            )
        ):
            categories[slot] = FailureCategory.ENV_TRANSIENT
        else:
            categories[slot] = classify_leg(
                slot, rc, output, timed_out, cmd, event_channel=event_channel,
                scope_launch_refused=scope_launch_refused,
            )
    return categories


def _type_leg_read_partially_provisioned_venv(
    rc: int, out: str, timed_out: bool, cmd: str | None, *, test_rc: int, test_cmd: str | None,
    event_channel: VerifyEventChannel | None = None,
) -> bool:
    """True when task 6127's cross-leg refinement decides the TYPE leg.

    Only an UNKNOWN_TEST_FAILURE fall-through of ``classify_failure``
    qualifies, so every ``classify_failure`` guard and every specific per-tool
    category stays authoritative.  The output must show a partially
    provisioned venv that the same run's passing pytest leg corroborates
    (``verify_classify.py::is_partially_provisioned_venv_type_failure``).
    ``_classify_failing_legs`` and
    ``_warn_if_type_leg_read_partially_provisioned_venv`` both ask this one
    question, so the log never disagrees with the category.
    """
    category = classify_failure(
        _tool_for_cmd(cmd), rc, out, timed_out, event_channel=event_channel,
    )
    return category == FailureCategory.UNKNOWN_TEST_FAILURE and (
        is_partially_provisioned_venv_type_failure(
            out, test_tool=_tool_for_cmd(test_cmd), test_leg_passed=test_rc == 0,
        )
    )


def _warn_if_type_leg_read_partially_provisioned_venv(attempt: 'VerifyAttempt') -> None:
    type_leg, test_leg = attempt.type, attempt.test
    if not _type_leg_read_partially_provisioned_venv(
        type_leg.rc, type_leg.output, type_leg.timed_out, type_leg.cmd,
        test_rc=test_leg.rc, test_cmd=test_leg.cmd, event_channel=type_leg.event_channel,
    ):
        return
    logger.warning(
        'Verification type check failed with %d distinct unresolved top-level '
        'modules while the same run\'s pytest leg passed: pyright read a venv '
        'that was still being provisioned. This is an ENVIRONMENT fault, NOT a '
        'branch defect. Likely fix surface: verify_cold_preprovision_command '
        'is missing or failing on the verifying host. See task 6127.',
        len(unresolved_top_level_modules(type_leg.output)),
    )


def _summarize_checks(
    test_rc: int, test_out: str, test_timed_out: bool, test_cmd: str | None,
    lint_rc: int, lint_out: str, lint_timed_out: bool, lint_cmd: str | None,
    type_rc: int, type_out: str, type_timed_out: bool, type_cmd: str | None,
    *,
    test_duration: float | None = None,
    lint_duration: float | None = None,
    type_duration: float | None = None,
    leg_categories: Mapping[LegSlot, FailureCategory] | None = None,
    module: str | None = None,
) -> tuple[bool, str, str, str, list[str]]:
    """Classify the three checks into (passed, category, cause_hint, summary,
    failing_leg_categories).

    Shared by ``run_verification``'s primary post-loop classification and its
    bounded env-recovery retry (task 2048) so the failure-reclassification
    logic — worst-category selection via ``_worst_category`` plus cause-hint
    and summary-parts assembly — lives in exactly one place instead of being
    duplicated per call site.

    Each check's config command (``test_cmd``/``lint_cmd``/``type_cmd`` — the
    ungoverned, un-scoped command string, already in scope at both
    ``run_verification`` call sites) is resolved to a ``ToolKind`` via
    ``_tool_for_cmd`` and threaded into ``classify_failure`` (PRD task δ,
    Invariant C1): a tool-T pattern can only ever match tool-T output, so a
    cargo token embedded in pytest's own captured output (or vice versa) can
    no longer swallow the wrong check's failure line.

    Does NOT compute the ``timed_out`` bookkeeping flag (pure-timeout-retry
    eligibility / consistency) — that stays with the caller, which alone
    knows whether this is the first pass (loop-bounded by ``max_retries``) or
    the env-recovery retry, and overrides the returned ``summary`` with
    timeout-specific text when its own ``timed_out`` is True.

    CONTRACT (task 3173): **the summary may never assert a property the gate
    did not measure.**  ``parts`` used to be derived purely from ``rc != 0``,
    so a leg SIGKILLed before it could emit a single diagnostic was reported
    as "lint issues" — and ``merge_queue`` surfaced that verbatim as
    ``Post-merge verification failed: Failures: lint issues``, blaming the
    branch for a process it never got to influence (the measured incident;
    same defect shape as task 3110).  A leg whose rc is an EXTERNAL
    termination signal now contributes ``_killed_leg_note`` instead.
    Non-killed legs keep byte-identical wording, and the
    ``f'Failures: {...}'`` envelope is preserved so every existing consumer
    that prefix- or substring-matches on it stays green.

    CONTRACT, SECOND NO-VERDICT CAUSE (task 5082): a TEST leg whose pytest
    session was truncated by an xdist worker death contributes
    ``_worker_death_leg_note`` instead of the flat ``'tests failed'``
    verdict.  Same defect shape, different mechanism — the leg here was not
    killed; it ran and printed a plausible-looking tally that counts only the
    tests which had already finished before `triggershutdown()` abandoned the
    rest (esc-4176-6 measured ``1 failed, 728 passed, 1 skipped`` where a
    clean re-run of the identical command reported ``19622 passed, 17
    skipped``).  ``'tests failed'`` asserts a complete measured verdict that
    no such run produced — unless the truncated output still carries a
    failure the dead worker did not fabricate
    (``_first_surviving_failure_line``), in which case BOTH fragments are
    reported, as ``_worker_death_cause_hint`` reports both facts.  Gated on
    the test leg alone because the bailout marker is a pytest-xdist artefact:
    a lint or type leg carrying that text is quoting it, not exhibiting it.

    CONTRACT (task 3173 review amendment): the returned ``category`` and
    ``failing_leg_categories`` answer DIFFERENT questions and neither
    substitutes for the other.  ``category`` is the severity-ranked worst leg
    (``_worst_category``) — "how bad was this run", which the retry loop, the
    archive and the transient-infra hold consume.  ``failing_leg_categories``
    is what EACH failing leg actually decided, in test/lint/type order.
    ``merge_queue``'s per-land veto gate needs the second and must never infer
    it from the first: a rank-1 ``INFRA_KILL`` DOMINATES a co-occurring
    rank-11 ``TEST_FAILURE``, so a run whose test leg completed and blamed the
    branch reports ``category == 'infra_kill'``, and reading that single value
    as "this run produced no verdict" would discard the completed evidence.
    The list is empty on the passing short-circuit — no failing legs, which is
    not the same claim as "every failing leg was verdict-less".

    ``test_duration``/``lint_duration``/``type_duration`` are keyword-only and
    default to ``None``, so the twelve positional parameters are untouched and
    every pre-existing caller is byte-identical (see the design decision on
    not refactoring to take ``CheckRun`` objects).  Both production call sites
    pass ``attempt.<leg>.duration_secs``, which they already hold.

    ``leg_categories`` is ``VerifyAttempt.classify_failing_legs()`` over these
    same legs, for a caller that also reads one leg's category: classifying
    scans the leg's whole output, so ``run_verification`` classifies once and
    its env-recovery gate reads the test slot. Omitted, it is computed here.

    ``module`` is the verify's module prefix, named in each no-verdict note;
    ``None`` for a single-module caller.
    """
    passed = test_rc == 0 and lint_rc == 0 and type_rc == 0
    if passed:
        return True, 'passed', '', 'All checks passed', []

    legs = (
        (LegSlot.TEST, test_rc, test_out, test_timed_out, test_cmd, None, False),
        (LegSlot.LINT, lint_rc, lint_out, lint_timed_out, lint_cmd, None, False),
        (LegSlot.TYPE, type_rc, type_out, type_timed_out, type_cmd, None, False),
    )
    if leg_categories is None:
        leg_categories = _classify_failing_legs(legs)
    hints = (_extract_cause_hint(out) for _, rc, out, *_ in legs if rc != 0)
    cause_hint = ' | '.join(hint for hint in hints if hint)
    per_check_categories: list[str] = [*leg_categories.values()]
    category = _worst_category(per_check_categories) if per_check_categories else 'unknown_test_failure'

    parts = []
    for rc, out, label, tool_verdict, duration in (
        (test_rc, test_out, LegSlot.TEST, 'tests failed', test_duration),
        (lint_rc, lint_out, LegSlot.LINT, 'lint issues', lint_duration),
        (type_rc, type_out, LegSlot.TYPE, 'type errors', type_duration),
    ):
        if rc == 0:
            continue
        # An externally killed leg produced no verdict, so it gets a note
        # saying exactly that instead of a fabricated tool verdict. Crash
        # signals (SIGSEGV/SIGABRT/...) are NOT external kills — they are
        # genuine faults of the code under test and keep today's wording.
        #
        # ORDER IS LOAD-BEARING (task 5082): the external kill is checked
        # FIRST because it is the STRONGER no-verdict claim — no diagnostics
        # at all, versus a session that ran and printed a partial tally. A
        # killed leg's captured output can itself carry a bailout marker, and
        # task 3173's wording for that case must not regress.
        if is_external_kill_rc(rc):
            parts.append(_killed_leg_note(label, rc, duration, module=module))
        elif label is LegSlot.TEST and _is_worker_death_truncated_session(out):
            if _first_surviving_failure_line(out) is not None:
                parts.append(tool_verdict)
            parts.append(_worker_death_leg_note(
                label, module=module, crashed_nodeids=_crash_attributed_nodeids(out),
            ))
        else:
            parts.append(tool_verdict)
    summary = f'Failures: {_SUMMARY_FRAGMENT_SEPARATOR.join(parts)}'
    return passed, category, cause_hint, summary, per_check_categories


def _build_summary_payload(
    runs: list[dict],
    category: str,
    cause_hint: str,
    *,
    role: Literal['merge', 'task', 'background'],
) -> dict:
    """Build the summary.json payload dict from a list of run dicts.

    Extracted from ``_persist_attempt_logs`` so both the task-path summary
    (written into ``<worktree>/.task/verify/``) and the merge-path summary
    (written directly to the durable archive) share an identical shape.

    Top-level rc/cmd/timed_out/started_at/duration_secs fields come from the
    run with the highest numeric rc (timed_out used as a tiebreaker).  This
    intentionally differs from the 'category' field, which uses _worst_category
    priority semantics.  The rationale: rc is the most unambiguous exit-code
    signal for the outermost process, while category conveys semantic severity
    across tools that may use different rc scales.  Downstream readers should
    treat top-level metadata as "the loudest raw exit code" and 'category' as
    "the highest-severity classification". ``label`` (task 5671) names which
    leg those fields describe, so a reader never has to assume it is the test
    leg.

    Each ``commands`` entry also carries ``segments`` (task 3338): the
    per-segment execution facts when that check ran as a SEGMENTED `&&` chain,
    ``None`` when it did not.  ``.get`` rather than ``[]`` because this helper
    also takes hand-built run dicts (the remote merge-verify path in
    ``verify_runner``), which predate the key.  Without it the entry rebuild
    below — an explicit key whitelist, not a passthrough — silently DROPPED
    the one structured record of which segments never ran, leaving those facts
    only as free text inside the aggregated ``output`` blob.

    ``load`` (task 3353) rides here on identical terms, ``.get`` included, and
    for the same reason: it is the host load the command ran under, and this
    payload is the artifact the budget census reads. A field missing from the
    whitelist would not FAIL — it would quietly produce a corpus with no load
    column, which is the defect above repeated on the deliverable whose entire
    purpose is that column.

    ``role`` (task 5671) is the verify role that produced the record, as
    structured data. The census used to infer it from a ``.worktrees/<lane>``
    path, and the archive has no such path, so every archived record was
    role-less. It is a required keyword so no writer can emit a record
    without it.

    ``carried_over`` (task 5624) marks a leg whose started_at/duration_secs
    come from the attempt's first pass, not this one; a reader computing
    attempt timing must exclude it, never difference or sum across it. It is
    read with ``.get`` like ``segments``, so a hand-built remote run reads
    None: not recorded.

    ``resources`` (task 6355) is the command's C4 record, which the budget
    census reads. ``None`` there means the leg was segmented (each executed
    segment carries its own record), or the run was hand-built by the remote
    path, which carries no record until PRD leaf 5 brings it back; ``.get``
    serves those hand-built runs.

    A NEGATIVE rc is not a quiet outcome — it is asyncio reporting that the
    process was terminated by signal ``-rc`` and never got to exit at all, so
    it is the LOUDEST possible outcome and sorts above every non-negative rc
    (task 3173).  Under the plain numeric ordering a -9 sorted below even a
    passing 0, so a killed leg co-occurring with a passing leg made this
    payload name the PASSING run — hiding the kill in the one artifact that
    survives for triage.  Ordering among non-negative rcs is unchanged.
    """
    active_runs = [r for r in runs if r.get('cmd') is not None]
    if active_runs:
        worst = max(active_runs, key=lambda r: (r['rc'] < 0, r['rc'], r['timed_out']))
    else:
        worst = {'label': None, 'rc': 0, 'timed_out': False, 'cmd': None,
                 'started_at': '', 'duration_secs': 0.0}

    return {
        'role': role,
        'category': category,
        'cause_hint': cause_hint,
        'label': worst['label'],
        'rc': worst['rc'],
        'timed_out': worst['timed_out'],
        'cmd': worst['cmd'],
        'started_at': worst['started_at'],
        'duration_secs': worst['duration_secs'],
        'carried_over': worst.get('carried_over'),
        'commands': [
            {
                'label': r['label'],
                'cmd': r['cmd'],
                'rc': r['rc'],
                'timed_out': r['timed_out'],
                'started_at': r['started_at'],
                'duration_secs': r['duration_secs'],
                'segments': r.get('segments'),
                'load': r.get('load'),
                'slot_wait_secs': r.get('slot_wait_secs'),
                'carried_over': r.get('carried_over'),
                'resources': r.get('resources'),
            }
            for r in active_runs
        ],
    }


def _make_infix(module_prefix: 'str | None') -> str:
    """Return the dot-prefixed filename infix for *module_prefix*, or '' if None.

    Sanitizes by replacing ``/`` and spaces with ``_``, mirroring
    :func:`_warm_marker_name`.

    Examples::

        _make_infix('src/my module') -> '.src_my_module'
        _make_infix(None)            -> ''
    """
    if module_prefix is None:
        return ''
    safe = module_prefix.replace('/', '_').replace(' ', '_')
    return f'.{safe}'


#: The root-relative directory a merge-role verify writes its junit reports into.
MERGE_JUNIT_DIR = '.df-verify-junit'


def _prepare_junit_report_path(
    worktree: Path, module_prefix: 'str | None', *, group: 'str | None' = None,
) -> 'Path | None':
    """Build the merge-verify junit report path under *worktree*, or None.

    Returns the absolute ``<worktree>/.df-verify-junit/report{infix}.xml`` path
    (creating ONLY the ``.df-verify-junit`` child dir) for a live worktree, or
    None WITHOUT creating anything when the worktree is gone or unwritable.
    A *group* adds a second infix, so a caller's own report never shares the
    merge verify's prefix-keyed one.

    Shape-2 husk guard (task 2922): a late merge-role verify writer can fire
    AFTER its worktree was torn down. The previous inline
    ``mkdir(parents=True, exist_ok=True)`` would re-create the entire
    torn-down ``<worktree>`` path as an empty husk that the merge-worktree
    ledger audit then flags as an unregistered ``_merge-*`` directory. Two
    guards prevent that: an explicit :meth:`~pathlib.Path.is_dir` check
    returns None without touching the filesystem, and ``mkdir(exist_ok=True)``
    (NOTE: no ``parents=True``) so a missing worktree ancestor raises
    ``FileNotFoundError`` — a subclass of ``OSError`` — routed to the same
    None return (the already-tolerated B3 "no junit collected" late-write
    degrade).

    Reuses :func:`_make_infix` for the per-module sanitized filename infix
    (``pkg/sub`` -> ``.pkg_sub``) so a per-module fan-out never collides.

    Computes and creates only — clearing a stale report belongs to
    :func:`_clear_junit_report`, at the write.  The DIRECTORY is resolved
    rather than the file, so the returned path is absolute (module commands
    ``cd``, so a relative ``--junitxml`` would land in the wrong place) while
    its final component stays unresolved: a symlink there must be unlinked as
    a link, not followed to its target.
    """
    if not worktree.is_dir():
        return None
    junit_dir = worktree / MERGE_JUNIT_DIR
    try:
        junit_dir.mkdir(exist_ok=True)
        report = junit_dir.resolve() / f'report{_make_infix(module_prefix)}{_make_infix(group)}.xml'
    except OSError:
        return None
    return report


def _task_junit_report_path(
    worktree: Path,
    attempt_id: int,
    module_prefix: 'str | None',
    *,
    segment_label: 'str | None' = None,
) -> 'Path | None':
    """Build a task-path junit report path under the gitignored ``.task/verify/``.

    The ONE owner of that filename:
    ``attempt-{N}[.{safe_prefix}].test[.{segment_label}].junit.xml``, the
    attempt-log naming beside it, so per-module fan-out and per-segment runs
    never share a path. ``.task/verify/`` rather than ``.df-verify-junit/``
    because the latter is not gitignored and would be an untracked dir in a
    live task tree.

    Absolute with an unresolved final component, as
    :func:`_prepare_junit_report_path` returns. ``None`` without creating
    anything when ``.task/`` is absent (review checkpoints, merge worktrees),
    and ``None`` when the directory cannot be created.
    """
    task_dir = worktree / '.task'
    if not task_dir.is_dir():
        return None
    verify_dir = task_dir / 'verify'
    segment = f'.{segment_label}' if segment_label is not None else ''
    try:
        verify_dir.mkdir(exist_ok=True)
        return verify_dir.resolve() / (
            f'attempt-{attempt_id}{_make_infix(module_prefix)}.test{segment}.junit.xml'
        )
    except OSError:
        return None


@dataclass(frozen=True)
class _JunitReportPlan:
    """Which junit report a verify's test leg writes, and what it is FOR.

    The one place that is decided: the injection, segment, parse and archive
    sites all read ``kind`` rather than re-deriving it (task 5671).

    - ``'attributing'``: a merge verify at full breadth. One leg-level report,
      parsed into ``VerifyResult.failing_test_ids`` and archived. Never
      written per segment (task 3478).
    - A caller-named report is ``'attributing'`` at the caller's path, whatever
      the role and breadth.
    - ``'cost'``: a task verify naming its attempt and task. Never parsed for
      failure attribution, so task-path attribution is unchanged; read only for
      cost (the verify cache's junit counts, a runner's case timings).
      Archived when the verify has an archive destination, and listed on
      ``VerifyResult.junit_reports`` either way. A segmented leg writes one
      per segment instead, at :meth:`segment_path`.
    - ``None``: no report, because nothing would consume it.

    ``leg_path`` is set exactly when ``kind`` is: a report directory that
    cannot be prepared makes the plan "no report".
    """

    kind: Literal['attributing', 'cost'] | None
    leg_path: 'Path | None'
    worktree: Path
    attempt_id: 'int | None'
    module_prefix: 'str | None'

    def __post_init__(self) -> None:
        if (self.kind is None) != (self.leg_path is None):
            raise ValueError(f'junit plan kind {self.kind!r} with leg_path {self.leg_path!r}')
        if self.kind == 'cost' and self.attempt_id is None:
            raise ValueError('a cost-record junit plan needs an attempt_id to name its reports')

    @classmethod
    def for_leg(
        cls,
        worktree: Path,
        module_prefix: 'str | None',
        *,
        role: str,
        merge_breadth_full: bool,
        attempt_id: 'int | None',
        task_id: 'str | None',
        report: 'Path | None' = None,
    ) -> '_JunitReportPlan':
        kind: Literal['attributing', 'cost'] | None = None
        leg_path: Path | None = None
        if report is not None:
            kind = 'attributing'
            leg_path = report
        elif role == 'merge' and merge_breadth_full:
            kind = 'attributing'
            # Shape-2 husk guard (task 2922): None, rather than re-creating a
            # torn-down worktree as an empty husk for a late writer.
            leg_path = _prepare_junit_report_path(worktree, module_prefix)
        elif role == 'task' and attempt_id is not None and task_id is not None:
            kind = 'cost'
            leg_path = _task_junit_report_path(worktree, attempt_id, module_prefix)
        return cls(
            kind=kind if leg_path is not None else None,
            leg_path=leg_path,
            worktree=worktree,
            attempt_id=attempt_id,
            module_prefix=module_prefix,
        )

    def segment_path(self, segment_label: str) -> 'Path | None':
        """One segment's own report path for a cost record, else ``None``."""
        if self.kind != 'cost':
            return None
        assert self.attempt_id is not None  # __post_init__ requires it for 'cost'
        return _task_junit_report_path(
            self.worktree, self.attempt_id, self.module_prefix,
            segment_label=segment_label,
        )

    def reports_to_archive(
        self, segments: 'list[dict] | None',
    ) -> 'list[tuple[Path, str | None]]':
        """``(report, segment_label)`` for each report this leg's run owns.

        Unsegmented, the one leg report. Segmented, each segment that ran: a
        not_run segment cleared nothing, so its path may still hold a
        predecessor pass's report, which is not this run's cost.
        """
        if self.leg_path is None:
            return []
        if segments is None:
            return [(self.leg_path, None)]
        owned: list[tuple[Path, str | None]] = []
        for segment in segments:
            report = self.segment_path(segment['label'])
            if report is not None and segment['status'] != 'not_run':
                owned.append((report, segment['label']))
        return owned


COLLECTION_MAP_SUFFIX = '.tests.json'


def collection_map_path(report: Path) -> Path:
    """The defect-test collection map beside a junit *report*: its full file name plus ``.tests.json``.

    The orchestrator's single home of the map's name, for a live junit
    (``r.xml.tests.json``) and an archived one
    (``attempt-1.pkg.junit-<stamp>.xml.gz.tests.json``) alike. The plugin
    ``shared/src/shared/_pytest_inject/_df_defect_plugin.py`` holds the
    writer's own copy, because it can import nothing; their agreement is
    proven end to end in ``orchestrator/tests/test_verify_defect_injection.py``.
    """
    return report.with_name(report.name + COLLECTION_MAP_SUFFIX)


def _clear_junit_report(junit_path: Path) -> None:
    """Remove any report, and its collection map, left at *junit_path* by an earlier pytest invocation.

    Belongs immediately before each test-leg run that injects ``--junitxml``,
    NOT where the path is computed: pytest is invoked 1..N times inside one
    ``run_verification`` (the pure-timeout retry loop, and the env-recovery
    re-run, which fires regardless of ``max_retries`` and so is live on the
    merge lane where every caller passes 0).  A pass killed before pytest
    started would otherwise inherit its predecessor's report — read back as
    THIS run's failing test ids and archived as THIS run's cost.

    Siting it at the write also means a leg with no test command clears
    nothing, so a type-only gate cannot delete a report it could never write.

    The sibling collection map goes with it, so a run that writes no map (mode
    off, or a crash) never leaves a predecessor's map beside a fresh junit, to
    be archived as this run's.
    """
    for path in (junit_path, collection_map_path(junit_path)):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning('_clear_junit_report: could not remove %s: %s', path, exc)


def _write_run_log(
    target_dir: Path,
    attempt_id: int,
    infix: str,
    run: dict,
    *,
    ts_suffix: str = '',
    skip_if_exists: bool = False,
    caller: str = '_write_run_log',
) -> 'Path | None':
    """Write a single run's output to a log file; return the path or None on error.

    Filename: ``attempt-{attempt_id}{infix}.{run['label']}{ts_suffix}.log``

    Parameters
    ----------
    target_dir:
        Directory to write into (must already exist).
    attempt_id:
        Attempt counter embedded in the filename stem.
    infix:
        Module-prefix infix (including leading ``.``), or ``''``.  Build via
        :func:`_make_infix`.
    run:
        Run dict with at least ``label`` (str) and optionally ``output`` (str).
    ts_suffix:
        Timestamp suffix to append before ``.log`` (e.g. ``'-20260615T120000_000000Z'``).
        Empty string on the task path (no timestamp); non-empty on the merge path.
    skip_if_exists:
        When True and the target path already exists, return the path without
        rewriting.  Used on the task path where ``_run_cmd`` may have already
        streamed output there.
    caller:
        Name embedded in warning log messages for attribution.

    Returns ``None`` on OSError (logged at warning level).
    """
    log_path = target_dir / f'attempt-{attempt_id}{infix}.{run["label"]}{ts_suffix}.log'
    if skip_if_exists and log_path.exists():
        return log_path
    try:
        log_path.write_text(run.get('output', ''), encoding='utf-8')
        return log_path
    except OSError as exc:
        logger.warning('%s: could not write %s: %s', caller, log_path, exc)
        return None


def _persist_attempt_logs(
    worktree: Path,
    attempt_id: int,
    runs: list[dict],
    summary_record: dict,
    *,
    module_prefix: 'str | None' = None,
) -> list[Path]:
    """Write per-command outputs and a summary JSON to ``<worktree>/.task/verify/``.

    Each *run* dict must have:
        ``label``        — "test", "lint", or "type"
        ``cmd``          — shell command string or ``None`` (skipped check)
        ``rc``           — return code (int)
        ``output``       — combined stdout+stderr (str)
        ``timed_out``    — bool
        ``started_at``   — ISO timestamp string
        ``duration_secs``— elapsed seconds (float)

    No-op (returns ``[]``) when ``(worktree / '.task')`` is absent — review-
    checkpoint and merge-queue paths lack ``.task/`` and must not be created.

    When *module_prefix* is provided it is sanitized (``/`` and spaces →
    ``_``, mirroring :func:`_warm_marker_name`) and inserted as a middle infix:
    ``attempt-{N}.{safe_prefix}.{label}.log`` and
    ``attempt-{N}.{safe_prefix}.summary.json``.  This prevents last-writer-wins
    clobber when ``run_scoped_verification`` gathers multiple concurrent
    :func:`run_verification` calls for different sub-projects into the same
    worktree + attempt_id.

    When *module_prefix* is ``None`` the filenames remain
    ``attempt-{N}.{label}.log`` / ``attempt-{N}.summary.json`` so the single-
    module path is byte-identical to the pre-prefix behaviour.

    Writes:
    - ``attempt-{N}[.{safe_prefix}].{label}.log`` for every run where ``cmd is not None``
    - ``attempt-{N}[.{safe_prefix}].summary.json`` holding *summary_record*, the
      ``_build_summary_payload`` record the caller built once and also hands
      to ``_archive_attempt_summary``, so the two copies are one record.

    Returns the list of log paths actually written (summary.json excluded
    so callers can pass the list straight to ``_archive_attempt_log``).
    """
    task_dir = worktree / '.task'
    if not task_dir.is_dir():
        return []

    verify_dir = task_dir / 'verify'
    try:
        verify_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning('_persist_attempt_logs: could not create %s: %s', verify_dir, exc)
        return []

    infix = _make_infix(module_prefix)
    written: list[Path] = []

    # Write per-command log files.  When the file already exists on disk it
    # was streamed there by ``_run_cmd`` (Change 2 — streaming variant): skip
    # rewriting to avoid clobbering streamed-but-truncated output on a kill,
    # but still record the path so summary.json and downstream archival see it.
    for run in runs:
        if run.get('cmd') is None:
            continue
        # No ts_suffix on the task path; skip_if_exists handles streamed files.
        path = _write_run_log(
            verify_dir, attempt_id, infix, run,
            skip_if_exists=True, caller='_persist_attempt_logs',
        )
        if path is not None:
            written.append(path)

    _write_json_artifact(
        verify_dir / f'attempt-{attempt_id}{infix}.summary.json',
        summary_record, '_persist_attempt_logs',
    )

    return written


def _archive_attempt_log(
    worktree_log_paths: list[Path],
    archive_root: 'Path | None',
    task_id: str,
    attempt_id: int,
    category: str,
    *,
    stamp: str,
    infra_reclassified: bool = False,
) -> list[Path]:
    """Copy worktree logs to the durable archive when ``category`` warrants it.

    Archive target: ``<archive_root>/<task_id>/<worktree log stem>-<stamp>.log``,
    e.g. ``attempt-{N}[.{safe_prefix}].test-<stamp>.log``.  *stamp* is the
    attempt's ``_archive_stamp()``, shared with its archived summary so a
    reader joins a run's logs to its summary by stamp.

    Early-returns ``[]`` when:
    - ``archive_root`` is ``None``
    - ``_should_archive_category(category)`` is ``False`` and the attempt is
      not *infra_reclassified*

    An *infra_reclassified* attempt archives whatever its category, because
    like every infra-transient row it heads for a bounded retry ending in a
    human hold (``verify_categories.py::_assert_infra_transient_rows_archive``).

    All filesystem errors are caught, logged, and swallowed (best-effort).

    .. note::
        ``_prune_archive`` is intentionally NOT called here.  The caller
        (``run_scoped_verification``) calls it exactly once after all modules
        have been gathered, preventing concurrent per-module prune walks from
        racing on the same ``archive_root`` directory tree.
    """
    if archive_root is None:
        return []
    if not (infra_reclassified or _should_archive_category(category)):
        return []

    target_dir = archive_root / task_id
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning('_archive_attempt_log: could not create %s: %s', target_dir, exc)
        return []

    archived: list[Path] = []
    for src in worktree_log_paths:
        src = Path(src)
        # Preserve the source stem to avoid collisions when multiple log files
        # share the same suffix (e.g. attempt-1.test.log and attempt-1.lint.log
        # would both resolve to attempt-1-TS.log without the stem).
        dest = target_dir / f'{src.stem}-{stamp}{src.suffix}'
        try:
            shutil.copy2(src, dest)
            archived.append(dest)
        except OSError as exc:
            logger.warning('_archive_attempt_log: could not copy %s → %s: %s', src, dest, exc)

    return archived


def _archive_stamp() -> str:
    """The microsecond UTC stamp every durable archive filename is keyed by.

    Microsecond rather than second precision so back-to-back retries for one
    task never overwrite each other; still lexicographically sortable.
    """
    return datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')


def _archive_attempt_id(attempt_id: 'int | None') -> int:
    """The attempt number a durable archive filename is stemmed with.

    Merge verifies carry no ``attempt_id`` at all
    (``verify_runner.LocalRunner.run_merge_verify`` passes none), so every
    archive writer must agree on one fallback — otherwise a run's plan, logs
    and junit stop sharing a stem and cannot be joined.

    Tests ``is not None`` rather than truthiness so a real attempt 0 stems at
    ``attempt-0``, matching the worktree copy beside it.
    """
    return attempt_id if attempt_id is not None else 1


def _archive_junit_report(
    junit_path: Path,
    archive_root: 'Path | None',
    task_id: 'str | None',
    attempt_id: int,
    *,
    module_prefix: 'str | None' = None,
    segment_label: 'str | None' = None,
) -> 'Path | None':
    """Gzip one leg's junit report into the durable archive, GREEN OR RED.

    Ungated on ``passed``: this is a COST record, and a red-only cost corpus
    describes a different population from the one being measured.  Gzipped
    because the greens are what make the volume bite against the shared
    oldest-first ``_DEFAULT_ARCHIVE_MAX_BYTES`` cap, which would otherwise
    start evicting the failure logs.  A missing report is normal — nothing
    injected ``--junitxml`` — so it returns ``None`` quietly; every other
    failure warns, because observability may not fail a verify.

    *segment_label* names one segment of a segmented task leg (task 5671),
    whose segments each write their own report; omitted, the name is the
    per-leg one.

    The cost and the attributing kinds both archive the report's collection
    map the same way: copied uncompressed to ``collection_map_path(dest)``, so
    a reader holding the archived junit's path (client-feed task 6972, the
    defect-test consumers) derives the map from it. No map, no copy; a failed
    copy warns and still returns the archived report.
    """
    dest: Path | None = None
    try:
        if archive_root is None or task_id is None or not junit_path.is_file():
            return None
        target_dir = archive_root / task_id
        target_dir.mkdir(parents=True, exist_ok=True)
        segment = f'.{segment_label}' if segment_label is not None else ''
        dest = target_dir / (
            f'attempt-{attempt_id}{_make_infix(module_prefix)}{segment}'
            f'.junit-{_archive_stamp()}.xml.gz'
        )
        # compresslevel 6, not gzip's default 9: 9 costs twice the wall-clock
        # for half a percent of size (measured on a 6MB report: 0.429s vs
        # 0.214s).
        with junit_path.open('rb') as report, gzip.open(dest, 'wb', 6) as archived:
            shutil.copyfileobj(report, archived)
    except Exception:  # observability may not fail a verify
        logger.warning(
            '_archive_junit_report: could not archive %s → %s',
            junit_path, dest, exc_info=True,
        )
        return None
    _archive_collection_map(collection_map_path(junit_path), collection_map_path(dest))
    return dest


def _archive_collection_map(live_map: Path, archived_map: Path) -> None:
    try:
        if live_map.is_file():
            shutil.copyfile(live_map, archived_map)
    except OSError as exc:  # observability may not fail a verify
        logger.warning(
            '_archive_junit_report: could not archive %s → %s: %s', live_map, archived_map, exc,
        )


def _write_json_artifact(path: Path, payload: dict, caller: str) -> 'Path | None':
    """Write *payload* to *path* as indented UTF-8 JSON, or warn and return None."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8',
        )
    except (OSError, TypeError, ValueError) as exc:
        logger.warning('%s: could not write %s: %s', caller, path, exc)
        return None
    return path


def _persist_verify_plan(
    plan_dict: 'dict | None',
    worktree: Path,
    *,
    attempt_id: 'int | None',
    task_id: 'str | None',
    archive_root: 'Path | None',
) -> None:
    """Persist the derived verify plan as an attempt artefact, green or red.

    ``PlannedRun.reason`` — why a leg ran full-suite rather than file-scoped —
    otherwise reaches only the ``Verify plan:`` log line.  The archive copy is
    written directly rather than copied, because merge worktrees have
    ``.task/`` scrubbed and there is no worktree file to copy.  Call it where
    the plan is DECIDED, before the legs run, so a killed leg still leaves its
    scope decision behind.

    Only the WORKTREE copy needs a real ``attempt_id``, because that is what
    distinguishes one attempt's file from the next within a living worktree.
    The archive copy is stamped and so cannot collide, and gating it on
    ``attempt_id`` too would have silently skipped the entire MERGE lane —
    the one this artefact exists for — which carries no attempt id.
    """
    if plan_dict is None:
        return
    if attempt_id is not None and (worktree / '.task').is_dir():
        _write_json_artifact(
            worktree / '.task' / 'verify' / f'attempt-{attempt_id}.plan.json',
            plan_dict, '_persist_verify_plan',
        )
    if archive_root is not None and task_id is not None:
        _write_json_artifact(
            archive_root / task_id / (
                f'attempt-{_archive_attempt_id(attempt_id)}'
                f'.plan-{_archive_stamp()}.json'
            ),
            plan_dict, '_persist_verify_plan',
        )


def _archive_attempt_summary(
    summary_record: dict,
    archive_root: 'Path | None',
    task_id: str,
    attempt_id: int,
    *,
    module_prefix: 'str | None',
    stamp: str,
) -> 'Path | None':
    """Write one attempt's summary, green or red, directly into the durable archive.

    Ungated on category and on ``passed``: the summary is the record of why an
    attempt passed, failed or ran a narrower scope, and it is small.  *stamp*
    keeps a re-run of the same attempt and prefix from overwriting the earlier
    record.  The name is the one ``scripts/verify_budget_census.py::ARCHIVE_GLOB``
    selects.  The task path hands this and ``_persist_attempt_logs`` the same
    *summary_record*, so while the worktree lives the census counts the two
    copies as one record (``scripts/verify_budget_census.py::load_records``).
    """
    if archive_root is None:
        return None
    return _write_json_artifact(
        archive_root / task_id / (
            f'attempt-{attempt_id}{_make_infix(module_prefix)}.summary-{stamp}.json'
        ),
        summary_record,
        '_archive_attempt_summary',
    )


def archive_verify_logs(
    runs: list[dict],
    archive_root: 'Path | None',
    task_id: str,
    attempt_id: int,
    category: str,
    cause_hint: str,
    *,
    module_prefix: 'str | None' = None,
    role: Literal['merge', 'task'],
) -> list[Path]:
    """Write a verify's run outputs + summary DIRECTLY to the durable archive.

    ``role`` is stamped into the summary: 'merge' from the local merge lane
    and ``verify_runner.RemoteRunner.run_merge_verify``, 'task' from
    ``verify_runner.RemoteRunner.run_task_verify``.

    Unlike ``_archive_attempt_log`` (which copies files from the worktree's
    ``.task/verify/``), this function writes directly to
    ``<archive_root>/<task_id>/`` because no caller has worktree log files
    to copy from: merge worktrees have ``.task/`` scrubbed by design
    (git_ops.py), and a remote verify's streams arrive over ssh with no
    worktree copy on this host.

    Differences from the task-path helpers:
    - **No deny-list check, for either role**.  On the merge path there is
      no debugger loop; every failure reaches a human.  A remote task
      verify does have one, but ``plans/remote-task-leg-verify-prd.md``
      §4.3 archives its streams on every red: this archive is their only
      copy on this host, and the result's ``archive_log_paths`` point at it.
      ``infra_timeout`` and ``test_failure`` (the exact categories that
      distinguish timeout-vs-real-failure) are archived unconditionally.
    - **Direct-to-archive**: bypasses ``.task/verify/``; the archive is the
      only persistence target that survives merge_wt cleanup.

    Filename convention mirrors ``_archive_attempt_log``:
        ``attempt-{N}[.{safe_prefix}].{label}-{utc_ts}.log``
    The summary is written by ``_archive_attempt_summary``, the single owner
    of its archived name, with the same ``utc_ts`` so a run's logs join it.

    Returns the list of paths actually written (both .log and .json).
    Returns ``[]`` when ``archive_root`` is ``None``.
    All filesystem errors are caught, logged, and swallowed (best-effort).
    """
    if archive_root is None:
        return []

    target_dir = archive_root / task_id
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning('archive_verify_logs: could not create %s: %s', target_dir, exc)
        return []

    infix = _make_infix(module_prefix)
    utc_ts = _archive_stamp()
    ts_suffix = f'-{utc_ts}'
    archived: list[Path] = []

    # Write per-command log files directly to the archive.
    for run in runs:
        if run.get('cmd') is None:
            continue
        path = _write_run_log(
            target_dir, attempt_id, infix, run,
            ts_suffix=ts_suffix, caller='archive_verify_logs',
        )
        if path is not None:
            archived.append(path)

    summary_path = _archive_attempt_summary(
        _build_summary_payload(runs, category, cause_hint, role=role),
        archive_root, task_id, attempt_id,
        module_prefix=module_prefix, stamp=utc_ts,
    )
    if summary_path is not None:
        archived.append(summary_path)

    return archived


_DEFAULT_ARCHIVE_MAX_AGE_DAYS = 30
_DEFAULT_ARCHIVE_MAX_BYTES = 500 * 1024 * 1024
# Process-local throttle: at most one rglob walk per process per 30 min.
# Cross-process redundancy is accepted as a cost-only trade-off; see task 1102.
# Thread-safety: _maybe_prune_archive has no awaits, so concurrent async coroutines
# cannot interleave the check + update. This is NOT safe for multi-threaded callers
# (e.g. asyncio.to_thread) without a threading.Lock — add one if that ever changes.
_PRUNE_THROTTLE_SECS: float = 1800  # 30 minutes
_LAST_PRUNE_AT: float | None = None
# Module-level reference capture for test injection: patch `verify._monotonic`
# instead of `verify.time.monotonic` (which would mutate the stdlib globally).
_monotonic = time.monotonic


def _prune_archive(
    archive_root: Path,
    max_age_days: int = _DEFAULT_ARCHIVE_MAX_AGE_DAYS,
    max_total_bytes: int = _DEFAULT_ARCHIVE_MAX_BYTES,
) -> None:
    """Enforce age + size retention on ``archive_root``.

    Two-pass strategy:
    1. Delete files older than ``max_age_days`` (by mtime).
    2. If aggregate size still exceeds ``max_total_bytes``, delete oldest-first
       until under cap.

    Best-effort: per-file errors are logged and swallowed. Outer FS errors (e.g.
    archive_root.exists() or rglob walk) may raise OSError — callers wishing to
    ignore those should wrap the call (see _maybe_prune_archive).
    """
    if not archive_root.exists():
        return

    # module-level `import time` is sufficient; no local import needed.
    now = time.time()
    cutoff = now - max_age_days * 86_400

    # Single rglob walk — collect all archivable files once, avoiding a second
    # directory scan for the size-cap pass.  These suffixes are the ones
    # counted and pruned; anything else in the tree (chronic_flake's
    # flaky-ledger.jsonl) is deliberately neither.
    _PRUNE_SUFFIXES = frozenset(('.log', '.json', '.gz'))
    all_entries: list[tuple[Path, float, int]] = []
    for path in archive_root.rglob('*'):
        if path.suffix not in _PRUNE_SUFFIXES:
            continue
        try:
            st = path.stat()
            if not path.is_file():
                continue
            all_entries.append((path, st.st_mtime, st.st_size))
        except OSError:
            continue

    # Pass 1: age-based deletion; collect survivors for the size-cap pass.
    survivors: list[tuple[Path, float, int]] = []
    for path, mtime, size in all_entries:
        if mtime < cutoff:
            try:
                path.unlink()
            except OSError as exc:
                logger.warning('_prune_archive: could not delete %s: %s', path, exc)
        else:
            survivors.append((path, mtime, size))

    # Pass 2: size cap on survivors (no second rglob needed).
    total = sum(sz for _, _, sz in survivors)
    if total > max_total_bytes:
        # Sort oldest-first.
        survivors.sort(key=lambda t: t[1])
        for path, _mtime, size in survivors:
            if total <= max_total_bytes:
                break
            try:
                path.unlink()
                total -= size
            except OSError as exc:
                logger.warning('_prune_archive: could not delete %s: %s', path, exc)


def _maybe_prune_archive(archive_root: Path | None) -> bool:
    """Thin wrapper around ``_prune_archive`` with None-guard and time throttle.

    Returns True if ``_prune_archive`` was invoked, False otherwise.

    - ``archive_root=None`` short-circuits immediately without updating the
      throttle timestamp (preserves semantics: None means no archival/pruning).
    - First call in a process always fires (``_LAST_PRUNE_AT is None``).
    - Subsequent calls within ``_PRUNE_THROTTLE_SECS`` are skipped.
    - After the window elapses, the next call fires and slides the window forward.
    - If ``_prune_archive`` raises OSError (e.g. ``archive_root.exists()`` or
      ``rglob`` fails on a permission-broken FS), the error is logged at warning
      level and ``_LAST_PRUNE_AT`` still advances — preventing the same exception
      from being raised on every subsequent verification call within the throttle
      window.  Non-OSError exceptions still propagate.
    """
    global _LAST_PRUNE_AT
    if archive_root is None:
        return False
    now = _monotonic()
    if _LAST_PRUNE_AT is not None and now - _LAST_PRUNE_AT < _PRUNE_THROTTLE_SECS:
        logger.debug(
            'skipping prune: %.0fs since last (throttle %ds)',
            now - _LAST_PRUNE_AT,
            _PRUNE_THROTTLE_SECS,
        )
        return False
    try:
        _prune_archive(archive_root)
    except OSError as exc:
        # Deliberate OSError-only scope: _prune_archive uses path.unlink() (not
        # shutil.rmtree), so shutil.Error cannot arise.  PermissionError /
        # FileNotFoundError are OSError subclasses on Python ≥ 3.3.  Programming
        # bugs (RuntimeError, AttributeError, etc.) still propagate uncaught.
        logger.warning(
            '_maybe_prune_archive: prune raised %s; advancing throttle to suppress retry storm',
            exc,
        )
    _LAST_PRUNE_AT = now
    return True


async def _derive_task_files_from_git(
    worktree: Path, config: OrchestratorConfig,
) -> list[str] | None:
    """Derive task file list from ``git diff main...HEAD`` in the worktree.

    Returns ``None`` when:
    - the worktree is on main (no diff to derive)
    - ``git diff`` fails for any reason
    - no files changed
    """
    from orchestrator.git_ops import _run
    try:
        rc, main_sha, _ = await _run(
            ['git', 'rev-parse', '--verify', config.git.main_branch],
            cwd=worktree,
        )
        if rc != 0:
            return None
        rc, head_sha, _ = await _run(
            ['git', 'rev-parse', 'HEAD'], cwd=worktree,
        )
        if rc != 0 or head_sha == main_sha:
            return None
        rc, output, _ = await _run(
            ['git', 'diff', '--name-only',
             f'{config.git.main_branch}...HEAD'],
            cwd=worktree,
        )
        if rc != 0:
            return None
        files = [f for f in output.strip().splitlines() if f.strip()]
        if files:
            logger.info('Derived %d task files from git diff', len(files))
            return files
    except Exception:
        logger.debug(
            'Failed to derive task files from git diff', exc_info=True,
        )
    return None


def _apply_cargo_scope(
    mc: ModuleConfig,
    task_files: list[str],
    project_root: Path,
    scope_cargo_enabled: bool,
) -> ModuleConfig:
    """Return *mc* with cargo ``--workspace`` rewritten to touched crates.

    Guard conditions — returns *mc* unchanged when any fail:
    - ``scope_cargo_enabled`` is False, or ``mc.scope_cargo`` is explicitly False
    - *task_files* is empty
    - *task_files* contains no ``.rs`` files (no Rust source touched)
    - any non-``.rs`` file has an extension outside the safe config/data whitelist
      (``.toml``, ``.yaml``, ``.yml``, ``.json``, ``.md``) AND its basename is not
      in the filename allowlist (``Cargo.lock``, ``rust-toolchain``); this prevents under-protecting
      the non-Rust side of polyglot tasks with chained commands such as
      ``cargo test --workspace && uv run pytest``
    - the workspace has no discoverable crates
    - ``files_to_crates`` returns ``None`` (a file lives outside all crates)
    - the rewritten commands are byte-identical to the originals
    """
    if not scope_cargo_enabled:
        return mc
    if mc.scope_cargo is False:
        return mc
    if not task_files:
        return mc
    # Filter to .rs files for crate mapping — only Rust files determine which
    # crates need testing.
    rs_files = [f for f in task_files if f.endswith('.rs')]
    if not rs_files:
        return mc
    # Polyglot guard: if any non-.rs file has an extension outside the safe
    # config/data whitelist, bail to --workspace.  This protects chained
    # non-Rust commands (e.g. ``cargo test --workspace && uv run pytest``)
    # from being silently skipped when only some crates are scoped.
    non_rs = [f for f in task_files if not f.endswith('.rs')]
    for f in non_rs:
        p = Path(f)
        if (
            p.suffix.lower() not in _CARGO_SCOPE_SAFE_NON_RS_EXTS
            and p.name not in _CARGO_SCOPE_SAFE_NON_RS_NAMES
        ):
            return mc

    crates_map = discover_workspace_crates(project_root)
    if not crates_map:
        return mc
    matched = files_to_crates(rs_files, crates_map)
    if not matched:
        return mc

    new_test = _cargo_scope_str(mc.test_command, matched)
    new_lint = _cargo_scope_str(mc.lint_command, matched)
    new_type = _cargo_scope_str(mc.type_check_command, matched)

    if (new_test, new_lint, new_type) == (
        mc.test_command, mc.lint_command, mc.type_check_command,
    ):
        return mc  # nothing to rewrite — original didn't contain --workspace

    for label, old, new in (
        ('test', mc.test_command, new_test),
        ('lint', mc.lint_command, new_lint),
        ('type', mc.type_check_command, new_type),
    ):
        if old != new:
            logger.info('cargo scope (%s): %r -> %r', label, old, new)

    return replace(
        mc, test_command=new_test, lint_command=new_lint, type_check_command=new_type,
    )


def _trivial_pass(reason: str) -> 'VerifyResult':
    """Build a VerifyResult that represents 'verify trivially passed'.

    Forward-reference string annotation: ``VerifyResult`` is defined further
    down in this module (no ``from __future__ import annotations`` here).
    """
    return VerifyResult(
        passed=True,
        summary=reason,
        test_output='',
        lint_output='',
        type_output='',
        timed_out=False,
        cause_hint='',
        trivial=True,
        units=(),
    )


def _replay_hint(replayed: Iterable[tuple[str, Entry | Candidate]]) -> str:
    """Name each replayed unit's entry and evidence event (I1)."""
    return '; '.join(
        f'replayed {unit_id} from entry {entry.entry_id} (evidence event {entry.evidence_event_id})'
        for unit_id, entry in replayed
    )


def _cache_hit_result(replay: ReplayPlan, replayed: Iterable[tuple[str, Entry | Candidate]]) -> 'VerifyResult':
    """The verdict of units that replay recorded greens: a pass that ran nothing, never readable as a run (I1)."""
    return VerifyResult(
        passed=True,
        summary='All checks passed',
        test_output='',
        lint_output='',
        type_output='',
        category=CACHE_HIT_CATEGORY,
        cause_hint=_replay_hint(replayed),
        units=(),
        cache_record=CacheRecord(role=replay.role, modes=replay.modes, legs=()),
    )


#: INV-1 (task 2883) loud-FAIL category — greppable and, crucially, carrying NO
#: parseable pytest node-ids, so the merge-flake suppression gate (which keys on
#: node-ids) can never suppress a no-evidence merge FAIL.
_MERGE_NO_EVIDENCE_CATEGORY = 'merge_no_evidence'


def _trivial_pass_reason(existing_files: list[str]) -> str:
    """INV-1 (task 2883) escalation reason for a no-source merge-gate resolution.

    Single source of truth so Site 1 (module_configs branch) and Site 2
    (no-module_configs branch) label the escalation IDENTICALLY:
    ``'empty_existing_files'`` when the changed set resolved to nothing on disk
    (e.g. an ENOENT-clobbered worktree, incident 83336a32) — distinguishing
    evidence-absence from a genuine ``'no_source_files'`` docs-only diff.
    (The global-tail backstop uses its own fixed ``'empty_command_set'`` reason.)
    """
    return 'empty_existing_files' if not existing_files else 'no_source_files'


def _merge_no_evidence_fail(reason: str) -> 'VerifyResult':
    """Build the INV-1 loud-FAIL VerifyResult for a merge gate that resolved to
    'nothing to run' with no full-gate command to escalate to (task 2883).

    Mirrors :func:`_trivial_pass`'s construction with the passed/trivial flags
    INVERTED: ``passed=False`` so the merge worker treats it as blocked,
    ``trivial=False`` so the task-2823 trivial-pass main-red gate never mistakes
    it for a config-only short-circuit, and a distinct
    ``category='merge_no_evidence'`` that carries no pytest node-ids so the
    merge-flake suppression gate cannot suppress it.  *reason* ∈
    {no_source_files, empty_existing_files, empty_command_set}.
    """
    summary = (
        f'Merge gate produced no evidence ({reason}): the adoptable merge '
        f'verdict resolved to "nothing to run" with no full-gate command — '
        f'failing loud per INV-1 rather than trivially passing.'
    )
    return VerifyResult(
        passed=False,
        summary=summary,
        test_output='',
        lint_output='',
        type_output=summary,
        timed_out=False,
        cause_hint=f'{_MERGE_NO_EVIDENCE_CATEGORY}:{reason}',
        category=_MERGE_NO_EVIDENCE_CATEGORY,
        trivial=False,
        units=(),
    )


def _no_tests_ran_fail(passed_result: 'VerifyResult', py_files: list[str]) -> 'VerifyResult':
    category = verify_fallback_floor.NO_TESTS_RAN_CATEGORY
    declared = ', '.join(py_files) or '(none)'
    return replace(
        passed_result,
        passed=False,
        trivial=False,
        failing_leg_categories=None,
        category=category,
        summary=f"No tests ran for the task's declared .py files ({declared}).",
        cause_hint=(
            f"{category}: the fallback verify derived no test from the task's declared "
            f'files ({declared}). Add or modify a test covering the change and declare '
            "it in the task's files (report_missing_plan_file)."
        ),
    )


def _no_tests_ran_verdict(
    result: 'VerifyResult',
    executed_fallback: ModuleConfig,
    config: OrchestratorConfig,
    files: list[str],
) -> 'VerifyResult':
    if not (result.passed and verify_fallback_floor.fallback_ran_no_tests(
        executed_fallback.test_command, config.test_command,
    )):
        return result
    py_files = [f for f in files if f.endswith('.py')]
    if config.verify_allow_no_tests_ran:
        logger.warning(
            'Fallback verify ran no tests for %s; passing because '
            'verify_allow_no_tests_ran is set',
            py_files,
        )
        return result
    logger.warning(
        'Fallback verify ran no tests for %s; failing as %s',
        py_files, verify_fallback_floor.NO_TESTS_RAN_CATEGORY,
    )
    return _no_tests_ran_fail(result, py_files)


async def _verify_pipeline_guard_requires_full_gate(
    worktree: Path,
    changed_files: list[str],
) -> bool:
    """Return True iff reify's verify-pipeline-guard.sh says the full gate is required.

    Shells out to ``<worktree>/scripts/verify-pipeline-guard.sh requires-full-gate
    <changed_files...>`` and returns ``True`` when the script exits 0 (conventional
    Unix predicate: exit 0 ⟹ condition is true ⟹ full gate is required).

    Fail-open contract — returns False for ANY of:
    - ``scripts/verify-pipeline-guard.sh`` absent in the worktree (backward-compat:
      dark-factory's own merges, pre-4626 reify, non-reify projects).
    - ``changed_files`` is empty.
    - Script exits non-zero (guard says fast-path is safe).
    - Script non-executable, spawn fails, WorktreeMissing, or any other exception
      (guard hiccup must never wedge the merge pipeline → log WARNING, return False).

    Mirrors GitOps._provision_reify_debug_port (the canonical cross-repo seam).
    """
    try:
        script = worktree / 'scripts' / 'verify-pipeline-guard.sh'
        if not script.exists() or not changed_files:
            return False
        from orchestrator.git_ops import _run  # noqa: PLC0415, I001 — lazy, mirrors verify_failure_is_preexisting_on_main
        rc, _out, _err = await _run(
            [str(script), 'requires-full-gate', *changed_files],
            cwd=worktree,
        )
        return rc == 0
    except Exception:
        logger.warning(
            '_verify_pipeline_guard_requires_full_gate: unexpected error for %s',
            worktree, exc_info=True,
        )
        return False


def _merge_config_only_diff_forces_full_gate(
    config: OrchestratorConfig,
    changed_files: list[str],
) -> bool:
    """Return True iff a config-only diff touches a manifest-relevant glob.

    The deterministic dark-factory-side manifest-drift backstop (task 2838),
    the local complement to the async remote
    ``_verify_pipeline_guard_requires_full_gate`` consult above.  A merge-role
    config-only (no .py/.rs) diff whose files match any configured glob forces
    the full per-subproject verify gate EVEN WHEN the reify
    verify-pipeline-guard.sh consult falls open — closing the fail-open
    residual that let a config-only diff CAS-advance a new manifest-drift RED
    onto main (incident deb-reify-964887, tasks 5247/5249).

    Pure and synchronous (no subprocess, no git), so it cannot wedge the merge
    pipeline and is trivially unit-testable.  Uses ``fnmatch.fnmatchcase`` —
    case-sensitive and OS-independent (unlike ``fnmatch.fnmatch``, which
    normalizes case per-OS); shell-glob ``*`` crosses ``/``, an intentional,
    safe over-approximation (over-forcing the full gate is the safe direction,
    under-forcing is the bug being closed).  The call sites pass the FULL
    changed set (``task_files``) — added, modified, AND deleted paths — a safe
    over-approximation of "adds files that shift the manifest": a modification
    to a classification/manifest file shifts it too, and so does a DELETION of
    a file the manifest enumerates (deleted paths are absent from the on-disk
    ``existing_files`` the reify consult receives, so matching ``task_files``
    here is what closes the deletion residual — reviewer amendment, task 2838).

    Empty globs (the default,
    ``config.git.merge_config_only_full_gate_globs``) short-circuit to False in
    O(1), leaving the config-only fast-path byte-identical for dark-factory's
    own merges and non-reify projects.
    """
    globs = config.git.merge_config_only_full_gate_globs
    if not globs:
        return False
    return any(
        fnmatch.fnmatchcase(f, g) for f in changed_files for g in globs
    )


async def narrow_merge_gate_decision(
    worktree: Path,
    config: OrchestratorConfig,
    *,
    base_sha: str,
    merge_sha: str,
) -> NarrowGateDecision:
    """THE merge-role narrow resolution for the merge *merge_sha* onto *base_sha*, checked out at *worktree*.

    The docs or comments gate when the real tree delta qualifies and its evidence is on disk;
    otherwise the full gate, with the miss that sent it there (docs/narrow-merge-gate.md). The
    2838 globs and reify's verify-pipeline-guard still force the full gate, through the helpers
    above. Never raises: a fault degrades to the full gate rather than stalling the merge lane.
    """
    if not config.narrow_merge_gate.enabled:
        return NarrowGateDecision.full(GateMiss(MissReason.DISABLED))
    try:
        return await _narrow_merge_gate_decision_body(worktree, config, base_sha, merge_sha)
    except Exception:
        logger.warning('narrow_merge_gate_decision: unexpected error for %s; full gate', worktree, exc_info=True)
        return NarrowGateDecision.full(GateMiss(MissReason.DECISION_FAULT))


async def _narrow_merge_gate_decision_body(
    worktree: Path, config: OrchestratorConfig, base_sha: str, merge_sha: str,
) -> NarrowGateDecision:
    if await narrow_gate_delta.read_head(worktree) != merge_sha:
        return NarrowGateDecision.full(GateMiss(MissReason.EVIDENCE_ABSENT))
    delta = await narrow_gate_delta.read_tree_delta(worktree, base_sha, merge_sha)
    if delta is None:
        return NarrowGateDecision.full(GateMiss(MissReason.DELTA_UNREADABLE))

    async def classify() -> GateClassification:
        return await narrow_gate_delta.classify_tree_delta(
            worktree, base_sha, merge_sha, config.narrow_merge_gate.docs_paths,
        )

    return await _narrow_gate_decision_over_delta(worktree, config, merge_sha, delta, classify)


async def rebase_docs_gate_decision(
    worktree: Path,
    config: OrchestratorConfig,
    *,
    verified_merge_sha: str,
    rebased_from: str,
    rebased_onto: str,
    merge_sha: str,
) -> NarrowGateDecision:
    """The docs gate for the rebased tree *merge_sha* at *worktree*, when its only difference from the verified tree is docs-class.

    DOCS only when both the intervening main delta (*rebased_from*..*rebased_onto*) and the
    realized delta (*verified_merge_sha*..*merge_sha*) are class A and the narrow gate's evidence
    checks hold; otherwise the full gate with the miss (docs/narrow-merge-gate.md, task 6661).
    Off, reading no git, unless both ``narrow_merge_gate.enabled`` and ``reverify_docs_delta`` are
    set. Never raises: a fault degrades to the full gate.
    """
    gate = config.narrow_merge_gate
    if not (gate.enabled and gate.reverify_docs_delta):
        return NarrowGateDecision.full(GateMiss(MissReason.DISABLED))
    try:
        return await _rebase_docs_gate_decision_body(
            worktree, config, verified_merge_sha, rebased_from, rebased_onto, merge_sha,
        )
    except Exception:
        logger.warning('rebase_docs_gate_decision: unexpected error for %s; full gate', worktree, exc_info=True)
        return NarrowGateDecision.full(GateMiss(MissReason.DECISION_FAULT))


async def _rebase_docs_gate_decision_body(
    worktree: Path, config: OrchestratorConfig,
    verified_merge_sha: str, rebased_from: str, rebased_onto: str, merge_sha: str,
) -> NarrowGateDecision:
    if await narrow_gate_delta.read_head(worktree) != merge_sha:
        return NarrowGateDecision.full(GateMiss(MissReason.EVIDENCE_ABSENT))
    intervening = await narrow_gate_delta.read_tree_delta(worktree, rebased_from, rebased_onto)
    realized = await narrow_gate_delta.read_tree_delta(worktree, verified_merge_sha, merge_sha)
    if intervening is None or realized is None:
        return NarrowGateDecision.full(GateMiss(MissReason.DELTA_UNREADABLE))
    intervening_paths = {change.path for change in intervening}
    delta = (*intervening, *(change for change in realized if change.path not in intervening_paths))
    # Pure and cheap, so it runs before the evidence scan: most moves of main are code, and miss here.
    classification = _classify_docs_deltas((intervening, realized), config.narrow_merge_gate.docs_paths)
    if classification.miss is not None:
        return NarrowGateDecision.full(classification.miss, tuple(change.path for change in delta))

    async def classified() -> GateClassification:
        return classification

    return await _narrow_gate_decision_over_delta(worktree, config, merge_sha, delta, classified)


def _classify_docs_deltas(deltas: Sequence[Sequence[ChangedPath]], docs_paths: Sequence[str]) -> GateClassification:
    """DOCS when ``classify_docs_change`` admits every one of *deltas*; otherwise the first one's miss."""
    for delta in deltas:
        classification = classify_docs_change(delta, docs_paths)
        if classification.miss is not None:
            return classification
    return GateClassification(MergeGateResolution.DOCS)


async def _narrow_gate_decision_over_delta(
    worktree: Path,
    config: OrchestratorConfig,
    merge_sha: str,
    delta: Sequence[ChangedPath],
    classify: Callable[[], Awaitable[GateClassification]],
) -> NarrowGateDecision:
    """The narrow decision for *delta* landing as *merge_sha*: evidence first, then *classify*, then the command set."""
    tree_paths = await narrow_gate_delta.list_tree_paths(worktree, merge_sha)
    if tree_paths is None:
        return NarrowGateDecision.full(GateMiss(MissReason.DELTA_UNREADABLE))
    changed = tuple(change.path for change in delta)
    if not delta:
        return NarrowGateDecision.full(GateMiss(MissReason.EMPTY_DELTA))
    modules = list(config.module_configs_or_empty.values())
    lister = narrow_gate_plan.module_test_lister(tree_paths, [mc.prefix for mc in modules])
    miss = await _narrow_gate_evidence_miss(worktree, config, delta, [t for mc in modules for t in lister(mc.prefix)])
    if miss is not None:
        return NarrowGateDecision.full(miss, changed)
    classification = await classify()
    if classification.miss is not None:
        return NarrowGateDecision.full(classification.miss, changed)
    # The guard-family scan reads and parses thousands of test files: keep it off the event loop (INV-8).
    plan = await asyncio.to_thread(
        narrow_gate_plan.narrow_gate_plan,
        classification.resolution, changed, modules,
        list_pkg_tests=lister, worktree_reader=_worktree_reader(worktree, cache={}),
    )
    if plan is None:
        return NarrowGateDecision.full(GateMiss(MissReason.EMPTY_COMMAND_SET), changed)
    return NarrowGateDecision(classification, plan, changed)


async def _narrow_gate_evidence_miss(
    worktree: Path,
    config: OrchestratorConfig,
    delta: Sequence[ChangedPath],
    module_tests: Sequence[str],
) -> GateMiss | None:
    """The miss when *worktree*'s disk cannot vouch for the delta, or a full-gate backstop fires.

    Every present changed path and every registered module's test file must be on disk: a
    clobbered worktree (incident 83336a32) would otherwise shrink what the narrow gate runs.
    """
    present = [change.path for change in delta if change.status != 'D']
    absent = await asyncio.to_thread(_first_absent_file, worktree, (*present, *sorted(module_tests)))
    if absent is not None:
        return GateMiss(MissReason.EVIDENCE_ABSENT, absent)
    if _merge_config_only_diff_forces_full_gate(config, [change.path for change in delta]):
        return GateMiss(MissReason.FORCED_FULL_GATE)
    if await _verify_pipeline_guard_requires_full_gate(worktree, present):
        return GateMiss(MissReason.FORCED_FULL_GATE)
    return None


def _first_absent_file(worktree: Path, paths: Sequence[str]) -> str | None:
    """The first of *paths* that is not a file under *worktree*; thousands of stats, so callers run it off the event loop (INV-8)."""
    return next((path for path in paths if not (worktree / path).is_file()), None)


def _single_subproject_prefix(files: list[str], worktree: Path | None) -> str | None:
    """Return the sole top-level subproject directory shared by *files*, else ``None``.

    A "subproject" is a top-level directory of *worktree* that carries its own
    ``pyproject.toml`` — the same ``(worktree / prefix / 'pyproject.toml').exists()``
    check ``workflow._sync_worktree_venvs`` already uses to decide which task
    modules need their own ``uv sync``.  This distinguishes a real subproject
    (e.g. ``cockpit/``) from a bare repo-root directory like ``tests/`` or
    ``src/`` that has no ``pyproject.toml`` of its own.

    Returns ``None`` when *worktree* is ``None``, *files* is empty, any file
    lives at the repo root (no top-level directory to attribute it to — a
    mixed root+subproject diff must not collapse to the subproject alone and
    silently drop the root-level file from test scoping), the files span more
    than one top-level directory, or the sole top-level directory lacks its
    own ``pyproject.toml``.
    """
    if worktree is None or not files:
        return None
    if any('/' not in f for f in files):
        return None
    components = {f.split('/', 1)[0] for f in files}
    if len(components) != 1:
        return None
    (prefix,) = components
    return prefix if (worktree / prefix / 'pyproject.toml').is_file() else None


def _root_plus_single_subproject_prefix(files: list[str], worktree: Path | None) -> str | None:
    """Return the sole subproject prefix when *files* mix root-owning file(s) with it, else ``None``.

    Complements :func:`_single_subproject_prefix`, whose "any mixed
    root+subproject diff → None" contract is deliberately pinned (used by the
    pure-subproject fallback branch, which must not collapse a mixed diff to
    the subproject alone). This helper instead detects the distinct "root
    file(s) + exactly one real subproject" shape.

    Each file is classified as either root-owning — a bare repo-root file (no
    ``/``), or a file under a top-level directory that has no ``pyproject.toml``
    of its own (e.g. ``tests/``) — or as belonging to a real subproject: a
    top-level directory that DOES carry its own ``pyproject.toml`` (same
    ``(worktree / prefix / 'pyproject.toml').is_file()`` discriminator as
    :func:`_single_subproject_prefix`).

    Returns the subproject's prefix only when at least one root-owning file
    AND exactly one distinct subproject are both present in *files*.  Returns
    ``None`` when *worktree* is ``None``, *files* is empty, no root-owning
    file is present (pure subproject diff — :func:`_single_subproject_prefix`
    already handles that case), no subproject is touched (pure root diff), or
    more than one distinct subproject is touched (ambiguous — which
    subproject would TEST be scoped to?).
    """
    if worktree is None or not files:
        return None
    subprojects: set[str] = set()
    has_root = False
    for f in files:
        if '/' not in f:
            has_root = True
            continue
        top = f.split('/', 1)[0]
        if (worktree / top / 'pyproject.toml').is_file():
            subprojects.add(top)
        else:
            has_root = True
    if has_root and len(subprojects) == 1:
        (prefix,) = subprojects
        return prefix
    return None


def _select_subproject_pytest_targets(files: list[str], prefix: str) -> list[str]:
    """Return pytest targets, relative to *prefix*, for a subproject-scoped fallback TEST command.

    Shared by :func:`_build_fallback_config`'s pure-subproject and mixed
    root+subproject branches (task 2368 amendment — previously each branch
    duplicated this selection logic inline): *files* is the list of touched
    ``.py`` files that all live under top-level subproject directory
    *prefix* (the pure-sub branch passes all of ``py_files``, guaranteed
    single-prefix by :func:`_single_subproject_prefix`'s contract; the mixed
    branch passes the subset already filtered to ``mixed_sub``).

    Selects conftest parent-dirs plus collectable tests outside them when a
    conftest is touched, else the collectable tests themselves, else no
    targets at all — logging a task-1852 warning when an orphaned test-data
    module has no anchor to derive a directory target from. Each selected
    target is then mapped to a path relative to *prefix*: a target that sits
    directly at the subproject root (e.g. ``'cockpit/conftest.py'``) maps to
    ``'.'`` rather than being left as ``prefix`` itself, so the resulting
    command is ``cd cockpit && uv run pytest .``, not the invalid ``pytest
    cockpit`` (which pytest would resolve against cwd ``cockpit`` as the
    nonexistent ``cockpit/cockpit``).

    Returns an empty list when there is nothing to target (e.g. *files* is
    source-only) — callers treat that as "no subproject test segment".
    """
    has_conftest = any(_is_conftest(f) for f in files)
    collectable_tests = [f for f in files if _is_collectable_test_file(f)]
    has_test_data = any(
        _is_test_file(f) and not _is_collectable_test_file(f) for f in files
    )
    if has_conftest:
        conftest_dirs = sorted({
            f.rsplit('/', 1)[0] if '/' in f else '.'
            for f in files
            if _is_conftest(f)
        })
        if '.' not in conftest_dirs:
            outside = [
                t for t in collectable_tests
                if not any(t.startswith(d + '/') for d in conftest_dirs)
            ]
        else:
            outside = []
        targets = conftest_dirs + outside
    elif collectable_tests:
        targets = collectable_tests
    else:
        targets = []
        if has_test_data:
            # No collectable tests and no conftest to anchor a directory
            # target, so this data-module change ships unvalidated.  Warn
            # rather than silently skipping (amendment to task 2344).
            _data_files = [
                f for f in files
                if _is_test_file(f) and not _is_collectable_test_file(f)
            ]
            logger.warning(
                '_build_fallback_config: test-tree data module(s) %s skipped '
                '— no tests will run for this change; configure a non-default '
                'test_command to validate data-module changes (task 1852)',
                _data_files,
            )
    return [
        '.' if t == prefix else (t[len(prefix) + 1:] if t.startswith(prefix + '/') else t)
        for t in targets
    ]


def _config_test_extras(cmd: str | None) -> list[str]:
    """Extract every ``--extra <name>`` / ``--extra=<name>`` flag from *cmd*, in order.

    Carries a project's canonical ``config.test_command`` extras into the
    fallback-synthesized ``uv run pytest`` command (task 2641; the TEST-path
    twin of the task-2355 TYPE/LINT cold-verify dev-dep fix) so a cold merge
    worktree syncs the project's dev-group deps before pytest is spawned.

    Scope (review follow-up, task 2641): only ``--extra``/``--extra=`` is
    recognized. Other uv dependency-selection flags — ``--group``/
    ``--group=``, ``--all-extras``, ``--all-groups``, ``--dev``/``--no-dev``
    — are intentionally NOT extracted; a project that selects its test deps
    via one of those instead of ``--extra`` will still hit the cold-verify
    "Failed to spawn" race this helper fixes for ``--extra``-based projects.
    Broadening coverage to those flags is a follow-up, not handled here.

    Returns ``[]`` when *cmd* is ``None``, carries no ``--extra`` flags, or
    fails to tokenize (unbalanced quotes — mirrors :func:`parse_config_command`'s
    ``shlex.split`` + ``except ValueError`` guard).
    """
    if cmd is None:
        return []
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        return []
    extras: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == '--extra' and i + 1 < len(tokens):
            extras.extend(['--extra', tokens[i + 1]])
            i += 2
            continue
        if token.startswith('--extra='):
            extras.extend(['--extra', token.split('=', 1)[1]])
        i += 1
    return extras


def _build_fallback_config(
    task_files: list[str],
    config: OrchestratorConfig | None = None,
    worktree: Path | None = None,
    content_cache: dict[str, str | None] | None = None,
) -> ModuleConfig | None:
    """Build a synthetic ModuleConfig from *task_files* when no module configs match.

    Filters to ``.py`` files, classifies into source vs test, and builds
    targeted commands.  When *config* provides non-default commands (e.g.
    ``uv run --extra dev --extra web pytest``), those are used directly so
    that tools not installed globally can still be reached.

    For ``lint_command`` and ``type_check_command``, :func:`_scope_to_keyword`
    narrows the configured command to the touched files when the standard tool
    keyword appears (e.g. ``ruff check`` in ``uv run ruff check``), and
    returns the command unchanged when it doesn't (e.g. ``true`` or
    ``mypy``-based type checking).  For ``test_command``: when *worktree* is
    given and every touched file lives under a single top-level directory
    that is itself a real subproject (its own ``pyproject.toml`` — see
    :func:`_single_subproject_prefix`), the test command is scoped to run
    from *inside* that subproject alone.  This prevents a fleet-wide
    configured ``test_command`` (e.g. ``cd shared && uv run pytest tests/ &&
    cd ../escalation && ...``) from dragging every OTHER subproject's suite —
    and its unrelated red-main state — into this task's verify (regression
    guard for esc-2293-13 / task 2293).  Otherwise, the configured command is
    used as-is when it differs from the bare ``pytest`` default so that
    complex flag sequences like ``-m 'not slow' --ignore=tests/e2e`` are not
    mangled by :func:`_scope_to_keyword`'s prefix-then-parse approach.
    Where no test target is derivable here, the caller's fallback test floor
    (``orchestrator/src/orchestrator/verify_fallback_floor.py::apply_fallback_test_floor``)
    may replace the returned ``test_command`` with the configured one whole;
    see docs/fallback-test-floor.md.

    *content_cache*, when given, is threaded into the structural-file content
    read (see :func:`_worktree_reader`) so a file already read through the
    SAME dict is not read from disk again (task γ amendment). Mirrors
    ``scope_module_config``'s identical parameter for interface symmetry;
    ``run_scoped_verification``'s fallback branch currently leaves this
    unwired (does not pass a cache shared with ``derive_verify_plan``'s
    reader) — see the "NOTE (task γ amendment)" comment at that call site for
    why. A direct caller can still pass its own dict to dedupe repeat calls.

    Returns ``None`` when no ``.py`` files are found.
    """
    py_files = [f for f in task_files if f.endswith('.py')]
    if not py_files:
        return None

    # conftest.py cannot be passed directly to pytest (pytest >= 9 exits 1 with
    # "no tests ran").  The fallback path has no mc.test_command to reuse, so
    # we target the *parent directory* of each conftest instead — that directory
    # contains every test the conftest can affect.  A root-level conftest (no
    # parent) maps to '.' so we never produce 'pytest conftest.py'.  Sorted
    # deduped set gives deterministic output.
    has_conftest = any(_is_conftest(f) for f in py_files)
    # Narrow: only test_*.py / *_test.py that pytest will actually collect.
    # A data module under tests/ (e.g. tests/some_data.py) satisfies
    # _is_test_file but NOT _is_collectable_test_file — passing it to pytest
    # produces rc=5 ("no tests ran") → RED.  Task 1852 fixes at scoping layer.
    collectable_tests = [f for f in py_files if _is_collectable_test_file(f)]
    # has_test_data: in-tree but not collectable (and not conftest).
    # In _build_fallback_config there is no owning module suite to fall back to,
    # so we only propagate has_test_data to the non-default configured command
    # branch (where a real suite exists).  In the bare-pytest branch a lone data
    # module yields test_cmd = None — targeting its parent dir risks rc=5 if
    # that dir holds only fixtures/data with zero tests.
    has_test_data = any(
        _is_test_file(f) and not _is_collectable_test_file(f) for f in py_files
    )

    # Lint and type commands: use configured commands when *config* is provided.
    # _scope_to_keyword narrows to the touched files when the standard tool
    # keyword appears in the command (folding in any leading `cd <subproject>
    # &&`, since the fallback runs from the worktree root and a module-cd
    # would misresolve the root-relative file path just scoped in), and
    # returns the command unchanged when it doesn't. _reproject_str then
    # reprojects a bare ``uv run <tool>`` into a tool-bearing member uv
    # context (task 2036): the depless workspace-root project cannot spawn
    # ruff/pyright.
    if config is not None:
        lint_scoped = _scope_to_keyword(config.lint_command, 'ruff check', py_files)
        lint_cmd = _reproject_str(lint_scoped, _FALLBACK_UV_PROJECT)
        type_scoped = _scope_to_keyword(config.type_check_command, 'pyright', py_files)
        type_cmd = _reproject_str(type_scoped, _FALLBACK_UV_PROJECT)
    else:
        lint_scoped = lint_cmd = 'ruff check ' + ' '.join(py_files)
        type_scoped = type_cmd = 'pyright ' + ' '.join(py_files)

    # Structural widening (D2, task γ): a Protocol/TypedDict-defining .py file
    # needs the FULL unscoped type-check command — file-scoped pyright cannot
    # verify cross-file Protocol/TypedDict conformance.  Mirrors
    # scope_module_config's has_structural block; this is the gap
    # _build_fallback_config used to lack entirely (it never inspected file
    # content at all) prior to task γ.  Overrides type_scoped/type_cmd
    # in-place so every branch below (pure-subproject, mixed-subproject,
    # non-default-configured, bare-default) inherits the widening uniformly,
    # matching how has_structural applies module-wide in scope_module_config.
    has_structural = False
    structural_trigger: str | None = None
    _type_check_command_raw = config.type_check_command if config is not None else 'pyright'
    if worktree is not None and _type_check_command_raw:
        _read = _worktree_reader(worktree, cache=content_cache)
        for f in py_files:
            content = _read(f)
            if content is not None and _is_structural_python_file(f, content):
                has_structural = True
                structural_trigger = f
                break
    if has_structural:
        logger.info(
            'pyright unscoped (fallback): structural file %s in diff', structural_trigger,
        )
        type_scoped = _type_check_command_raw
        type_cmd = (
            _reproject_str(type_scoped, _FALLBACK_UV_PROJECT) if config is not None else type_scoped
        )

    # Subproject-scoped TEST command (task 2344): when every touched file
    # lives under a single top-level directory that is itself a real
    # subproject (its own pyproject.toml in *worktree*), scope TEST to that
    # subproject alone rather than falling through to config.test_command's
    # fleet-wide chain verbatim below.  lint_cmd/type_cmd above are already
    # scoped to the touched files, so only test_command needs this treatment.
    sub = _single_subproject_prefix(py_files, worktree)
    if sub is not None:
        # Target selection (conftest parent-dirs + outside collectable tests,
        # else collectable tests, else none) is shared with the mixed-sub
        # branch below via _select_subproject_pytest_targets (task 2368
        # amendment: previously duplicated inline in both branches, plus a
        # third near-copy in the bare-pytest branch further below, which is
        # left untouched since it also covers the worktree=None case that
        # has no `prefix` to make relative).
        rel_targets = _select_subproject_pytest_targets(py_files, sub)
        # Cold-verify dev-dep sync (task 2641): carry any --extra flags from
        # the project's canonical test_command into the synthesized command
        # so a cold merge worktree's `uv run` syncs the project's dev-group
        # extra before spawning pytest (TEST-path twin of the task-2355
        # TYPE/LINT fix below). extras is [] for a no-extra config, so the
        # output is byte-identical to before this change.
        #
        # Assumption (review follow-up, task 2641): extras are spliced into
        # *sub*'s own uv context without checking that *sub*'s own
        # pyproject.toml actually declares them. If config.test_command's
        # extra is declared elsewhere (e.g. the repo root or another
        # subproject) but not in *sub*, `uv run --extra <name>` hard-fails
        # with "Extra `<name>` is not defined" — turning a passing change
        # RED instead of silently dropping the flag. This mirrors the
        # identical, pre-existing assumption in the task-2355 LINT/TYPE fix
        # just below (`_scope_fallback_tool_to_subproject` leaves a verbatim
        # `--extra` clause untouched with no subproject-declaration check
        # either), so it is not a new gap introduced here — see
        # TestBuildFallbackConfigSubprojectScoped
        # .test_extras_carried_verbatim_even_when_undefined_in_touched_subproject.
        extras = _config_test_extras(config.test_command if config is not None else None)
        test_cmd = (
            'cd ' + sub + ' && uv run ' + ' '.join([*extras, 'pytest', *rel_targets])
            if rel_targets else None
        )
        # Cold-verify dev-dep race (task 2355): rescope TYPE/LINT into *sub*'s
        # own uv context so `uv run --project <sub>` syncs its dev-group deps
        # (e.g. hypothesis) before the tool runs, rather than racing the
        # concurrently-run TEST command's `uv run` sync on a cold shared
        # .venv (esc-2293-20).
        type_cmd = _scope_fallback_tool_to_subproject(type_scoped, 'pyright', sub)
        lint_cmd = _scope_fallback_tool_to_subproject(lint_scoped, 'ruff check', sub)
        return ModuleConfig(
            prefix=sub,
            lint_command=lint_cmd,
            type_check_command=type_cmd,
            test_command=test_cmd,
        )

    # Mixed root+single-subproject TEST scoping (task 2368): `sub` above is
    # None whenever the diff mixes root-owning file(s) (a bare repo-root
    # file, or a file under a top-level dir with no pyproject.toml of its
    # own, e.g. tests/) with a subproject — `_single_subproject_prefix`
    # deliberately disqualifies ANY mixed diff.  Without this branch, such a
    # diff falls through to the config-verbatim branch below and runs the
    # entire fleet-wide chain (~7400 unrelated tests; esc-2293-13/-26/-27
    # misattributed flakes).  `_root_plus_single_subproject_prefix` detects
    # the specific "root file(s) + exactly one real subproject" shape;
    # when it fires, TEST is scoped to that subproject's own tests plus the
    # root-owning `tests/scripts/` suite — the two suites that actually
    # cover the diff — rather than the fleet fanout.  lint_cmd/type_cmd are
    # NOT rescoped into the subproject's narrow uv context here (unlike the
    # pure-sub branch above): a mixed diff includes root files that don't
    # belong to that narrow env, so lint/type keep the broad file-scoped +
    # reprojected commands already computed above.
    mixed_sub = _root_plus_single_subproject_prefix(py_files, worktree)
    if mixed_sub is not None:
        # Target selection restricted to sub_files (files under `mixed_sub`)
        # so a root-level conftest/test file doesn't leak into the
        # subproject-scoped target selection — it's covered by
        # _ROOT_OWNING_TEST_COMMAND instead. Shares its selection logic with
        # the pure-sub branch above via _select_subproject_pytest_targets
        # (task 2368 amendment — this was a third near-verbatim inline copy).
        sub_files = [f for f in py_files if f.startswith(mixed_sub + '/')]
        mixed_rel_targets = _select_subproject_pytest_targets(sub_files, mixed_sub)
        # Intentional coverage trade-off (task 2368; mirrors the pure-sub
        # branch's task-2344 precedent of test_command=None for a
        # source-only subproject diff): when the touched subproject's
        # portion of a mixed diff is source-only, mixed_rel_targets is empty
        # and TEST scopes to _ROOT_OWNING_TEST_COMMAND alone — the touched
        # subproject's own suite does NOT run to validate the source change.
        # This narrows gating versus the old fleet-chain-verbatim fallback
        # (which ran the subproject's whole suite, at the cost of dragging
        # in ~7400 unrelated tests). Scoping precision was chosen over
        # broader gating for the same reason the pure-sub branch made this
        # trade-off; revisit if source-only subproject regressions start
        # slipping through to merge.
        # Cold-verify dev-dep sync (task 2641): same twin-bug fix as the
        # pure-subproject branch above — carry test_command's --extra flags
        # into the touched subproject's own pytest segment only.
        # _ROOT_OWNING_TEST_COMMAND is a separate, dark_factory-specific
        # command and is left untouched. Same undeclared-extra assumption as
        # the pure-subproject branch above applies here too (see the
        # "Assumption (review follow-up, task 2641)" comment there).
        mixed_extras = _config_test_extras(config.test_command if config is not None else None)
        test_cmd = (
            'cd ' + mixed_sub + ' && uv run ' + ' '.join([*mixed_extras, 'pytest', *mixed_rel_targets])
            + ' && cd .. && ' + _ROOT_OWNING_TEST_COMMAND
            if mixed_rel_targets else _ROOT_OWNING_TEST_COMMAND
        )
        # Robustness (task 2368 amendment): _ROOT_OWNING_TEST_COMMAND only
        # runs tests/scripts/, but the root-owning files of a mixed diff can
        # include a collectable test file elsewhere (e.g. a touched
        # tests/e2e/test_x.py) that will then silently never run — unlike
        # the sub_has_test_data path above, this gap emitted no warning.
        # Surface it so a real, uncovered root-level test file isn't silent.
        root_files = [f for f in py_files if not f.startswith(mixed_sub + '/')]
        uncovered_root_tests = [
            f for f in root_files
            if _is_collectable_test_file(f) and not f.startswith('tests/scripts/')
        ]
        if uncovered_root_tests:
            logger.warning(
                '_build_fallback_config: root-owning test file(s) %s will not run '
                '— _ROOT_OWNING_TEST_COMMAND only covers tests/scripts/ (task 2368)',
                uncovered_root_tests,
            )
        return ModuleConfig(
            prefix=mixed_sub,
            lint_command=lint_cmd,
            type_check_command=type_cmd,
            test_command=test_cmd,
        )

    # Test command: when a non-default configured command exists (e.g.
    # `uv run --extra dev --extra web pytest -m 'not slow' --ignore=tests/e2e`),
    # use it as-is to avoid mangling multi-token flags.  The configured command
    # already encodes which extras, markers, and ignores are required.
    # has_test_data is included here: a data module (e.g. σ-allowlist) consumed
    # by real tests warrants running the full suite when a real suite exists —
    # the configured test_command has real tests, so rc≠5 (task 1852).
    if config is not None and config.test_command != 'pytest':
        test_cmd: str | None = config.test_command if (collectable_tests or has_conftest or has_test_data) else None
        return ModuleConfig(
            prefix=verify_plan.FALLBACK_PREFIX,
            lint_command=lint_cmd,
            type_check_command=type_cmd,
            test_command=test_cmd,
        )

    if has_conftest:
        conftest_dirs = sorted({
            f.rsplit('/', 1)[0] if '/' in f else '.'
            for f in py_files
            if _is_conftest(f)
        })
        # Also include test files that live *outside* every conftest directory.
        # e.g. ['a/conftest.py', 'b/test_x.py'] → 'pytest a b/test_x.py' so
        # tests in b/ are not silently skipped.  A root-level conftest ('.')
        # shadows everything, so in that case no files are "outside".
        #
        # `collectable_tests` always contains file paths (e.g. 'a/sub/test_x.py'),
        # never bare directory paths — _is_collectable_test_file gates on filename
        # prefixes/suffixes, none of which match a directory entry.  That
        # guarantees `t.startswith(d + '/')` reliably means "t is inside
        # directory d" without false positives from a sibling like 'ab/'.
        if '.' not in conftest_dirs:
            outside = [
                t for t in collectable_tests
                if not any(t.startswith(d + '/') for d in conftest_dirs)
            ]
        else:
            outside = []
        targets = conftest_dirs + outside
        test_cmd = 'pytest ' + ' '.join(targets)
    elif collectable_tests:
        # Only collectable (test_*.py / *_test.py) files are targeted.
        # A lone data module under tests/ yields test_cmd = None (no rc=5).
        test_cmd = 'pytest ' + ' '.join(collectable_tests)
    else:
        test_cmd = None
        if has_test_data:
            # A test-tree data module (e.g. tests/some_data.py) is being skipped:
            # no collectable tests present and no configured suite to fall back
            # to.  The skip avoids a false-RED rc=5, but this change ships
            # UNVALIDATED.  Configure a non-default test_command for this project
            # so data-module changes are validated by a real suite (task 1852).
            _data_files = [
                f for f in py_files
                if _is_test_file(f) and not _is_collectable_test_file(f)
            ]
            logger.warning(
                '_build_fallback_config: test-tree data module(s) %s skipped '
                '— no tests will run for this change; configure a non-default '
                'test_command to validate data-module changes (task 1852)',
                _data_files,
            )

    return ModuleConfig(
        prefix=verify_plan.FALLBACK_PREFIX,
        lint_command=lint_cmd,
        type_check_command=type_cmd,
        test_command=test_cmd,
    )


@dataclass
class CheckRun:
    """The execution outcome of a single check (test/lint/type).

    Introduced (task 2133) to collapse ``run_verification``'s 15 parallel
    per-check scalar locals (``{test,lint,type}_{rc,out,timed_out,
    started_at,duration}``) into one object per check, and — paired with
    :class:`VerifyAttempt` — to compute the pure-timeout-consistency formula
    in exactly one place instead of two hand-duplicated copies.
    """

    label: str
    cmd: 'str | None'
    rc: int
    output: str
    timed_out: bool
    started_at: 'str | None'
    duration_secs: float
    # Per-segment execution facts when this check ran as a SEGMENTED `&&`
    # chain (task 3338 / esc-3062-2); ``None`` when it did not. LAST field so
    # every pre-3338 positional construction site stays valid. A plain
    # JSON-native ``list[dict]`` rather than a nested dataclass, for the same
    # reason the rest of this schema is flat: ``to_dict()``'s output is written
    # straight into JSON, so anything needing its own serialisation step is a
    # second place for the shape to drift. ``[]`` would mean "segmented but
    # with no segments" — an impossible state ``split_and_chain_segments``'
    # fewer-than-2 refusal already prevents.
    segments: 'list[dict] | None' = None
    # The host load this check ran under (task 3353, ruling D17); ``None``
    # when it ran no command. LAST field so every pre-3353 positional
    # construction site stays valid — the same rule ``segments`` above
    # documents, and the reason the two are adjacent.
    #
    # THE SHAPE, stated once and only here:
    #     {'start': {cpu_some10, cpu_some60, runqueue_ratio, loadavg1},
    #      'end':   {cpu_some10, cpu_some60, runqueue_ratio, loadavg1},
    #      'xdist': {n_flag, auto_num_workers}}
    # ``start``/``end`` are ``_load_sample()`` records taken around the
    # command's own execution, and ``xdist`` is ``_xdist_workers()``. A null
    # INSIDE those records means "not knowable", never "zero" — see
    # ``_load_sample``, which owns that convention.
    #
    # A plain JSON-native dict rather than a nested dataclass, for the same
    # reason the rest of this schema is flat: ``to_dict()``'s output is
    # written straight into JSON, so anything needing its own serialisation
    # step is a second place for the shape to drift.
    load: 'dict | None' = None
    # Seconds this check spent acquiring its admission slot (task 5671), the
    # queueing half of its wall time that ``duration_secs`` and ``load``
    # deliberately exclude. ``None`` when it competed for no slot (admission
    # off, a lint/type leg, or an ungated role such as merge), never 0.0.
    # LAST field, for the rule ``segments`` and ``load`` state above.
    slot_wait_secs: 'float | None' = None
    # The admitted leg this check's slot wait ended in (task 5628). ``None``
    # when it competed for no slot, on the terms ``slot_wait_secs`` states.
    # LAST field, as above.
    admission: 'AdmissionLeg | None' = None
    # This leg invocation's parsed REIFY_VERIFY_EVENT_LOG (task 6856); None =
    # no command ran. LAST field, as above, and kept out of ``to_dict``.
    event_channel: 'VerifyEventChannel | None' = None
    # True when this leg was not re-run in the attempt holding it, so its
    # result, started_at and duration_secs are that attempt's first pass's
    # (the env-recovery retry, task 5624). LAST field, as above.
    carried_over: bool = False
    # True when verify's scope launcher refused to start this leg's command
    # (task 7339). LAST field, as above, and kept out of ``to_dict``.
    scope_launch_refused: bool = False
    # C4 (task 6355): shape and states at verify_command_resources.py::CommandResources.
    # None when no single command ran (skipped, or segmented: see segments[].resources).
    resources: 'CommandResources | None' = None

    def __post_init__(self) -> None:
        if self.carried_over and self.cmd is None:
            raise ValueError(
                f'CheckRun {str(self.label)!r}: a check that never ran (cmd=None) '
                'cannot be carried over'
            )
        if self.scope_launch_refused:
            _require_launch_refusal_is_red(self.label, self.rc, self.timed_out, self.cmd)

    @classmethod
    def skipped(cls, label: str) -> 'CheckRun':
        """Build the CheckRun for a check whose command is ``None`` (module_config skip).

        Matches ``_run_or_skip_timed``'s early return for ``cmd is None``:
        vacuously passing (``rc=0``), no output, never timed out, no start
        time, zero duration.
        """
        return cls(
            label=label, cmd=None, rc=0, output='', timed_out=False,
            started_at=None, duration_secs=0.0,
        )

    def to_dict(self) -> dict:
        """Serialise to the runs-dict schema consumed by ``_persist_attempt_logs``/
        ``_build_summary_payload``/``archive_verify_logs``
        (all take ``list[dict]``) — the exact 13-key shape (label/cmd/rc/output/
        timed_out/started_at/duration_secs/segments/load/slot_wait_secs/admission/
        carried_over/resources), 7 of which were previously hand-built inline in
        ``run_verification``.

        ``started_at`` is normalised via ``or ''``: a skipped check's
        ``None`` serialises as ``''``, matching the pre-refactor
        ``test_started_at or ''`` pattern so downstream JSON consumers see
        the same shape as before.

        ``segments`` (task 3338) is emitted UNCONDITIONALLY, as ``None`` on an
        unsegmented run, and passed through verbatim. A conditionally-present
        key would leave a consumer unable to distinguish "this build predates
        segments" from "this run was not segmented" — reintroducing an
        absent-vs-null ambiguity in the very schema whose job is to make
        skipped-vs-passed unambiguous.

        ``load`` (task 3353) is emitted on exactly the same terms, for exactly
        that reason: the budget census's hardest records to classify are the
        historical ones, and "absent" vs "null" is the distinction that tells
        it whether a run predates load stamping or merely went unstamped.

        ``slot_wait_secs`` (task 5671) and ``admission`` (task 5628) are
        emitted unconditionally too: absent means the run predates them,
        ``None`` means it queued for no slot.

        ``carried_over`` (task 5624) is emitted unconditionally as well: True
        marks a leg whose timing belongs to the attempt's first pass.

        ``resources`` (task 6355) is emitted unconditionally: absent means the
        run predates the C4 record, ``None`` means no single command ran
        (skipped, or segmented: each segment's record is in ``segments``). A
        summary also reads ``None`` for a remote run, which builds no CheckRun
        (``_build_summary_payload``).
        """
        return {
            'label': self.label,
            'cmd': self.cmd,
            'rc': self.rc,
            'output': self.output,
            'timed_out': self.timed_out,
            'started_at': self.started_at or '',
            'duration_secs': self.duration_secs,
            'segments': self.segments,
            'load': self.load,
            'slot_wait_secs': self.slot_wait_secs,
            'admission': None if self.admission is None else self.admission.to_dict(),
            'carried_over': self.carried_over,
            'resources': None if self.resources is None else self.resources.to_dict(),
        }


@dataclass
class VerifyAttempt:
    """The CheckRun results (test/lint/type) for one full verification attempt.

    Introduced (task 2133) so ``run_verification`` carries ONE object
    through its retry loop instead of 15 parallel scalar locals
    (``{test,lint,type}_{rc,out,timed_out,started_at,duration}``), and so
    ``passed``/``any_timed_out``/``pure_timeout_failure`` are each computed
    exactly ONCE. Previously this 6-clause formula was hand-duplicated at
    two call sites — the first-pass retry loop and the env-recovery branch
    (task 2048 added the second copy) — which is the exact drift surface
    that once let a recovery run's wall-clock timeout leave a stale
    ``timed_out=False`` while ``category`` flipped to ``infra_timeout``.
    With a single property definition read from every call site, first-pass
    and env-recovery are now structurally incapable of disagreeing.

    A re-run attempt is built only through :meth:`with_rerun`.
    """

    checks: list[CheckRun]

    @property
    def passed(self) -> bool:
        return all(c.rc == 0 for c in self.checks)

    @property
    def any_timed_out(self) -> bool:
        return any(c.timed_out for c in self.checks)

    @property
    def pure_timeout_failure(self) -> bool:
        """True when the attempt failed and every failing check is a timeout.

        The generic (list-over-``checks``) form of the two hand-duplicated
        formulas this task collapses: ``not passed`` rules out a clean
        pass, ``any_timed_out`` requires at least one check to have hit the
        wall clock, and the trailing ``all(...)`` requires every OTHER
        failing check to also be a timeout — so a genuine non-timeout
        failure (e.g. a real lint error) alongside a timeout is never
        misclassified as a pure, retryable timeout.
        """
        return (
            not self.passed
            and self.any_timed_out
            and all(c.rc == 0 or c.timed_out for c in self.checks)
        )

    def _by_label(self, label: str) -> CheckRun:
        found = next((c for c in self.checks if c.label == label), None)
        if found is None:
            raise KeyError(
                f'no check labeled {str(label)!r} in {[str(c.label) for c in self.checks]}'
            )
        return found

    @property
    def test(self) -> CheckRun:
        return self._by_label(LegSlot.TEST)

    @property
    def lint(self) -> CheckRun:
        return self._by_label(LegSlot.LINT)

    @property
    def type(self) -> CheckRun:
        # Shadows the `type` builtin, but this project's ruff config selects
        # ["E", "F", "UP", "B", "SIM", "I"] — flake8-builtins ("A") is not
        # enabled — so this is lint-safe; matches the CheckRun.label vocabulary
        # (LegSlot) used throughout verify.py.
        return self._by_label(LegSlot.TYPE)

    def with_rerun(self, run: CheckRun) -> 'VerifyAttempt':
        """This attempt with *run* replacing its same-label check and every
        other check that ran carried over; skipped checks stay skipped.

        Raises ``KeyError`` when this attempt holds no check labeled
        ``run.label``.
        """
        replaced = self._by_label(run.label)
        return VerifyAttempt([
            run if c is replaced
            else (replace(c, carried_over=True) if c.cmd is not None else c)
            for c in self.checks
        ])

    def wall_secs(self, *, concurrent: bool) -> float:
        """Wall time of the legs this attempt ran itself."""
        own = [c.duration_secs for c in self.checks if not c.carried_over]
        return max(own, default=0.0) if concurrent else sum(own)

    def classify_failing_legs(self) -> dict[LegSlot, FailureCategory]:
        """Each failing check's own category (``classify_leg``), keyed by slot."""
        checks = ((slot, self._by_label(slot)) for slot in LegSlot)
        return _classify_failing_legs(
            (
                slot, check.rc, check.output, check.timed_out, check.cmd,
                check.event_channel, check.scope_launch_refused,
            )
            for slot, check in checks
        )


def _module_attribution_mismatch(
    failing_test_ids: list[str] | None, by_module: Mapping[str, list[str]] | None,
) -> frozenset[str]:
    """Ids in only one of *failing_test_ids* and *by_module*; empty when the map is None or exact."""
    if by_module is None:
        return frozenset()
    return frozenset().union(*by_module.values()) ^ frozenset(failing_test_ids or ())


@dataclass
class VerifyResult:
    passed: bool
    test_output: str
    lint_output: str
    type_output: str
    summary: str
    timed_out: bool = False
    cause_hint: str = ''
    category: str = ''
    worktree_log_paths: list[str] = field(default_factory=list)
    archive_log_paths: list[str] = field(default_factory=list)
    # Machine-readable payload for a flock-contention outcome (task 2306 α):
    # {'host', 'holder_pgid', 'waiter_pgid'}.  Deliberately a plain JSON-native
    # dict (NOT a nested dataclass) so the generic codec (result_to_dict=asdict /
    # result_from_dict=VerifyResult(**d)) round-trips it losslessly — a nested
    # dataclass would come back as a bare dict from asdict but from_dict would
    # pass it straight into VerifyResult(**d) without reconstructing it.
    # None for every non-contention result (default / back-compat).
    contention: dict | None = None
    # Machine-readable record of the VerifyPlan (verify_plan.py, PRD task γ)
    # that drove this verification attempt: VerifyPlan.to_dict() — {'runs':
    # [...], 'needs_pipeline_guard_check': bool, 'screen_notes': [...]}. Deliberately a plain
    # JSON-native dict (NOT a nested VerifyPlan dataclass), mirroring
    # `contention` immediately above, so the generic codec
    # (result_to_dict=asdict / result_from_dict=VerifyResult(**d)) round-trips
    # it losslessly — a nested dataclass would come back as a bare dict from
    # asdict but from_dict would pass it straight into VerifyResult(**d)
    # without reconstructing it. None when no plan was derived (default /
    # back-compat / _trivial_pass and other non-planned results).
    #
    # Fidelity: `plan` IS the plan that drove execution on BOTH branches
    # (task κ, verify-scope-inversion-prd.md). On the module-config path,
    # derive_verify_plan is derived once and executed directly (see
    # _executed_module_configs_from_plan), so it faithfully records what
    # ran. On the fallback (no-module_configs) path, the same decision is
    # derived once and then reconciled against _build_fallback_config's
    # already-executed ModuleConfig via _executed_fallback_plan (see
    # _safe_derive_executed_fallback_plan and its call site below), so the
    # attached record reflects the actual subproject/mixed-subproject
    # rescoping and OPAQUE-chain first-clause scoping that ran, not the
    # idealized flat '__fallback__' decision alone — see
    # derive_verify_plan's docstring ("Fidelity" paragraph) for what its raw,
    # unreconciled return value alone still omits.
    plan: dict | None = None
    # Machine-readable failing/errored pytest node ids, parsed from a
    # structured merge-role run's junitxml report (task μ,
    # verify-scope-inversion-prd.md — the baseline-attribution signal;
    # see _extract_test_ids_from_junit and with_junitxml in
    # verify_cmd.py). Deliberately a plain JSON-native `list[str] | None`
    # (mirrors `contention`/`plan` immediately above), so it round-trips
    # losslessly through the generic codec (asdict / VerifyResult(**d)).
    #
    # None = "no junit collected" — role != 'merge', breadth != 'full', an
    # OPAQUE/raw-retained test command, or an unreadable/malformed junit
    # report — the B3 degrade signal callers fall back on. `[]` = "junit
    # collected, zero failing" (main/branch genuinely clean under this
    # run) and must NOT be conflated with None.
    failing_test_ids: list[str] | None = None
    # Task 3226: the node ids the same junit report records as NEVER EXECUTED
    # (an xfail ran, so it is not here), from the same single parse by
    # _extract_test_ids_from_junit. A plain
    # JSON-native `list[str] | None` exactly like failing_test_ids above, so it
    # round-trips through the generic codec (asdict / VerifyResult(**d)) with
    # no allowlist to touch.
    #
    # WHY IT IS CARRIED ALONGSIDE failing_test_ids rather than derived: the
    # failing vector alone cannot distinguish "this run RAN the test and it
    # passed" from "this run never ran it". Both look identical — an id absent
    # from failing_test_ids — yet only the first is evidence about the code.
    # Consumers that diff a branch's ids against a main baseline need the
    # second vector to know which of the two they are looking at; without it a
    # SKIP on main reads as a PASS on main, and a test that main never ran gets
    # attributed to the branch under test.
    #
    # None = "no junit collected" (the same B3 degrade signal as above) — and
    # deliberately NOT a licence to assume nothing was skipped. `[]` = "junit
    # collected, zero skipped", which IS such a licence, and the two must never
    # be conflated.
    skipped_test_ids: list[str] | None = None
    # Task 5627: module prefix -> the junit-derived failing ids of the module
    # run that produced them. Plain JSON-native, like `failing_test_ids`.
    # None = no module attribution; the ids are then unattributable. When
    # non-None it covers exactly `failing_test_ids`, checked by
    # `_module_attribution_mismatch` at construction and wherever it is read.
    failing_test_ids_by_module: dict[str, list[str]] | None = None
    # Task 3173: one FailureCategory per FAILING leg, in test/lint/type order,
    # exactly as `_summarize_checks` classified them (its fifth return
    # element). Deliberately a plain JSON-native `list[str] | None` (mirrors
    # `contention`/`plan`/`failing_test_ids` above), so it round-trips
    # losslessly through the generic codec (asdict / VerifyResult(**d)).
    #
    # WHY IT EXISTS SEPARATELY FROM `category`: `category` is the
    # severity-ranked WORST leg (_worst_category), which answers "how bad was
    # this run" — what the retry loop, the archive and the transient-infra
    # hold need. It cannot answer "did EVERY leg fail to produce a verdict",
    # because a rank-1 infra_kill hides a co-occurring rank-11 test_failure.
    # merge_queue's per-land cross-check needs the second question (only a run
    # in which every failing leg is verdict-less may decline to veto a remote
    # PASS), so the per-leg answer is CARRIED rather than inferred.
    #
    # None = NOT RECORDED, and is the fail-CLOSED default a consumer must
    # never treat as indeterminate: an older remote's wire payload simply
    # omits the key and lands here, as do `_trivial_pass`, the verify_runner
    # UNSCOPED_TYPECHECK_* sentinel results, and any hand-constructed result.
    # `[]` = "no failing legs" (a pass), which is likewise not a licence.
    failing_leg_categories: list[str] | None = None
    # Task 6856: the TEST leg channel's C3 rule-3 failed run_all members. None =
    # the channel is absent or no run_all reported into it, so the text parse
    # governs; [] = the channel cannot vouch for a complete set, i.e. the full suite.
    run_all_failed_members: list[str] | None = None
    # Task 5357: True iff the TEST leg ran and exited non-zero. `lint_output` and
    # `type_output` are blanked on a passing leg at construction but
    # `test_output` is not (chronic_flake reads it on passes), so
    # `failure_report` needs this to tell a failed test leg's raw tail from a
    # green run's. False is the default for results that never recorded it
    # (hand-built, `_trivial_pass`, an older remote's wire payload), which keeps
    # their report as before: a marker-less test output is not shown.
    test_leg_failed: bool = False
    # Task 2823: True IFF this result came from _trivial_pass — a config-only
    # (no .py/.rs) merge that short-circuited verification WITHOUT running any
    # suite. The merge worker's pass path keys on this to refuse advancing main
    # over a known-red baseline (a trivial pass ran nothing, so it is no
    # evidence the red cleared), while still letting a NON-trivial pass (full
    # suite actually ran and passed) heal a red main. A plain JSON-native bool,
    # so it round-trips through the generic codec (asdict / VerifyResult(**d))
    # exactly like contention/plan/failing_test_ids — no allowlist to touch.
    # Comparable (participates in __eq__): unlike the compare=False
    # duration_secs below, it is invariant across two runs of the same logical
    # verification.
    trivial: bool = False
    # Wall-clock verify cost.  For a single-module run: max(test, lint, type)
    # when the three commands ran concurrently (asyncio.gather), or their sum
    # when run serially.  For a multi-module run: max across child
    # VerifyResults (set by _aggregate_results — modules run concurrently via
    # asyncio.gather so max approximates wall-time).  Defaults to 0.0 for
    # _trivial_pass and mocked results.
    #
    # compare=False: wall-clock duration differs between two independent runs of
    # the same logical verification, so it must NOT participate in __eq__ (else
    # cli_result == local can never hold — see test_cli
    # test_verify_merge_cli_wrapper_transparency). Folded in here to clear a
    # preexisting main red introduced by task 1802.
    duration_secs: float = field(default=0.0, compare=False)
    # Task 3789 (ε): the discriminator's observation about a failing merge verify —
    # `confirm_isolated_rerun_verdict`'s FlakeSuppression, attached by
    # `apply_merge_flake_suppression` on BOTH branches (suppressed and not), and
    # consumed ONLY on the dispatcher by `flake_recorder.record_merge_flake_suppression`.
    # None = no discriminator ran (every non-merge-gate result, and an OLDER remote
    # whose wire payload simply omits the key — boundary row B13).
    #
    # THE ONE FIELD THAT DEVIATES from the `contention`/`plan`/`failing_test_ids`
    # "plain JSON-native, never a nested dataclass" rule above, deliberately: PRD §8
    # specifies a TYPED carrier and the recorder consumes a `FlakeSuppression`, not a
    # dict, so a bare dict would make this annotation a lie on exactly the deserialized
    # path the field exists to serve.
    #
    # The rule's usual consequence still does not bite, because only HALF the codec is
    # generic in the problematic direction: `result_to_dict` is `dataclasses.asdict`,
    # which flattens the nested dataclass (and `json.dumps` flattens its StrEnums to
    # their values and the tuple to an array), so the WRITE half needs no change. Only
    # `result_from_dict` — a bare `VerifyResult(**d)` — needs the reconstruction hook,
    # and it has exactly one: `flake_ledger.flake_suppression_from_wire`, mirroring
    # `MergeVerifySpec.from_dict`'s optional nested `global_verify_command`.
    #
    # compare=False, for the identical reason spelled out for `duration_secs` above:
    # `FlakeSuppression.observed_at` is a wall-clock stamp taken at observation, so two
    # independent runs of the same logical verification carry different values. Since
    # §5.5 requires attaching the observation on the NON-suppressed branch too, without
    # compare=False a failing CLI verify that produced an `unconfirmable` observation
    # would break test_cli test_verify_merge_cli_wrapper_transparency.
    flake_suppression: FlakeSuppression | None = field(default=None, compare=False)
    # Task 5628: one record per gated test-leg admission, retries and the
    # env-recovery rerun included: each test CheckRun's ``admission``. None =
    # no gated leg ran. compare=False because the stamps are wall clock, as for
    # ``duration_secs``.
    admission_legs: tuple[AdmissionLeg, ...] | None = field(default=None, compare=False)
    # Task 5651: one unit per leg that ran (verify_evidence.py::VerifyUnit). None =
    # not recorded (an older remote, hand-built results, sentinels); () = nothing ran.
    units: tuple[verify_evidence.VerifyUnit, ...] | None = None
    # Task 5651: a plan-level fact like `plan`, stamped where `plan` is stamped.
    cache_mode: CacheMode = CacheMode.OFF
    # Task 5653: what this verdict leaves for the verify-result cache. Off-wire:
    # a runner's record is not shipped, and it never enters equality.
    cache_record: CacheRecord | None = remote_gate.off_wire_field(default=None, compare=False)
    # The runner's report of its units for the dispatcher's recorder, on the wire (task 9123).
    cache_report: CacheReport | None = field(default=None, compare=False)
    # Task 11794: the junit reports this verify's test legs wrote on this host.
    # Off-wire, since the paths are this host's; a runner ships their cut
    # tables as `case_timings` instead (orchestrator/src/orchestrator/leg_timings.py).
    junit_reports: tuple[JunitReportRef, ...] = remote_gate.off_wire_field(default=(), compare=False)
    case_timings: tuple[LegCaseTimings, ...] | None = field(default=None, compare=False)
    # Task 5411: the narrow merge gate this verdict ran, or None for every other verify.
    narrow_gate: MergeGateResolution | None = None
    # Task 10736: lane facts of a remote task verify (plans/task-verify-lanes-prd.md
    # C7); the note vocabulary is orchestrator/src/orchestrator/task_verify_lane.py::LaneNote.
    host_lane: str = ''
    host_lane_kept: bool = False
    host_lane_note: str = ''
    # Task 10998: the tree the merge verify's fail-closed unscoped type gate PASSED
    # on; None when the gate failed, did not run (narrow or trivial verdict) or did
    # not report. Plain JSON-native, so the generic codec round-trips it.
    typecheck_gate_passed_tree: str | None = None

    def __post_init__(self) -> None:
        mismatch = _module_attribution_mismatch(
            self.failing_test_ids, self.failing_test_ids_by_module,
        )
        if mismatch:
            logger.warning(
                'VerifyResult: failing_test_ids_by_module does not cover exactly '
                'failing_test_ids; ids in only one of them: %s', sorted(mismatch),
            )
        if self.admission_legs is not None:
            self.admission_legs = legs_from_wire(self.admission_legs)
        if self.units is not None:
            self.units = verify_evidence.units_from_wire(self.units)
        self.cache_mode = CacheMode(self.cache_mode)
        if self.narrow_gate is not None:
            self.narrow_gate = MergeGateResolution(self.narrow_gate)
            if not self.narrow_gate.is_narrow:
                raise ValueError(
                    f'VerifyResult.narrow_gate must be None or a narrow resolution, got {self.narrow_gate.value!r}',
                )

    @property
    def ran_narrow_gate(self) -> bool:
        """Whether this verdict ran only a narrow gate's command set (docs/narrow-merge-gate.md)."""
        return self.narrow_gate is not None and self.narrow_gate.is_narrow

    @property
    def is_whole_tree_evidence(self) -> bool:
        """Whether this verdict ran a gate over the whole tree: not a trivial pass, nor a narrow gate's."""
        return not self.trivial and not self.ran_narrow_gate

    @property
    def partial_evidence_label(self) -> str | None:
        """What this verdict ran short of the whole tree, its narrow gate or 'trivial'; None for whole-tree evidence."""
        if self.is_whole_tree_evidence:
            return None
        return self.narrow_gate.value if self.narrow_gate is not None else 'trivial'

    @property
    def plan_hash(self) -> str | None:
        """Identity of the plan this verdict ran (verify_evidence.py::plan_hash)."""
        return verify_evidence.plan_hash(self.plan)

    @property
    def slot_wait_secs(self) -> float | None:
        """The admission queueing ``duration_secs`` excludes: each gated leg's turn wait plus flock wait."""
        if self.admission_legs is None:
            return None
        return sum(leg.waited_secs + leg.flock_wait_secs for leg in self.admission_legs)

    def failure_report(self) -> str:
        """Format all failures into a single report for the debugger."""
        sections = []
        # Lead with the truncation caveat, ahead of `## Failure Cause`, for
        # the same reason `## Verify Timed Out` below leads: the failure may
        # not be real code, and the reader must know that BEFORE reading a
        # cause or a tally. Derived from `self.test_output` rather than from
        # a new dataclass field — `VerifyResult` is round-tripped through a
        # generic `asdict`/`VerifyResult(**d)` codec and compared by equality
        # in the CLI transparency tests, so every added field carries codec
        # and `compare=` risk for a fact that is already recoverable here.
        if self.test_output and _is_worker_death_truncated_session(self.test_output):
            sections.append(
                '## Session Aborted After Worker Death\n\n'
                'A pytest-xdist worker died and the --max-worker-restart cap '
                'was exceeded, so pytest ABANDONED every test still queued '
                'and shut the session down early.\n'
                '- Any pass/fail/skip tally below is PARTIAL, not a complete '
                'result: the remaining tests never ran, so a small failure '
                'count does NOT mean the rest of the suite passed.\n'
                '- A FAILED line naming the crashed worker\'s in-flight test '
                'is an artefact xdist synthesized for the crash, not that '
                "test's own verdict — it commonly passes in isolation.\n"
                '- Look for a genuine failure elsewhere in the output before '
                'treating any of this as a real code failure; if there is '
                'none, this run measured nothing and should be re-run.'
            )
        if self.timed_out:
            # Lead with timeout info so the debugger knows the failure may not
            # be real code — list which commands actually hit the wall clock.
            timed_out_cmds = []
            if self.test_output and 'timed out' in self.test_output.lower():
                timed_out_cmds.append('test')
            if self.lint_output and 'timed out' in self.lint_output.lower():
                timed_out_cmds.append('lint')
            if self.type_output and 'timed out' in self.type_output.lower():
                timed_out_cmds.append('type')
            joined = ', '.join(timed_out_cmds) if timed_out_cmds else 'unknown'
            sections.append(
                f'## Verify Timed Out\n\nCommands that hit the timeout: {joined}.\n'
                f'This may indicate a cold build, resource contention, or a '
                f'genuinely hanging command — inspect the output below before '
                f'treating it as a real failure.'
            )
        if self.cause_hint:
            sections.append(f'## Failure Cause\n\n{self.cause_hint}')
        # ## Verify Logs — list on-disk paths so the reader can `cat` the full evidence.
        # Appears between ## Failure Cause and ## Test Failures.
        if self.worktree_log_paths or self.archive_log_paths:
            log_lines = ['## Verify Logs', '']
            if self.category:
                log_lines.append(f'Category: {self.category}')
                log_lines.append('')
            log_lines.append('Worktree:')
            for p in self.worktree_log_paths:
                log_lines.append(f'- {p}')
            if self.archive_log_paths:
                log_lines.append('')
                log_lines.append('Archive (durable, survives worktree cleanup):')
                for p in self.archive_log_paths:
                    log_lines.append(f'- {p}')
            sections.append('\n'.join(log_lines))
        logs_listed = bool(self.worktree_log_paths or self.archive_log_paths)
        if self.test_output.strip():
            if _FAILURE_MARKER_RE.search(self.test_output):
                sections.append(_render_output_section(
                    '## Test Failures', self.test_output, cap=3000,
                    logs_listed=logs_listed,
                ))
            elif self.test_leg_failed:
                sections.append(_render_output_section(
                    '## Test Output', self.test_output, cap=3000,
                    note=_NO_FAILURE_MARKER_NOTE, logs_listed=logs_listed,
                ))
        if self.lint_output.strip():
            sections.append(_render_output_section(
                '## Lint Issues', self.lint_output, cap=2000, logs_listed=logs_listed,
            ))
        if 'error' in self.type_output.lower():
            sections.append(_render_output_section(
                '## Type Errors', self.type_output, cap=2000, logs_listed=logs_listed,
            ))
        elif self.type_output.strip():
            sections.append(_render_output_section(
                '## Type Check Output', self.type_output, cap=2000,
                note=_NO_FAILURE_MARKER_NOTE, logs_listed=logs_listed,
            ))
        return '\n\n'.join(sections) if sections else self.summary


def _verify_scope_name(scope_tag: str) -> str:
    """A uuid-unique transient verify-scope unit name for *scope_tag*.

    The 12-hex instance keeps concurrent verifies from colliding on a unit
    name. The ``df-verify-<tag>-<instance>.scope`` shape and the per-project
    tag rule have one home, ``shared/src/shared/verify_scope_tag.py``, so the
    load recorder parses exactly what this builds.
    """
    return verify_scope_unit_name(scope_tag, uuid.uuid4().hex[:12])


async def _kill_cgroup_scope(unit: str) -> None:
    """Force-kill a transient systemd ``--user`` scope unit and reap its cgroup.

    Sends SIGKILL to every process in the scope's cgroup, then stops the unit.
    Used when a verify command was spawned inside a transient scope (see
    ``_run_cmd``'s ``use_cgroup_scope`` path): killing the cgroup reaps the
    ENTIRE subtree (bash → cargo → rustc, and any inner ``timeout`` that
    setpgid'd cargo into a separate process group), which a plain ``killpg`` on
    the spawn pgid cannot reach.  Best-effort: every systemctl call is wrapped
    in ``suppress`` and bounded by a short timeout so a hung manager cannot
    block the verify path.
    """
    for action in (['kill', '--signal=SIGKILL', unit], ['stop', unit]):
        with contextlib.suppress(Exception):
            p = await asyncio.create_subprocess_exec(
                'systemctl', '--user', *action,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(p.wait(), 10)


async def _scope_is_gone(unit: str) -> bool:
    """Best-effort liveness probe: ``True`` iff ``systemctl --user is-active``
    reports *unit* is no longer active (``inactive`` / ``failed`` / unknown),
    ``False`` if it is still ``active`` (or mid-transition).

    Used by :func:`reap_leftover_verify_scopes` to CONFIRM a reap rather than
    assume it: :func:`_kill_cgroup_scope` is best-effort and can leave a
    genuinely un-killable scope alive, so a startup crash-recovery sweep must
    verify before it reports a scope reaped.  Fully fail-soft — if the probe
    itself cannot be run (systemctl absent, timeout, manager fault) it returns
    ``True`` (assume gone) so the sweep degrades no worse than the previous
    unconditional behaviour and a systemd fault never blocks startup.
    """
    with contextlib.suppress(Exception):
        p = await asyncio.create_subprocess_exec(
            'systemctl', '--user', 'is-active', unit,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(p.communicate(), 10)
        state = out.decode('utf-8', 'replace').strip() if out else ''
        return state not in ('active', 'activating', 'deactivating')
    return True


async def reap_leftover_verify_scopes(project_root: Path) -> list[str]:
    """Stop THIS project's leftover transient verify-scope units at startup.

    A crash/SIGKILL of a prior orchestrator incarnation can strand a
    ``df-verify-{tag}-{uuid}.scope`` whose processes keep running (the
    controller died but the scope's cgroup subtree — bash → cargo → rustc —
    lives on).  Run once before the first dispatch, this sweep enumerates and
    reaps ONLY this project's leftovers, returning the names of the scopes
    CONFIRMED gone after the reap.  A scope that survives the reap attempt (a
    genuinely un-killable, still-``active`` unit) is NOT returned and is logged
    loudly at WARNING, rather than being silently over-reported as reaped.

    Cross-project safety: every ``orchestrator-*.service`` unit shares ONE
    per-user ``systemctl --user`` session, so ``df-verify-*.scope`` is a single
    shared namespace.  The enumeration is TAG-SCOPED to
    ``df-verify-{tag}-*.scope`` (``shared.verify_scope_tag.scope_tag_for``) AND
    the returned names are DEFENSIVELY re-filtered to the same
    ``df-verify-{tag}-…\\.scope`` shape,
    so a sibling project's LIVE in-flight verify scope can never be reaped even
    if the ``systemctl`` glob were to over-return.  systemd guarantees one
    incarnation per unit, and this runs before this incarnation's first
    dispatch, so any same-tag scope is necessarily a dead predecessor's leak.

    Fully fail-soft: returns ``[]`` (never raises) when ``systemctl`` /
    ``systemd-run`` are unavailable, or on any enumeration/parse error — a
    systemd fault must never abort startup.
    """
    if shutil.which('systemctl') is None or shutil.which('systemd-run') is None:
        return []
    tag = scope_tag_for(project_root)
    pattern = f'df-verify-{tag}-*.scope'
    listing = ''
    with contextlib.suppress(Exception):
        proc = await asyncio.create_subprocess_exec(
            'systemctl', '--user', 'list-units', '--all', '--plain',
            '--no-legend', pattern,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), 30)
        listing = out.decode('utf-8', 'replace') if out else ''
    keep = re.compile(rf'^df-verify-{re.escape(tag)}-.*\.scope$')
    reaped: list[str] = []
    survivors: list[str] = []
    for line in listing.splitlines():
        parts = line.split()
        if not parts:
            continue
        unit = parts[0]
        # Defensive re-filter: never stop a name outside this project's tag,
        # regardless of any surprise in systemctl glob semantics.
        if not keep.match(unit):
            continue
        # `_kill_cgroup_scope` already suppresses every systemctl failure
        # internally and never raises an Exception, so no outer suppress is
        # needed here (it would be dead code).  CONFIRM the reap before
        # reporting it: a best-effort kill can leave a genuinely un-killable
        # scope alive, so only count a unit as reaped once it is verified gone
        # and surface any survivor LOUDLY instead of over-reporting success.
        await _kill_cgroup_scope(unit)
        if await _scope_is_gone(unit):
            reaped.append(unit)
        else:
            survivors.append(unit)
    if survivors:
        logger.warning(
            'Verify-scope reaper: %d leftover scope(s) survived the reap '
            'attempt and are STILL ACTIVE (manual cleanup may be needed): %s',
            len(survivors),
            ', '.join(survivors),
        )
    return reaped


# The orchestrator's own control-plane env namespace.  ``OrchestratorConfig`` is
# a pydantic-settings ``BaseSettings`` whose ``env_settings`` source reads the
# ENTIRE ``ORCH_`` prefix as config overrides, so ANY ambient ``ORCH_*`` var
# must NOT leak into a TARGET verify subprocess.  In particular ``load_config``
# stamps ``os.environ['ORCH_CONFIG_PATH']`` in-process; if that leaks, a
# snapshot-era env-sensitive test (e.g. an ``OrchestratorConfig()`` defaults
# assertion frozen before main's autouse ``_isolate_orch_config`` hardening)
# loads the PRODUCTION ``dark-factory-orchestrator.yaml`` and fails — falsifying
# the eval metric collector's ``tests_pass`` on every cell (task 2957 / the RCA
# doc ``plans/eval-metric-collector-orch-config-leak-rca-2026-07-22.md``).  We
# scrub the WHOLE prefix (not just ORCH_CONFIG_PATH) so a future ORCH_* var
# can't reintroduce the same leak class.
_ORCH_ENV_PREFIX: str = 'ORCH_'


def _target_subprocess_env(
    extra: dict[str, str] | None,
    *,
    worktree: Path | None = None,
    defect_plugin: bool = False,
) -> dict[str, str]:
    """Build the subprocess env for a TARGET project's verify/build/test spawn.

    Starts from ``os.environ`` minus the orchestrator's own venv/uv activation
    vars (``shared.python_env.without_python_env_selection``), minus the Claude
    OAuth account pool (``shared/src/shared/secret_env.py::without_account_pool``),
    minus the orchestrator's ``ORCH_*``
    control-plane namespace (``_ORCH_ENV_PREFIX`` — so an ambient, leaked
    ``ORCH_CONFIG_PATH`` can't make a snapshot-era test load the production
    config; task 2957), and minus the venv ``bin`` dir on PATH, so the target's
    toolchain resolves the target's OWN .venv.  Then injects
    ``PYTHONUNBUFFERED=1`` (the partial-log invariant — see ``_run_cmd``) and
    finally overlays *extra* (the caller's ``_resolve_verify_env`` result:
    ``DF_VERIFY_ROLE`` plus reify's ``RUSTC_WRAPPER`` / ``CARGO_*`` / jobserver
    vars) LAST, so target-supplied vars always win — an ``ORCH_*`` var a caller
    intentionally injects therefore survives the scrub.

    When *worktree* is given, also injects ``RUFF_CACHE_DIR=<worktree>/.ruff_cache``
    so ruff's cache resolution TERMINATES at the worktree boundary (task 3922).
    This is the SAME cross-checkout-coupling class as the ghost-venv scrub
    above: ruff resolves both its config and its cache by walking parent dirs
    up from each linted file, so a task worktree whose own root declares no
    ``[tool.ruff]`` walks out into the PARENT checkout and shares the parent's
    ``.ruff_cache`` with every concurrently-verifying sibling — coupling a
    merge gate to another checkout's UNCOMMITTED working tree.  Measured on
    ruff 0.15.9 in exactly that geometry, ``RUFF_CACHE_DIR`` redirects
    ``cache_dir`` while leaving the resolved ``Settings path`` and the emitted
    rule codes byte-identical; that rule-neutrality is what makes it safe to
    apply unconditionally, at any branch base age.  (A ``--config`` pin is NOT:
    aimed at a pyproject declaring no ``[tool.ruff]`` it silently falls back to
    ruff's built-in defaults — a false green.  See pyproject.toml's
    ``[tool.ruff]`` decision block.)

    When *defect_plugin* is set (a test leg injecting ``-p _df_defect_plugin``),
    ``DEFECT_PLUGIN_DIR`` is MERGED into ``PYTHONPATH`` after the overlay, never
    assigned: appended last, once, so a caller's own ``PYTHONPATH`` survives, and
    the directory holds only the plugin module, so it shadows nothing
    (plans/defect-tests-prd.md decision 19, B21).
    """
    env = {
        k: v
        for k, v in without_account_pool(without_python_env_selection(os.environ)).items()
        if not k.startswith(_ORCH_ENV_PREFIX)
    }
    env['PYTHONUNBUFFERED'] = '1'
    # This assignment's POSITION is load-bearing, not incidental: it must stay
    # strictly ABOVE the `extra` overlay so an operator's `verify_env`
    # RUFF_CACHE_DIR keeps winning (pinned by
    # test_verify_env.py::TestRuffCacheIsWorktreeLocal::
    # test_caller_overlay_still_wins_over_injected_cache_dir — move it below
    # and that test goes red).  And it fires ONLY on an explicit *worktree*:
    # never synthesise one from os.getcwd(), which would silently re-point the
    # cache for every non-verify caller that shares this builder.
    if worktree is not None:
        env['RUFF_CACHE_DIR'] = str(Path(worktree) / '.ruff_cache')
    if extra:
        env.update(extra)
    if defect_plugin:
        env['PYTHONPATH'] = _pythonpath_with_plugin_dir(env.get('PYTHONPATH'))
    return env


def _pythonpath_with_plugin_dir(pythonpath: str | None) -> str:
    plugin_dir = str(DEFECT_PLUGIN_DIR)
    if not pythonpath:
        return plugin_dir
    if plugin_dir in pythonpath.split(os.pathsep):
        return pythonpath
    return f'{pythonpath}{os.pathsep}{plugin_dir}'


# ``ruff check --show-settings`` prints ``Settings path: "<abs path>"`` as its
# second line.  Matched by PREFIX, never by line index — ruff is free to add a
# preamble line and an index match would then silently read the wrong thing.
#
# SECOND READER OF THE SAME OUTPUT: ``_show_settings_field`` in
# tests/scripts/test_worktree_ruff_config_boundary.py parses these same
# ``--show-settings`` lines.  It IMPORTS the constant below rather than copying
# it, precisely because the two sites fail differently when ruff reformats its
# output — this one degrades to silence (a diagnostic that stops diagnosing),
# that one fails loudly — so a divergent copy could sit unnoticed.  Renaming
# this constant is therefore safe; changing its VALUE moves both readers.
_RUFF_SETTINGS_PATH_PREFIX = 'Settings path:'
_RUFF_PROBE_TIMEOUT_S = 20.0
# Bound on the fallback probe-target search (below).  A cap, not a tuning knob:
# a DIAGNOSTIC must never walk a large tree looking for something to measure.
_RUFF_PROBE_SCAN_DIR_LIMIT = 64
_RUFF_PROBE_SKIP_DIRS = frozenset({
    '.git', '.venv', 'venv', '.worktrees', '__pycache__', 'node_modules',
    'target', '.mypy_cache', '.ruff_cache', '.pytest_cache', 'build', 'dist',
})


def _ruff_probe_binary(worktree: Path, env: dict[str, str]) -> list[str]:
    """Resolve WHICH ruff the escape probe should run — best effort, and say so.

    The probe is an INTERPRETATION of a lint leg it does not itself run, so
    fidelity matters: the leg resolves ruff through the TARGET's own toolchain
    (``uv run --project … ruff``, under a PATH ``_target_subprocess_env``
    deliberately scrubs of the orchestrator venv), while the cheapest probe
    would just be ``sys.executable -m ruff`` — the ORCHESTRATOR's ruff, a
    possibly different version, and absent entirely for a target whose verify
    env never installed one.  Preference order, most faithful first:

    1. ``<worktree>/.venv/bin/ruff`` — the target's own venv, which is what a
       workspace-scoped ``uv run`` resolves.
    2. ``ruff`` on the SCRUBBED PATH — what a bare ``ruff`` in the configured
       lint command would resolve in the same env the leg runs under.
    3. ``sys.executable -m ruff`` — the orchestrator's own ruff, the honest
       last resort.

    Rung 3 may measure a different ruff than the one that produced the verdict,
    so the emitted diagnostic NAMES the binary it used rather than implying the
    leg's own.  Total and non-raising: an unreadable path just falls through.
    """
    root = Path(worktree)
    local = root / '.venv' / 'bin' / 'ruff'
    try:
        if local.is_file() and os.access(local, os.X_OK):
            return [str(local)]
    except OSError:
        pass
    on_path = shutil.which('ruff', path=env.get('PATH'))
    if on_path:
        return [on_path]
    return [sys.executable, '-m', 'ruff']


def _ruff_probe_target(worktree: Path) -> Path | None:
    """The file to ask ruff about, or None when the worktree offers none.

    Normally the worktree's own root ``pyproject.toml``: that is the probe
    which answers the question actually being asked ("does the ROOT config
    escape?").

    When the root carries no pyproject.toml at all — a project rooted on
    ``ruff.toml``/``setup.cfg``, a polyglot repo, or a branch that deleted it —
    ruff would exit with "No files found under the given path", print no
    settings line, and the detector would go SILENT on precisely the geometry
    most likely to escape (no root pyproject ⇒ certainly no root
    ``[tool.ruff]``).  So fall back to a real ``.py`` file, breadth-first and
    SHALLOWEST-first: the closer the probe file sits to the worktree root, the
    fewer intervening configs can answer for it.  A deep file under a workspace
    MEMBER would resolve that member's own ``[tool.ruff]`` and report "no
    escape" for a reason that has nothing to do with the root.

    Bounded by ``_RUFF_PROBE_SCAN_DIR_LIMIT`` directories and pruned of vendor/
    cache/nested-worktree dirs; returns None rather than scanning further, and
    the caller logs that give-up at DEBUG so the silence stays diagnosable.
    """
    root = Path(worktree)
    default = root / 'pyproject.toml'
    try:
        if default.is_file():
            return default
    except OSError:
        return None
    queue: list[Path] = [root]
    visited = 0
    while queue and visited < _RUFF_PROBE_SCAN_DIR_LIMIT:
        current = queue.pop(0)
        visited += 1
        try:
            entries = sorted(current.iterdir())
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            try:
                if entry.is_file() and entry.suffix == '.py':
                    return entry
                if (
                    entry.is_dir()
                    and not entry.name.startswith('.')
                    and entry.name not in _RUFF_PROBE_SKIP_DIRS
                ):
                    subdirs.append(entry)
            except OSError:
                continue
        queue.extend(subdirs)
    return None


def _ruff_settings_path(worktree: Path, target: Path | None = None) -> Path | None:
    """Report WHERE ruff actually resolves its settings for *target* (task 3922).

    ruff resolves its config by walking parent directories up from each linted
    file, and a git VCS root does NOT halt that walk.  A task worktree whose own
    root declares no ``[tool.ruff]`` therefore resolves the PARENT checkout's
    pyproject.toml — reading a rule set from another checkout's UNCOMMITTED
    working tree.  This helper measures that rather than assuming it.

    *target* defaults to ``_ruff_probe_target(worktree)`` — the worktree's own
    root ``pyproject.toml``, or the shallowest ``.py`` file when there is none.
    Do NOT default it to the worktree DIRECTORY: ruff then resolves settings for
    whichever file its traversal happens to reach first, which in this repo is a
    workspace MEMBER carrying its own ``[tool.ruff]``, and the answer would be
    about that member instead of the root.

    Runs whichever binary ``_ruff_probe_binary`` selects: a best-effort stand-in
    for the lint leg's own ruff, possibly a different build of it — see that
    helper, and note the emitted diagnostic names the binary it used.

    TOTAL AND NON-RAISING by construction: a missing ruff, an unreadable cwd, a
    timeout, an absent probe target or an unparseable line all return None.
    This is a diagnostic and must be structurally incapable of reddening a
    verify by itself.  Every give-up is logged at DEBUG with its REASON —
    ``probe target missing`` / ``ruff unavailable`` / ``no settings line`` — so
    the silence is diagnosable rather than merely quiet.  One subprocess,
    ``--no-cache``, short timeout.

    SYNCHRONOUS on purpose (one blocking ``subprocess.run``); every async caller
    must reach it through ``asyncio.to_thread`` — see ``_report_ruff_config_escape``.
    """
    probe = _ruff_probe_target(worktree) if target is None else Path(target)
    if probe is None:
        logger.debug(
            'ruff config-escape probe gave up on %s: probe target missing '
            '(no root pyproject.toml, and no .py file within %d directories)',
            worktree, _RUFF_PROBE_SCAN_DIR_LIMIT,
        )
        return None
    env = _target_subprocess_env(None, worktree=Path(worktree))
    argv = _ruff_probe_binary(Path(worktree), env)
    try:
        proc = subprocess.run(
            [*argv, 'check', '--no-cache', '--show-settings', str(probe)],
            cwd=str(worktree),
            env=env,
            capture_output=True,
            text=True,
            timeout=_RUFF_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug(
            'ruff config-escape probe gave up on %s: ruff unavailable (%s): %s',
            worktree, ' '.join(argv), exc,
        )
        return None
    for line in proc.stdout.splitlines():
        if not line.startswith(_RUFF_SETTINGS_PATH_PREFIX):
            continue
        value = line[len(_RUFF_SETTINGS_PATH_PREFIX):].strip().strip('"')
        if value:
            return Path(value)
        break
    logger.debug(
        'ruff config-escape probe gave up on %s: no settings line for %s '
        '(rc=%d, probe=%s); stderr: %s',
        worktree, probe, proc.returncode, ' '.join(argv), proc.stderr.strip()[:400],
    )
    return None


def _settings_path_escapes(settings: Path | None, worktree: Path) -> bool:
    """True iff *settings* is a real path lying OUTSIDE *worktree*.

    The single escape predicate — one detection site, never a second copy of
    the comparison.  Callers (production and test alike) compose it with
    ``_ruff_settings_path``; there is deliberately no third helper wrapping the
    pair, because a test-only wrapper can drift out of agreement with the real
    call path without any test noticing.

    Fail-safe in the QUIET direction: an unmeasurable probe (``None``) or an
    unresolvable path reports False, so a broken or absent ruff produces
    silence rather than a spurious diagnostic.
    """
    if settings is None:
        return False
    try:
        return not settings.resolve().is_relative_to(Path(worktree).resolve())
    except OSError:
        return False


def _command_invokes_ruff(config_cmd: str) -> bool:
    """True iff *config_cmd* actually invokes ruff, by TOKEN rather than substring.

    The probe gate's cheap half.  A bare ``'ruff' in config_cmd`` was wrong in
    the false-positive direction: any lint command whose text merely CONTAINS
    those four characters matched, so ``python3 scripts/check_ruff_drift.py``
    would spend a 20s-timeout subprocess and emit an escape diagnostic for a leg
    that never ran ruff — a record attributing a rule-set caveat to a verdict
    ruff did not produce, which is worse than the wasted spawn.

    Matches a token that IS ruff (``ruff``) or a path ENDING in it
    (``.venv/bin/ruff``), which are the two spellings the repo's own commands
    and ``_ruff_probe_binary`` use.  ``shlex.split`` rather than ``str.split``
    so a quoted argument cannot be shredded into a spurious token.

    Falls back to the old substring test when ``shlex.split`` raises (an
    unbalanced quote), and NOT to False: the fallback's failure mode is a
    wasted probe, while False would silently drop the diagnostic for a command
    that may well be running ruff.  Loud-over-silent, in the cheap direction.

    RESIDUAL, stated rather than papered over: this is a lexical test, so a leg
    that reaches ruff through a wrapper script or a make target never spelling
    the name still reads as non-ruff and is not probed.  Narrowing the
    false-positive direction does not touch that, and nothing short of
    inspecting what the leg actually exec'd would — which is the cost the gate
    exists to avoid.
    """
    try:
        tokens = shlex.split(config_cmd)
    except ValueError:
        return 'ruff' in config_cmd
    return any(tok == 'ruff' or tok.endswith('/ruff') for tok in tokens)


# Stable, greppable token carried by the escape diagnostic, so an operator (and
# the guard test) can key on the RECORD rather than on its prose.
_RUFF_ESCAPE_MARKER = 'ruff-config-escapes-worktree'
# The remediation, as a named constant: it is the one part of the message with
# behavioural weight (an operator acts on it), so the guard asserts THIS rather
# than a literal phrase that a wording edit would redden for no reason.
_RUFF_ESCAPE_REMEDIATION = (
    "merge main forward so this branch's own root pyproject.toml declares "
    '[tool.ruff]'
)
# The worktree-ROOT config files whose presence decides whether ruff's walk-up
# halts at the boundary, listed in ruff's own per-directory precedence order:
# ``.ruff.toml`` > ``ruff.toml`` > ``pyproject.toml[tool.ruff]``.  All THREE are
# fingerprinted, not just the pyproject: a base carrying only a root
# ``ruff.toml`` halts the walk exactly as effectively, so a pyproject-only
# fingerprint would read that base as config-less and miss the change outright.
# Measured on ruff 0.15.9 in both directions — with all three present the
# settings path is the ``.ruff.toml``; with the parent declaring [tool.ruff] and
# the worktree root declaring only a bare ``ruff.toml``, the walk stops at the
# worktree.
_RUFF_ROOT_CONFIG_NAMES: tuple[str, ...] = ('.ruff.toml', 'ruff.toml', 'pyproject.toml')

# (resolved worktree path, per-root-config content digests).
_RuffEscapeLatchKey = tuple[str, tuple[str | None, ...]]


def _ruff_escape_latch_key(worktree: Path) -> _RuffEscapeLatchKey:
    """Identity for the escape latch: the worktree PATH plus its BASE's config.

    The path alone is not an identity for the question the latch suppresses.
    A worktree path is recycled across DIFFERENT bases within one orchestrator
    process, and re-measuring is exactly what those recycles require.  So the
    key carries a fingerprint of the base's root config alongside the path.

    ``base_fingerprint`` digests each name in ``_RUFF_ROOT_CONFIG_NAMES`` at the
    worktree root, in that fixed order, as ``None`` (absent or unreadable) or a
    sha256 hex digest of its bytes.  A CONTENT digest rather than an
    ``st_mtime_ns``/``st_size`` stat because identical config bytes provably
    mean an identical halt decision: a rewrite-to-identical-content, or a lane
    reset that leaves the file untouched, must NOT re-probe, which is what
    keeps the per-module and per-retry dedup working.

    SUBPROCESS-FREE on purpose.  This runs on the verify hot path, before the
    latch check, so it must not spawn — which also rules out identifying the
    base by ``git rev-parse HEAD``: ``run_verification`` carries no commit sha,
    so that would cost a spawn per lint leg per module.

    TOTAL AND NON-RAISING like every other helper here: an unreadable file
    degrades to ``None`` for that entry, and an unresolvable worktree to its
    raw path.
    """
    root = Path(worktree)
    try:
        resolved = str(root.resolve())
    except OSError:
        resolved = str(root)
    digests: list[str | None] = []
    for name in _RUFF_ROOT_CONFIG_NAMES:
        try:
            digests.append(hashlib.sha256((root / name).read_bytes()).hexdigest())
        except OSError:
            digests.append(None)
    return resolved, tuple(digests)


# One-record-per-(WORKTREE, BASE) latch, module-level on purpose.
# ``verify.py::run_full_verification`` gathers one ``run_verification`` per
# module config, and the merge lane fans out the same way in
# ``merge_queue.py::_run_unscoped_typechecks``, so a latch scoped to a single
# call would still emit the same multi-line WARNING — and spawn the same probe
# — once per module for one worktree.
#
# The scope is process-lifetime, but the KEY is not the path alone: a worktree
# PATH is recycled across different bases inside one process, by warm lanes
# (fixed ``_lane-<k>`` dirs handed out task after task by
# ``warm_lane_pool.py::WarmLanePool.try_acquire``/``.release``, re-pointed by
# ``git_ops.py::GitOps._reset_warm_lane``'s ``git checkout -f -B``), by the fixed
# persistent ``git_ops.py::PERSISTENT_MERGE_WORKTREE_NAME`` worktree reset per
# merge commit, and by per-task dirs reused when a task id recurs
# (``git_ops.py::GitOps.create_worktree``).  A path-only key would let the FIRST
# task to occupy a lane decide, for the rest of the fleet-deploy window, whether
# every later task on it is measured at all.  So the key carries the base's
# root-config fingerprint too (``_ruff_escape_latch_key``); the path half stays
# RESOLVED so ``.worktrees/77`` and its symlinked spelling still collapse.
#
# ONE documented residual: the fingerprint covers the worktree ROOT's config
# files only.  A base change confined to an INTERMEDIATE directory's config, or
# to which ``.py`` file ``_ruff_probe_target`` falls back on, is not caught and
# stays suppressed for the process.  That is bounded and strictly better than a
# path-only key, and is stated rather than papered over.
#
# Holds MEASURED keys only — see ``_RUFF_ESCAPE_PROBE_ATTEMPTS``.
_RUFF_ESCAPE_REPORTED: set[_RuffEscapeLatchKey] = set()

# Probe attempts for keys that have NOT yet yielded a measurement.  Deliberately
# a SECOND structure, because the two states mean different things: a key in
# ``_RUFF_ESCAPE_REPORTED`` was ANSWERED, and suppressing a repeat of a known
# answer is exactly what a latch is for; a key here was merely ASKED, and
# suppressing a question never answered would let one transient failure (ruff
# momentarily unavailable, a single timeout) silence that base for the rest of
# the process.
#
# Bounded rather than unlimited, because two of the probe's three None paths are
# PERSISTENT — ruff genuinely absent, or its output no longer formatting as
# ``Settings path:`` — and an unbounded retry would spawn a doomed subprocess on
# every lint leg of every module for the life of the process.  A key is dropped
# from here the moment it IS measured, so the two structures never both hold the
# same key.
#
# What is bounded is the PROBE COUNT per key (at
# ``_RUFF_ESCAPE_MAX_PROBE_ATTEMPTS``), NOT the ENTRY count — stated plainly
# because the two are easy to conflate.  Every distinct (worktree, base) pair the
# process sees retains exactly one entry for the process lifetime: in
# ``_RUFF_ESCAPE_REPORTED`` once measured, or here at the cap if it never was.
# Neither structure is ever swept, and the key deliberately CHANGES whenever a
# recycled worktree's base changes (the whole point of the fingerprint above), so
# a warm lane or the persistent merge worktree adds a NEW entry per task it
# hosts.  ACCEPTED rather than bounded, and why: an entry is one path string plus
# three hex digests (~250 B), the orchestrator process is torn down every fleet
# redeploy (~8h), and any eviction policy trades that flat cost for a re-emitted
# duplicate WARNING whenever it evicts a key whose base has NOT changed — the
# exact noise the latch exists to suppress.
_RUFF_ESCAPE_PROBE_ATTEMPTS: dict[_RuffEscapeLatchKey, int] = {}
_RUFF_ESCAPE_MAX_PROBE_ATTEMPTS: int = 3

# Keys whose probe is RUNNING right now.  A THIRD structure because neither of
# the two above can express "asked but not yet answered": ``_report_ruff_config
# _escape`` yields at ``await asyncio.to_thread`` and only records its outcome
# after the probe returns, so a plain check-then-set would be a read of the two
# structures separated from their write by a suspension point.  Production fans
# the per-module ``run_verification`` calls out CONCURRENTLY
# (``verify.py::run_full_verification``'s ``asyncio.gather`` over
# ``module_configs.values()``, and the same fan-out in
# ``merge_queue.py::_run_unscoped_typechecks``), so every concurrent lint leg on
# one worktree would clear the latch check before ANY of them finished: N
# probes, N copies of the multi-line WARNING, and an attempt counter that
# advances by one per ROUND instead of per attempt — admitting
# ~N*_RUFF_ESCAPE_MAX_PROBE_ATTEMPTS doomed 20s-timeout subprocesses instead
# of the bounded 3.
#
# Reserved SYNCHRONOUSLY, in the same await-free block as the latch check, which
# is what makes the reservation atomic under asyncio's single-threaded loop;
# discarded in a ``finally`` so a losing leg re-asks on the NEXT lint leg rather
# than being suppressed forever.  A concurrent loser returns silently instead of
# waiting: the record is a diagnostic, and one copy of it is the whole point.
_RUFF_ESCAPE_IN_FLIGHT: set[_RuffEscapeLatchKey] = set()


async def _report_ruff_config_escape(worktree: Path) -> None:
    """Emit the ONE non-fatal diagnostic for a worktree whose ruff config escapes.

    Deliberately an INTERPRETATION layered on top of the lint leg, never a
    verdict — exactly the shape of the mis-resolved-interpreter record in
    ``_run_or_skip_timed``.  Hard-failing an escaping worktree was rejected:
    it would red every stale-based worktree on the host at once (286 of 567
    carried no ``[tool.ruff]`` at time of writing), the fleet-wide outage mode
    pyproject.toml's ``[tool.ruff]`` block warns against.  The escape is a
    property of the BRANCH'S BASE AGE, not of the code under review, so the
    branch must still be judged on its own lint output.

    ASYNC because the probe is a blocking ``subprocess.run``: it runs on a
    worker thread via ``asyncio.to_thread`` so it cannot stall the event loop
    that is concurrently streaming and wall-clock-timing other verify legs
    (``verify.py::run_full_verification`` gathers one ``run_verification`` per
    module; ``merge_queue.py::_run_unscoped_typechecks`` does the same).  Every
    other potentially-blocking call in this module observes the same rule.

    The latch is OUTCOME-AWARE: a key is suppressed once it has been MEASURED,
    not once it has been asked.  An unmeasurable probe increments
    ``_RUFF_ESCAPE_PROBE_ATTEMPTS`` instead and is retried on the next lint leg,
    up to ``_RUFF_ESCAPE_MAX_PROBE_ATTEMPTS``.

    CONCURRENCY-SAFE by reservation, not by luck: the latch check and the
    ``_RUFF_ESCAPE_IN_FLIGHT`` reserve happen in one await-free block, because
    the concurrency this exists for is exactly the case where several lint legs
    for ONE worktree are in flight at once (``asyncio.gather`` over per-module
    ``run_verification`` calls).  A check-then-set spanning the ``await`` below
    would dedupe nothing.

    Structurally non-fatal — nothing here propagates.
    """
    key = _ruff_escape_latch_key(Path(worktree))
    # ---- BEGIN await-free reservation block ----------------------------------
    # Everything from the check to the two writes below must stay free of ``await``:
    # that is the ONLY thing making the reserve atomic against the concurrent
    # lint legs described above ``_RUFF_ESCAPE_IN_FLIGHT``.  Do not introduce a
    # suspension point here.
    if (
        key in _RUFF_ESCAPE_REPORTED
        or key in _RUFF_ESCAPE_IN_FLIGHT
        or _RUFF_ESCAPE_PROBE_ATTEMPTS.get(key, 0) >= _RUFF_ESCAPE_MAX_PROBE_ATTEMPTS
    ):
        return
    _RUFF_ESCAPE_IN_FLIGHT.add(key)
    # Counted HERE rather than on the unmeasured path, so the cap bounds ACTUAL
    # probe spawns.  Popped again below the moment the key is measured, so a
    # measured key never leaves a counter behind.
    attempts = _RUFF_ESCAPE_PROBE_ATTEMPTS.get(key, 0) + 1
    _RUFF_ESCAPE_PROBE_ATTEMPTS[key] = attempts
    # ---- END await-free reservation block ------------------------------------
    try:
        settings = await asyncio.to_thread(_ruff_settings_path, Path(worktree))
        if settings is None:
            # UNMEASURED, which is not the same as "no escape": the attempt is
            # already counted, so just let the next lint leg ask again.
            # ``_ruff_settings_path`` has already logged WHICH give-up reason
            # fired; this logs the give-up on the KEY, once, as the cap is reached.
            if attempts >= _RUFF_ESCAPE_MAX_PROBE_ATTEMPTS:
                logger.debug(
                    'ruff config-escape probe gave up on %s: unmeasurable on '
                    '%d of %d permitted attempts; not probing this base again',
                    key, attempts, _RUFF_ESCAPE_MAX_PROBE_ATTEMPTS,
                )
            return
        # Measured. The question is answered for this (worktree, base), so the
        # latch may suppress it and the attempt counter is no longer needed.
        _RUFF_ESCAPE_REPORTED.add(key)
        _RUFF_ESCAPE_PROBE_ATTEMPTS.pop(key, None)
        if not _settings_path_escapes(settings, worktree):
            return
        probe = ' '.join(
            _ruff_probe_binary(
                Path(worktree), _target_subprocess_env(None, worktree=Path(worktree)),
            )
        )
        logger.warning(
            'Lint gate ruff config ESCAPES this worktree (%s): ruff resolved its '
            'settings from %s — a file OUTSIDE the worktree, in the parent '
            "checkout's working tree, which this branch does not control and "
            'which may be uncommitted. ruff walks parent dirs up from each '
            'linted file and a git root does not stop it, so a worktree whose '
            'own root declares no [tool.ruff] inherits whatever the parent '
            'currently has. The lint verdict below is UNCHANGED and still '
            'yours to act on; this line only explains why its rule set may not '
            "match this branch's. Remediation: %s. Measured by a best-effort "
            'probe (%s), which may be a different build of ruff than the lint '
            'leg itself resolved. (%s; task 3922)',
            worktree,
            settings,
            _RUFF_ESCAPE_REMEDIATION,
            probe,
            _RUFF_ESCAPE_MARKER,
        )
    except Exception:
        # Intentionally blind: a DIAGNOSTIC must never be able to red a verify,
        # so every failure mode degrades to a DEBUG line and silence. The
        # helpers above are already total; this is the belt-and-braces layer.
        # The attempt reserved above is deliberately NOT refunded here: a raising
        # probe is a spawn that happened and must count against the cap, or a
        # deterministic raise would retry unboundedly for the life of the process.
        logger.debug('ruff config-escape probe failed; skipping', exc_info=True)
    finally:
        # Always released, so a key is only ever suppressed by an ANSWER
        # (``_RUFF_ESCAPE_REPORTED``) or by the attempt cap — never by a probe
        # that already finished.
        _RUFF_ESCAPE_IN_FLIGHT.discard(key)


@dataclass(frozen=True)
class ClockStopConfig:
    """Configuration for the clock-stop verify timeout seam (task 1916).

    Bundles the marker strings and timing limits used by the marker-aware
    streamed loop in ``_run_cmd``.  Constructed from ``OrchestratorConfig``
    fields in ``_run_or_skip_timed`` and passed as ``clock_stop=...``.

    Modelled on the ``ModuleConfig`` dataclass style (plain frozen dataclass
    holding verify-related overrides, defined next to its consumer).

    Fields
    ------
    marker_stop : str
        Substring matched against complete output lines to enter STOPPED state.
    marker_heartbeat : str
        Substring matched to reset the heartbeat-idle deadline while STOPPED.
    marker_start : str
        Substring matched to resume RUNNING state (wall-clock resumes).
    heartbeat_idle_max : float
        Max seconds between heartbeats (or after STOP) before the idle backstop
        kills the subprocess.  Must be > 0.
    max_total_secs : float
        Max cumulative seconds in STOPPED state across all stop/start cycles.
        0 means unlimited (no total cap).
    """

    marker_stop: str
    marker_heartbeat: str
    marker_start: str
    heartbeat_idle_max: float
    max_total_secs: float = 0.0


class _ScopeKw(TypedDict, total=False):
    """Keyword arguments for the cgroup-scope path in ``_run_cmd``."""

    use_cgroup_scope: bool
    scope_tag: str
    slice_name: str
    cpu_weight: int
    memory_properties: tuple[str, ...]


class _ClockKw(TypedDict, total=False):
    """Keyword arguments for the clock-stop path in ``_run_cmd``."""

    clock_stop: ClockStopConfig | None


class _DefectPluginKw(TypedDict, total=False):
    """Keyword arguments for the defect-plugin PYTHONPATH merge in ``_run_cmd``."""

    defect_plugin: bool


def _defect_plugin_kw(cmd: str) -> _DefectPluginKw:
    """Ask ``_run_cmd`` for the PYTHONPATH merge exactly when *cmd* carries ``-p _df_defect_plugin``."""
    return {'defect_plugin': True} if carries_defect_plugin(parse_config_command(cmd)) else {}


def _match_clock_marker(line: str, cfg: ClockStopConfig) -> str | None:
    """Return 'stop', 'heartbeat', or 'start' if *line*, after stripping leading
    whitespace, STARTS WITH the respective configured marker string; else None.

    Matching is ANCHORED to line start (``line.lstrip().startswith(marker)``), not
    substring-anywhere.  The reify emitter (``scripts/lib_clock_stop.sh``) always
    writes a marker at column 0 as the first token of its own line
    (``@@REIFY_CLOCK_STOP@@ reason=… pid=…``), so anchoring matches every genuine
    marker while ignoring the token wherever it appears MID-LINE — e.g. quoted in a
    test's assertion prose (``PASS: … stderr contains @@REIFY_CLOCK_STOP@@ …``).

    Why anchored, not substring (reify task 4998 / esc-4791-52): a per-task verify
    runs ``run_all.sh`` (``--include-infra``), whose ~100 infra tests exercise the
    clock-stop machinery and print the marker tokens as assertion text.  Under the
    old substring match those quotes were misread as REAL STOP/START transitions,
    leaving this parser wrongly STOPPED going into the heavy ``cargo nextest``
    compile; a >180s silent native-kernel link gap then tripped the heartbeat-idle
    backstop and false-killed a healthy, code-complete compile.  Anchoring is the
    wire-contract fix that defuses quoted-in-prose pollution for every project.
    (reify ships the complementary Layer-1 fix — run_all.sh neutralizes the tokens
    it re-emits — so either half alone closes the hole.)

    Tolerant of trailing fields (reason=…/waited=…/pid=…) and of leading
    WHITESPACE only — deliberately NOT of an arbitrary leading log/harness prefix
    (the tightening that removes the pollution; if a project ever needs prefix
    support, add a configurable strip pattern rather than reinstating
    substring-anywhere).  A hypothetical genuine marker that fails to match
    degrades gracefully to the wall-clock budget — never a false kill.

    The three marker strings are guaranteed pairwise non-substrings (enforced by
    the ``OrchestratorConfig`` validator when enabled), which a fortiori guarantees
    none is a PREFIX of another — so the stop→heartbeat→start priority order below
    cannot misclassify one anchored marker as another.

    Parameters
    ----------
    line : str
        A complete, newline-stripped output line from the verify subprocess.
    cfg : ClockStopConfig
        The active clock-stop configuration.

    Returns
    -------
    'stop' | 'heartbeat' | 'start' | None
    """
    stripped = line.lstrip()
    if stripped.startswith(cfg.marker_stop):
        return 'stop'
    if stripped.startswith(cfg.marker_heartbeat):
        return 'heartbeat'
    if stripped.startswith(cfg.marker_start):
        return 'start'
    return None


_CS_ATTRIBUTION_SLACK_MIN = 0.5      # seconds
_CS_ATTRIBUTION_SLACK_FRAC = 0.02    # 2% of the named limit, bounded by the cap below
_CS_ATTRIBUTION_SLACK_CAP = 5.0      # seconds — ceiling on the fractional term


def _clock_stop_attribution_slack(limit: float) -> float:
    """One-sided slack for clock-stop attribution: ``max(0.5s, min(5s, 2% of
    limit))``.

    Every deadline in the clock-stop loop is one-sided — an ``asyncio``
    timer can only fire late — so a genuine expiry always yields
    ``remaining <= 0``; slack exists only to absorb float/scheduling noise,
    not to scale with the limit's size. Left uncapped, the fractional term
    opened a 108s blind spot at the 5400s wall-clock budget from
    esc-3694-3 (task 3806); the 5s cap bounds that regardless of *limit*,
    while the 0.5s floor still covers small limits.
    """
    fractional = min(_CS_ATTRIBUTION_SLACK_CAP, _CS_ATTRIBUTION_SLACK_FRAC * limit)
    return max(_CS_ATTRIBUTION_SLACK_MIN, fractional)


def _clock_stop_reason(*, kind: str, limit: float, elapsed: float, remaining: float) -> str:
    """Format a clock-stop timeout reason, attributing it to *kind* only when
    the stop is CONSISTENT with the deadline actually armed. Guards against
    the impossible-looking message from esc-3694-3, where a 5400s budget was
    named as the cause of a stop that happened after only 561.1s (task 3806).

    Attribution requires BOTH conjuncts to hold, with
    ``slack = _clock_stop_attribution_slack(limit)``:

    1. ``remaining <= slack`` — the armed deadline actually elapsed.
    2. ``limit <= elapsed + slack`` — the self-consistency invariant: a
       reason may never name a budget larger than the elapsed time that
       triggered it.

    When either conjunct fails, the stop is reported as unattributed
    (external or aggregate deadline) rather than blamed on *kind*, carrying
    the real *elapsed* and the shortfall (*remaining*) instead, and a
    WARNING is logged with the same facts.

    Both returned strings are free of ``':'`` — ``_extract_cause_hint``'s
    ``clock-stop timed out[^:]+:`` pattern stops matching at the first
    colon, so a colon anywhere in the reason would silently drop the cause
    hint for every clock-stop escalation.

    Parameters
    ----------
    kind : str
        Human label of the deadline armed for the read that stopped
        (``'wall-clock budget'`` | ``'heartbeat-idle backstop'`` |
        ``'max-total-stopped cap'``).
    limit : float
        The configured number *kind* names, in seconds.
    elapsed : float
        Wall seconds since the clock-stop loop started, measured AT THE STOP
        (not at the top of the loop iteration).
    remaining : float
        Seconds the armed deadline still had left AT THE STOP.  ``<= 0``
        means it genuinely fired.

    Returns
    -------
    str
        A colon-free reason string, either attributed
        (``f'{kind} ({limit:.0f}s), wall time {elapsed:.1f}s'`` — byte-
        identical to the pre-task-3806 shape) or unattributed.
    """
    slack = _clock_stop_attribution_slack(limit)
    if remaining <= slack and limit <= elapsed + slack:
        return f'{kind} ({limit:.0f}s), wall time {elapsed:.1f}s'
    # Loud, not just honest in the string (scope item 2): logged here, the
    # one place attribution is decided, so no future stop site can skip it.
    # Never logged on the attributed branch — that path already reports via
    # the returned message, and warning on every ordinary timeout would
    # drown the anomaly this guard exists to catch.
    logger.warning(
        'clock-stop attribution refused - armed %s (%.0fs) still had %.1fs left '
        'when the read stopped at wall time %.1fs; reporting the stop as '
        'unattributed (external or aggregate deadline) rather than blaming a '
        'budget that did not elapse',
        kind, limit, remaining, elapsed,
    )
    return (
        f'unattributed stop (external or aggregate deadline) - armed {kind} '
        f'had {remaining:.1f}s left, limit {limit:.0f}s, wall time {elapsed:.1f}s'
    )


def _scope_launch_argv(
    scope_unit: str,
    slice_name: str | None,
    cpu_weight: int | None,
    memory_properties: tuple[str, ...] = (),
) -> list[str]:
    """The systemd-run prefix for a verify scope. *slice_name* is the project's
    parent cgroup (contract: docs/cgroup-slice-topology.md; None leaves the
    scope in the user manager's default slice); CPUWeight is the between-cgroup
    share (nice only orders threads inside the scope), and *memory_properties*
    are the scope's memory limits (an empty tuple adds none)."""
    argv = [
        'systemd-run', '--user', '--scope', '--quiet', '--collect',
        f'--unit={scope_unit}',
    ]
    if slice_name is not None:
        argv.append(f'--slice={slice_name}')
    if cpu_weight is not None:
        argv += ['-p', f'CPUWeight={cpu_weight}']
    for prop in memory_properties:
        argv += ['-p', prop]
    return argv


async def _reap_command_subtree(
    proc: asyncio.subprocess.Process | None,
    pgid: int | None,
    scope_unit: str | None,
    capture: CommandCapture | None = None,
) -> None:
    """Kill a spawned verify command's whole subtree: its launch scope and every
    scope its session moved into
    (orchestrator/src/orchestrator/relocated_scopes.py::relocated_scopes), which
    reaps process-group escapes, then its spawn process group as the backstop.

    Discovery runs first, while the leader still proves ownership, and never
    costs the kills: a failure finds nothing, and a cancellation during it
    still kills the launch scope and the process group before propagating.

    A *capture* reads the live launch scope's counters just before the kills,
    naming the scopes discovery found.

    A no-op when the spawn never returned a process: either it failed before
    any scope existed, or it was interrupted and asyncio's spawn cleanup
    already killed the child."""
    if proc is None:
        return
    relocated: frozenset[str] = frozenset()
    try:
        relocated = await _discover_relocated_scopes(proc, scope_unit)
    finally:
        if capture is not None:
            with contextlib.suppress(Exception):
                capture.read_before_kill(relocated)
        launched = [] if scope_unit is None else [scope_unit]
        for unit in [*launched, *sorted(relocated)]:
            await _kill_cgroup_scope(unit)
        if pgid is not None:
            await terminate_process_group(proc, pgid, grace_secs=5.0)


async def _discover_relocated_scopes(
    proc: asyncio.subprocess.Process, scope_unit: str | None
) -> frozenset[str]:
    try:
        relocated = await relocated_scopes(proc, launched_in=scope_unit)
    except Exception:
        logger.warning(
            'verify command pid %d: finding the scopes it moved into failed; '
            'reaping only its launch scope and process group',
            proc.pid, exc_info=True,
        )
        return frozenset()
    if relocated:
        logger.info(
            'verify command pid %d moved into scopes %s; killing them too',
            proc.pid, sorted(relocated),
        )
    return relocated


class ScopeLaunchRefused(NamedTuple):
    """The triple ``_run_cmd`` returns when its systemd-run scope launcher exited
    without exec'ing the command; *output* is the launcher's own. The leg never
    started, so ``classify_leg`` makes it ENV_TRANSIENT."""

    rc: int
    output: str
    timed_out: bool = False


def _exited_outcome(
    rc: int, output: str, handshake: ScopeLaunchHandshake | None,
) -> tuple[int, str, bool]:
    if rc != 0 and handshake is not None and handshake.launcher_exited_before_exec():
        return ScopeLaunchRefused(rc, output)
    return rc, output, False


def _launch_scope_unit(use_cgroup_scope: bool, scope_tag: str | None) -> str | None:
    """The scope unit ``_run_cmd`` launches its command in; ``None`` runs it unscoped.

    The tag is refused whether or not ``systemd-run`` is on PATH, so a missing
    or malformed tag never hides behind a host without it.
    """
    if not use_cgroup_scope:
        return None
    if scope_tag is None:
        raise ValueError(
            'use_cgroup_scope=True needs a scope_tag '
            '(shared/src/shared/verify_scope_tag.py::scope_tag_for)'
        )
    unit = _verify_scope_name(scope_tag)
    return unit if shutil.which('systemd-run') is not None else None


async def _run_cmd(
    cmd: str,
    cwd: Path,
    timeout: float,
    env: dict[str, str] | None = None,
    log_path: 'Path | None' = None,
    *,
    use_cgroup_scope: bool = False,
    scope_tag: str | None = None,
    slice_name: str | None = None,
    cpu_weight: int | None = None,
    memory_properties: tuple[str, ...] = (),
    clock_stop: ClockStopConfig | None = None,
    defect_plugin: bool = False,
    capture: CommandCapture | None = None,
) -> tuple[int, str, bool]:
    """Run a shell command, return (returncode, combined output, timed_out).

    The triple is a ``ScopeLaunchRefused`` when the scope launcher exited
    without ever starting the command (``scope_launch_handshake.py``).

    A scoped command with a *capture* records its C4 resources
    (``orchestrator/src/orchestrator/verify_command_resources.py``).

    When *env* is non-None, it is merged on top of ``os.environ`` and passed
    to the subprocess so callers can inject build accelerators like
    ``RUSTC_WRAPPER=sccache`` without mutating the parent process's env.

    When *use_cgroup_scope* is True, *scope_tag*
    (``shared/src/shared/verify_scope_tag.py::scope_tag_for``) is required and
    checked before anything spawns. If ``systemd-run`` is available, the
    command is launched inside a transient systemd ``--user --scope`` (its own
    cgroup) so any abnormal exit after the spawn (a timeout, a cancel, or
    another exception such as a log-write ``OSError``) reaps the WHOLE subtree
    by cgroup (``_kill_cgroup_scope``), regardless of process-group escapes — e.g. an
    inner GNU ``timeout`` that setpgid'd cargo into a separate group, which
    defeats the ``killpg``-on-spawn-pgid fallback and was the leak that let a
    defeated post-merge verify strand live ``cargo`` for up to 30 minutes.
    A scope the command moves itself into (a nested ``systemd-run --scope``)
    is reaped too, found by the command's session (``_reap_command_subtree``).
    Falls back to the plain ``start_new_session`` + ``killpg`` path when the
    flag is off or ``systemd-run`` is missing, so the default behaviour and the
    existing test suite are unchanged. When *cpu_weight* is not None the scope
    is created with ``-p CPUWeight=<cpu_weight>``; None omits the property
    (systemd default). ``--slice=<slice_name>`` places the scope under the
    project slice, and None omits it. Each *memory_properties* entry is added as
    ``-p <entry>``; the default ``()`` adds none.

    When *log_path* is provided, subprocess output is streamed (read in 4 KiB
    chunks and flushed) to that file as it arrives, so a timeout-killed child
    leaves the partial buffer on disk instead of producing a 0-byte file.  The
    accumulated buffer is also returned via the second tuple slot, identical
    to the legacy ``proc.communicate()`` contract.  When *log_path* is None
    no file is created.

    When *clock_stop* is provided AND *log_path* is not None, the streamed
    path uses a marker-aware state machine instead of the single
    ``asyncio.wait_for``.  The loop recognises the configured STOP /
    HEARTBEAT / START marker family and EXCLUDES the declared admission-wait
    span from *timeout* (the wall-clock deadline is shifted forward by the
    stopped duration on START).  A heartbeat-idle backstop fires if no
    heartbeat arrives within ``clock_stop.heartbeat_idle_max`` seconds of
    the last STOP or HEARTBEAT.  Any deadline breach raises ``TimeoutError``,
    which the existing kill path catches (``timed_out=True → infra_timeout``).
    The returned message's reason is computed by ``_clock_stop_reason`` AT
    THE MOMENT OF THE STOP (task 3806) rather than pre-formatted per
    iteration, and is attribution-checked: it names the deadline that armed
    the read only when the measured elapsed and remaining time are
    consistent with it, otherwise it reports the stop as unattributed.

    *timeout* is measured from launch: time spent spawning the subprocess
    counts against it, so a command whose result has not been collected
    *timeout* seconds after ``_run_cmd`` began launching it is reported timed
    out however long the spawn took.  It is measured on the running event
    loop's clock, the clock that enforces the asyncio timers armed from it —
    ``time.monotonic()`` on the default loop (pinned by
    test_verify_clock_stop.py::TestRunCmdBudgetOnLoopClock).

    ``PYTHONUNBUFFERED=1`` is unconditionally injected into the subprocess env
    so that python children (pytest, ruff, pyright via uv) flush their stdout
    per-line — necessary for the partial-log invariant under heavy buffering.
    """
    scope_unit = _launch_scope_unit(use_cgroup_scope, scope_tag)
    # PYTHONUNBUFFERED is the cheap-but-decisive lever: without it pytest's
    # progress dots stay in stdio buffers and never reach our streaming loop,
    # so a hanging subprocess produces an opaque ``Command timed out after …``
    # cause hint with no actionable signal.
    # Build the target subprocess env through
    # orchestrator/src/orchestrator/verify.py::_target_subprocess_env, the one
    # home of what that env scrubs, injects and overlays, so the TARGET's `uv`
    # resolves the TARGET's .venv, never dark-factory/.venv (the 2026-05-29
    # ghost-venv coupling), and the caller overlay (`env`) still wins.
    # `cwd` doubles as the ruff-cache anchor (task 3922): <cwd>/.ruff_cache
    # terminates ruff's cache walk-up at the subprocess cwd instead of letting it
    # escape into the parent checkout's shared .ruff_cache.  Both spawn branches
    # below read this same dict, so the one thread-through covers systemd-run
    # --scope and the plain create_subprocess_shell path alike.
    #
    # The anchor is the SUBPROCESS cwd, which is not always the worktree ROOT:
    # `_run_segmented` spawns each segment of a `cd X && …` chain under
    # `worktree / segment.cwd_rel`, so a segmented leg anchors the cache at that
    # SUBDIRECTORY.  Said precisely rather than rounded off to "the worktree
    # root", because the two differ exactly where this repo's own root
    # test_command lives (`cd shared && … && cd ../escalation && …`).  What the
    # difference does and does not cost, measured rather than assumed:
    #   - The BOUNDARY property is unconditional either way — `verify_cmd` refuses
    #     a chain whose accumulated cwd leaves the worktree, so a segment cwd is
    #     always inside it and the cache can never reach the parent checkout.
    #     That, not the exact directory, is what task 3922 is about.
    #   - The cost is fragmentation: a segmented leg keeps one cache per segment
    #     directory instead of one per worktree.  Segments lint DISJOINT package
    #     directories, so there is little cross-segment reuse to lose.
    #   - The stray dirs are inert: ruff writes a `.gitignore` containing `*` into
    #     every cache dir it creates (verified — `.ruff_cache/.gitignore` in this
    #     checkout), so a per-segment dir is self-ignoring and can never be staged
    #     by the lane's `git add -A`.
    # Pinned by test_verify_ruff_config_boundary.py::
    # test_segmented_chain_anchors_each_segment_at_its_own_cwd — kept on one
    # line so the name greps.
    subprocess_env: dict[str, str] = _target_subprocess_env(
        env, worktree=cwd, defect_plugin=defect_plugin,
    )

    proc = None
    pgid: int | None = None
    handshake: ScopeLaunchHandshake | None = None
    watcher: asyncio.Task[None] | None = None
    # Populated by the clock-stop loop, via _clock_stop_reason evaluated AT
    # THE STOP (task 3806), before raising TimeoutError — so the except
    # handler can emit a message with the real elapsed wall time and, when
    # consistent with what genuinely elapsed, which deadline fired.
    _cs_timeout_msg: list[str] = []

    clock = asyncio.get_running_loop().time
    launched_at = clock()
    wall_deadline = launched_at + timeout
    try:
        if scope_unit is not None:
            # Launch inside a transient --user scope (its own cgroup) so a
            # timeout/cancel can reap the WHOLE subtree by cgroup.  --scope runs
            # bash as a direct child of systemd-run, inheriting our cwd/env and
            # forwarding stdio to our pipe; --collect auto-removes the scope when
            # it exits (no unit leak on the normal-completion path).
            handshake = ScopeLaunchHandshake()
            if capture is not None:
                capture.launched(scope_unit)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *_scope_launch_argv(scope_unit, slice_name, cpu_weight, memory_properties),
                    '/bin/bash', '-c',
                    handshake.payload(cmd if capture is None else capture.wrap(cmd)),
                    cwd=str(cwd),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=subprocess_env,
                    start_new_session=True,
                    pass_fds=handshake.pass_fds,
                )
            finally:
                handshake.release_writer()
            if capture is not None:
                watcher = asyncio.create_task(
                    watch_relocations(proc, launched_in=scope_unit, capture=capture)
                )
        else:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                cwd=str(cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                executable='/bin/bash',
                env=subprocess_env,
                start_new_session=True,
            )
        # Capture pgid at spawn; start_new_session guarantees pgid == pid.
        pgid = proc.pid

        if log_path is None:
            stdout, _ = await asyncio.wait_for(
                proc.communicate(), timeout=wall_deadline - clock(),
            )
            rc = proc.returncode if proc.returncode is not None else 1
            return _exited_outcome(rc, stdout.decode(errors='replace'), handshake)

        # Streamed path: chunked read + per-chunk flush so the kill on timeout
        # cannot strand the partial output in kernel buffers.  The ``with``
        # block guarantees the FD closes even when wait_for/CancelledError
        # unwinds through the outer try; the close happens before the except
        # handler runs, which is exactly what we want.
        buf = bytearray()
        with open(log_path, 'wb') as log_fh:
            assert proc.stdout is not None
            if clock_stop is None:
                # ── Legacy streamed path (unchanged) ────────────────────────
                async def _stream() -> None:
                    assert proc is not None and proc.stdout is not None
                    while True:
                        chunk = await proc.stdout.read(4096)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        log_fh.write(chunk)
                        log_fh.flush()
                    await proc.wait()

                await asyncio.wait_for(_stream(), timeout=wall_deadline - clock())
            else:
                # ── Marker-aware clock-stop loop (task 1916) ────────────────
                # State machine: RUNNING enforces a wall-clock deadline that
                # is shifted forward by each STOP→START span so admission
                # waits are excluded.  STOPPED enforces a heartbeat-idle
                # backstop; any deadline breach raises TimeoutError → existing
                # kill path → timed_out=True.  Raw bytes are written verbatim
                # to log_fh/buf (byte-identical on-disk log).  A SEPARATE
                # line_buf decodes complete lines for marker scanning without
                # disturbing the raw stream.
                _CS_RUNNING = 'running'
                _CS_STOPPED = 'stopped'
                state = _CS_RUNNING
                # Wall-clock deadline: launch + timeout, shifted forward on each
                # STOP→START transition by the duration of the stopped span.
                deadline = wall_deadline
                stop_entered: float = 0.0
                idle_deadline: float = 0.0
                # Cumulative stopped time across all completed stop/start cycles
                # (step-10: max_total_secs cap).
                total_stopped: float = 0.0
                line_buf = bytearray()
                # Which deadline is armed for the CURRENT read: a human label
                # (_cs_kind) plus the configured number it names (_cs_limit).
                # Recomputed at the top of every iteration (overwritten each
                # iteration, like the loop's other deadline bookkeeping).  The
                # actual reason STRING is built once, AT THE STOP, by
                # _clock_stop_reason (task 3806) — not pre-formatted here — so
                # it can be attribution-checked against what really elapsed
                # instead of trusted blindly.  See _clock_stop_reason.
                _cs_kind = 'wall-clock budget'
                _cs_limit = timeout

                while True:
                    now = clock()
                    if state == _CS_RUNNING:
                        read_timeout = deadline - now
                        _cs_kind = 'wall-clock budget'
                        _cs_limit = timeout
                    else:  # _CS_STOPPED
                        read_timeout = idle_deadline - now
                        _cs_kind = 'heartbeat-idle backstop'
                        _cs_limit = clock_stop.heartbeat_idle_max
                        # max_total_secs cap (step-10): when > 0, also bound
                        # the read timeout by the remaining total-stopped budget
                        # so we don't stay STOPPED past the cumulative cap.
                        if clock_stop.max_total_secs > 0:
                            cumulative = total_stopped + (now - stop_entered)
                            remaining_total = clock_stop.max_total_secs - cumulative
                            if remaining_total < read_timeout:
                                read_timeout = remaining_total
                                _cs_kind = 'max-total-stopped cap'
                                _cs_limit = clock_stop.max_total_secs

                    # Absolute deadline armed for THIS read.  Uniformly
                    # represents whichever clock binds — it already folds in
                    # the START-shifted wall-clock `deadline`, `idle_deadline`,
                    # and the max-total narrowing — so a single comparison
                    # against the stop time attributes all three kinds
                    # (task 3806; see _clock_stop_reason).
                    _cs_armed = now + read_timeout

                    if read_timeout <= 0:
                        t_stop = clock()
                        _cs_timeout_msg.append(_clock_stop_reason(
                            kind=_cs_kind, limit=_cs_limit,
                            elapsed=t_stop - launched_at, remaining=_cs_armed - t_stop,
                        ))
                        raise TimeoutError()

                    try:
                        chunk = await asyncio.wait_for(
                            proc.stdout.read(4096),
                            timeout=read_timeout,
                        )
                    except TimeoutError:
                        t_stop = clock()
                        _cs_timeout_msg.append(_clock_stop_reason(
                            kind=_cs_kind, limit=_cs_limit,
                            elapsed=t_stop - launched_at, remaining=_cs_armed - t_stop,
                        ))
                        raise

                    if not chunk:
                        # EOF: process finished; wait for exit code within
                        # remaining wall-clock budget (fast in practice).
                        now = clock()
                        wait_budget = max(5.0, deadline - now)
                        await asyncio.wait_for(proc.wait(), timeout=wait_budget)
                        break

                    # Write raw bytes verbatim (byte-identical on-disk log).
                    buf.extend(chunk)
                    log_fh.write(chunk)
                    log_fh.flush()

                    # Scan complete lines for clock-stop markers.  Split on
                    # '\n' in one pass (O(n) per chunk) rather than the
                    # index+re-slice loop that is O(n^2) when a chunk contains
                    # many newlines.  The last element is a partial line (no
                    # trailing newline yet) and becomes the new line_buf.
                    line_buf.extend(chunk)
                    parts = line_buf.split(b'\n')
                    line_buf = bytearray(parts[-1])
                    for line_bytes in parts[:-1]:
                        line = line_bytes.decode(errors='replace')
                        marker = _match_clock_marker(line, clock_stop)
                        if marker is None:
                            continue

                        now = clock()
                        if state == _CS_RUNNING:
                            if marker == 'stop':
                                state = _CS_STOPPED
                                stop_entered = now
                                idle_deadline = now + clock_stop.heartbeat_idle_max
                        else:  # _CS_STOPPED
                            if marker in ('heartbeat', 'stop'):
                                # Heartbeat (or duplicate STOP) resets idle backstop.
                                idle_deadline = now + clock_stop.heartbeat_idle_max
                            elif marker == 'start':
                                # Resume: shift wall-clock deadline forward by
                                # the duration of this stopped span; accumulate
                                # total_stopped for the max_total_secs cap.
                                stopped_duration = now - stop_entered
                                total_stopped += stopped_duration
                                deadline += stopped_duration
                                state = _CS_RUNNING

        rc = proc.returncode if proc.returncode is not None else 1
        return _exited_outcome(rc, buf.decode(errors='replace'), handshake)
    except TimeoutError:
        await _reap_command_subtree(proc, pgid, scope_unit, capture)
        if _cs_timeout_msg:
            # Clock-stop path: include actual wall time and which deadline
            # fired so infra_timeout incidents are distinguishable in the
            # verify log.  [-1] (not [0]): intent-correct if a future nested
            # handler ever appends more than once (task 3806).
            return 1, f'Command clock-stop timed out ({_cs_timeout_msg[-1]}): {cmd}', True
        return 1, f'Command timed out after {timeout}s: {cmd}', True
    except asyncio.CancelledError:
        await _reap_command_subtree(proc, pgid, scope_unit, capture)
        raise
    except Exception as e:
        await _reap_command_subtree(proc, pgid, scope_unit, capture)
        return 1, f'Command failed: {e}', False
    finally:
        if handshake is not None:
            handshake.close()
        if watcher is not None:
            watcher.cancel()
            await asyncio.wait({watcher})


_CHAIN_BUDGET_EXHAUSTED = 'chain wall-clock budget exhausted before this segment started'


def _segments_red_only_from_scope_launch_refusal(segments: list[dict]) -> bool:
    """Whether a segmented leg's every red is a refused scope launch: at least
    one segment refused, and every other segment passed."""
    return any(seg['scope_launch_refused'] for seg in segments) and all(
        seg['scope_launch_refused'] or seg['status'] == 'passed' for seg in segments
    )


async def _run_segmented(
    segments: 'list[ChainSegment]',
    *,
    run_one: 'Callable[[str, Path, float, str], Awaitable[tuple[int, str, bool]]]',
    worktree: Path,
    budget_secs: float,
    now: 'Callable[[], float] | None' = None,
) -> 'tuple[int, str, bool, list[dict]]':
    """Run EVERY segment of a decomposed `&&` chain — no short-circuit.

    **Running every segment, rather than stopping at the first red, is the
    whole point of task 3338.** A later "optimisation" that reintroduces the
    short-circuit is not a speed-up; it is a reintroduction of the defect
    esc-3062-2 reports, and
    ``test_verify_segmented_fallback.TestRunSegmentedRunsEverySegment`` is what
    should catch it.

    The defect: the fallback verify runs the fleet-wide `&&` chain as one
    ``/bin/bash -c`` string, so an unrelated earlier subproject's red makes the
    SHELL skip every later clause — including the one a task's own assigned
    files live in. The orchestrator sees a single rc and cannot tell "skipped"
    from "passed", so the triaging agent's job becomes proving an unrelated
    red is unrelated instead of reading its own result.

    Returns ``(rc, output, timed_out, segments)`` where:

    * ``rc`` is the FIRST non-zero segment rc, else 0 — deliberately the same
      number the shell's `&&` chain would have returned, so every downstream rc
      consumer keeps reading what it read before. Running the later segments
      buys information, never leniency.
    * ``timed_out`` is true if a segment ACTUALLY timed out at a point the old
      `&&` chain would have reached (nothing red before it), or — only when no
      segment produced a genuine red — if the shared budget left some segment
      unrun. Both halves are conditional on there being no earlier red, because
      raising the flag on top of a real failure relabels that failure
      `infra_timeout`; see the loop's ``chain_broken`` guard and the comment on
      the return statement.
    * ``segments`` is one flat JSON-native dict per segment
      (index/label/cwd/cmd/status/rc/timed_out/duration_secs/skip_reason/
      scope_launch_refused, the last True when *run_one* returned a
      ``ScopeLaunchRefused``; ``run_verification`` adds each segment's ``xdist`` at its call site),
      which rides on ``CheckRun.segments`` into the persisted
      ``.task/verify/attempt-N[.<prefix>].summary.json`` (via ``to_dict`` ->
      ``_build_summary_payload``'s per-command entries) and into the aggregated
      ``.log`` text.

    *run_one* is INJECTED rather than calling ``_run_cmd`` directly, so this
    aggregator is unit-testable with a recording fake and spawns no
    subprocesses. Its production binding wraps ``_run_cmd`` with the caller's
    per-segment cpu-governance, nice prefix and streamed log path.

    *now* defaults to the running event loop's clock, the one ``_run_cmd``
    measures each segment's budget on, so the chain budget and the segment
    budgets it hands out are read off one clock (pinned by
    test_verify_chain_budget_on_loop_clock.py).
    """
    if now is None:
        now = asyncio.get_running_loop().time
    results: list[dict] = []
    first_nonzero = 0
    any_timed_out = False
    any_not_run = False
    # True once a segment has produced the result that would have STOPPED the
    # old `&&` chain (non-zero rc, or a timeout). Everything after that point is
    # information the shell never had; see the `any_timed_out` guard below.
    chain_broken = False
    blocks: list[str] = []
    deadline = now() + budget_secs

    for index, segment in enumerate(segments, start=1):
        remaining = deadline - now()
        if remaining <= 0:
            # Budget gone. Record this segment and every one after it as
            # NOT RUN without spawning anything: `rc=None` (never 0) is the
            # unconflatable encoding — a segment that never ran must be
            # structurally impossible to read as a pass.
            any_not_run = True
            results.append({
                'index': index,
                'label': segment.label,
                'cwd': segment.cwd_rel,
                'cmd': segment.command,
                'status': 'not_run',
                'rc': None,
                'timed_out': False,
                'duration_secs': 0.0,
                'skip_reason': _CHAIN_BUDGET_EXHAUSTED,
                'scope_launch_refused': False,
            })
            blocks.append(_segment_output_block(results[-1], len(segments), ''))
            continue
        started = now()
        result = await run_one(
            segment.command,
            worktree / segment.cwd_rel,
            remaining,
            segment.label,
        )
        rc, out, seg_timed_out = result
        duration = now() - started
        if seg_timed_out:
            status = 'timed_out'
        elif rc != 0:
            status = 'failed'
        else:
            status = 'passed'
        if not chain_broken:
            # A timeout only counts as a GENUINE timeout when the old `&&`
            # chain would actually have reached this segment — i.e. nothing
            # before it already went red. Past the first red, every segment is
            # running on a deadline the earlier segments have already eaten
            # into (`remaining = deadline - now()`, never the full budget), so
            # the dominant way a late segment reports `timed_out=True` is
            # SHARED-BUDGET exhaustion mid-flight, not a hang of its own. That
            # is the same fact `not_run` encodes one segment later, and it must
            # be treated the same way: as budget exhaustion, which never
            # outranks a real red. Letting it through here would reintroduce
            # exactly the `infra_timeout` relabelling the return-statement
            # comment below exists to prevent — through the unconditional flag
            # rather than the synthetic one. Pinned by
            # `test_a_red_segment_then_a_deadline_bound_timeout_is_a_test_failure`.
            any_timed_out = any_timed_out or seg_timed_out
        if seg_timed_out or rc != 0:
            chain_broken = True
        if rc != 0 and first_nonzero == 0:
            first_nonzero = rc
        results.append({
            'index': index,
            'label': segment.label,
            'cwd': segment.cwd_rel,
            'cmd': segment.command,
            'status': status,
            'rc': rc,
            'timed_out': seg_timed_out,
            'duration_secs': duration,
            'skip_reason': None,
            'scope_launch_refused': isinstance(result, ScopeLaunchRefused),
        })
        blocks.append(_segment_output_block(results[-1], len(segments), out))

    # A genuine red outranks the synthetic not-run rc: the cause_hint a
    # triaging agent needs is the real failure, not the budget. But a
    # green-so-far run with unrun segments is NEVER green — reporting 0 would
    # claim a fleet-wide pass on the strength of whatever happened to fit.
    rc_total = first_nonzero or (1 if any_not_run else 0)
    # The SYNTHETIC not-run timeout flag is raised only when there is no genuine
    # red to report. `verify_classify.classify_failure`'s guard 2 (`if
    # timed_out: return INFRA_TIMEOUT`) wins over EVERY output pattern, so
    # raising it unconditionally on budget exhaustion would relabel a real test
    # failure as a timeout — and `VerifyAttempt.pure_timeout_failure` (whose
    # `all(c.rc == 0 or c.timed_out ...)` clause a rc!=0 + timed_out=True check
    # satisfies) would then re-run the whole thing `max_retries` times at a full
    # budget each and route it to infra-hold instead of to the debugger.
    #
    #   * A genuine non-timeout failure keeps its `test_failure` classification.
    #     Nothing is silently greened by dropping the flag: the unrun segments
    #     stay fully visible via `CheckRun.segments` (`status='not_run'`,
    #     `rc=None`, non-empty `skip_reason`), via the NOT RUN output blocks and
    #     roster lines, and via run_verification's `| segments not run: <labels>`
    #     cause_hint suffix. Only the CLASSIFICATION changes, and only toward
    #     the truth.
    #   * A green-so-far-but-truncated run still reports rc!=0 AND
    #     timed_out=True — that is the case this synthetic flag exists for, and
    #     it classifies as `infra_timeout` (retryable) exactly as a single-chain
    #     timeout does today, leaving the retry/env-recovery machinery untouched.
    #   * A segment that ACTUALLY hit its wall clock BEFORE anything went red
    #     still forces `timed_out=True` through `any_timed_out` — including the
    #     lone-hang case (segment 1 wedges on the full budget), which stays
    #     `infra_timeout` exactly as the single `&&` chain reported it. Only a
    #     timeout in a segment the shell would never have reached is folded
    #     away, because past the first red that flag reports the shared budget,
    #     not a hang; see the `chain_broken` guard in the loop above.
    #
    # Load-bearing, not an edge case: removing the `&&` short-circuit (the whole
    # point of task 3338) makes budget exhaustion strictly MORE likely, since
    # all 8 segments now always run where the shell previously stopped at the
    # first red — and the measured fleet-chain floor
    # (tests/scripts/test_fallback_verify_config.py::MEASURED_FLEET_SEGMENT_SECS)
    # is a lower bound, not the whole chain. So red-plus-exhausted is the
    # COMMON shape of a red fallback verify. Under the old `&&` chain the shell
    # short-circuited at the red and the check finished fast with
    # rc=1/timed_out=False/`test_failure`; without this conditional, segmenting
    # would be a regression against that baseline. Pinned as a pair by
    # test_verify_segmented_fallback's
    # `test_a_red_segment_before_the_deadline_still_wins_the_rc` and
    # `test_a_green_so_far_run_whose_tail_is_unrun_still_reports_timed_out`.
    timed_out_total = any_timed_out or (any_not_run and first_nonzero == 0)
    output = '\n'.join(_segment_roster(results) + blocks)
    return rc_total, output, timed_out_total, results


# Roster status words, chosen to be INERT to `_extract_cause_hint`'s ladder and
# `verify_classify.classify_failure`'s scanners: no `FAILED`, no `ERROR`, no
# `error:`, no tool-specific token. Paired with the `#` line prefix, that is
# what stops the roster from shadowing the genuine failing segment's hint.
# `test_verify_segmented_fallback.TestRunSegmentedRoster` pins it — an edit
# that "improves" this wording MUST re-run
# `test_roster_is_inert_to_the_cause_hint_and_category_scanners`.
_ROSTER_STATUS_WORDS = {
    'passed': 'ok',
    'failed': 'RED',
    'timed_out': 'TIMED OUT',
    'not_run': 'NOT RUN',
}


def _segment_roster(results: 'list[dict]') -> 'list[str]':
    """One `#`-prefixed line per segment: index, label, status, rc, duration.

    Leads the combined output so a reader hits the whole picture FIRST, rather
    than after scrolling six subprojects of pytest chatter. This is what turns
    the triaging agent's job from "prove this unrelated red is unrelated" into
    "read your own segment's line" — the human-time cost esc-3062-2 is about.
    """
    total = len(results)
    lines = []
    for entry in results:
        word = _ROSTER_STATUS_WORDS.get(entry['status'], entry['status'])
        if entry['status'] == 'not_run':
            detail = f' — {entry["skip_reason"]}'
        else:
            detail = f' (rc={entry["rc"]}, {entry["duration_secs"]:.1f}s)'
        lines.append(
            f'# [{entry["index"]}/{total}] {entry["label"]}  cwd={entry["cwd"]}  '
            f'{word}{detail}',
        )
    return lines


def _segment_output_block(entry: dict, total: int, out: str) -> str:
    """One delimited output block for a segment, headed by its own facts.

    The header names index/label/cwd/rc so a reader scrolling a concatenated
    multi-subproject log can always tell which subproject the surrounding lines
    came from — the thing a single `&&`-chained blob cannot say.

    A `not_run` segment gets an explicit NOT RUN body saying its result is
    UNKNOWN — not a pass. Its wording is deliberately inert to
    ``_extract_cause_hint``'s ladder and ``classify_failure``'s scanners (no
    `FAILED`, no `^error: `, no `^ERROR: `), so it can never shadow the real
    failing segment's hint.
    """
    header = (
        f'{_SEGMENT_BLOCK_HEADER_LEAD}{entry["index"]}/{total} [{entry["label"]}] '
        f'cwd={entry["cwd"]} rc={entry["rc"]} status={entry["status"]} '
        f'({entry["duration_secs"]:.1f}s) ====='
    )
    if entry['status'] == 'not_run':
        body = (
            f'  NOT RUN: {entry["skip_reason"]}.\n'
            '  This segment produced no result. Its outcome is unknown — '
            'unknown is not a pass.'
        )
        return f'{header}\n{body}'
    return f'{header}\n{out}'


# Marker file that records a worktree has completed at least one non-timeout verify.
_VERIFY_WARM_MARKER = 'verify_warmed'


def _warm_marker_name(module_prefix: str | None) -> str:
    """Return the marker filename for the given module prefix.

    When *module_prefix* is ``None`` the shared worktree marker is used
    (``verify_warmed``).  When a prefix is provided the marker is scoped to
    that subproject (``verify_warmed_<safe_prefix>``), preventing a successful
    subproject A from hiding a cold-build need for concurrently-run subproject B.
    Path separators and spaces are replaced with underscores.
    """
    if module_prefix is None:
        return _VERIFY_WARM_MARKER
    safe = module_prefix.replace('/', '_').replace(' ', '_')
    return f'{_VERIFY_WARM_MARKER}_{safe}'


def _is_verify_cold(worktree: Path, module_prefix: str | None = None) -> bool:
    """Return True when *worktree* has never completed a non-timeout verify.

    A worktree is considered cold when its ``.task/`` scratch directory exists
    but the ``verify_warmed`` marker inside it does not.  Paths without
    ``.task/`` (e.g., the project root used by review checkpoints) are treated
    as warm so that review-checkpoint verifies always use the standard timeout.

    When *module_prefix* is provided the check uses a per-subproject marker
    (``verify_warmed_{prefix}``), so one subproject completing successfully
    does not falsely warm-classify a concurrently-run sibling subproject.
    """
    task_dir = worktree / '.task'
    if not task_dir.is_dir():
        return False
    return not (task_dir / _warm_marker_name(module_prefix)).exists()


def _mark_verify_warm(worktree: Path, module_prefix: str | None = None) -> None:
    """Atomically mark *worktree* as warm by touching the verify_warmed marker.

    No-op when ``.task/`` is absent — we never create the scratch directory
    from within the verify path.  Idempotent (``exist_ok=True``).

    When *module_prefix* is provided the per-subproject marker is touched
    (``verify_warmed_{prefix}``) rather than the shared worktree marker.
    """
    task_dir = worktree / '.task'
    if not task_dir.is_dir():
        return
    marker_path = task_dir / _warm_marker_name(module_prefix)
    try:
        marker_path.touch(exist_ok=True)
    except OSError as exc:
        if _is_infra_oserror(exc):
            raise VerifyInfraError(phase='warm_marker', errno=exc.errno) from exc
        # Non-infra OSError — the warm marker is advisory; a passing verify
        # must not be sunk by a failed marker write.  Log and swallow.
        # Precedent: _write_run_log / _persist_attempt_logs do the same.
        logger.warning(
            'verify warm marker write failed (non-infra, swallowed): %s: %s',
            marker_path,
            exc,
        )
        return
    logger.debug('verify warm marker set: %s', marker_path)


def _resolve_verify_timeout(
    config: OrchestratorConfig,
    module_config: ModuleConfig | None,
    *,
    is_cold: bool,
    is_merge_verify: bool = False,
) -> float:
    """Return the effective per-command verify timeout.

    When *is_cold* is False (warm cache), the warm timeout is returned:
    ``module_config.verify_command_timeout_secs`` takes precedence over
    ``config.verify_command_timeout_secs``.

    When *is_cold* is True (first verify in a fresh worktree), the cold
    timeout is resolved via the cascade:
      0. ``config.merge_verify_cold_command_timeout_secs`` (if set AND
         *is_merge_verify* is True) — merge-verify-specific cold budget;
         wins before the per-module and general cold knobs.
      1. ``module_config.verify_cold_command_timeout_secs`` (if set)
      2. ``config.verify_cold_command_timeout_secs`` (if set)
      3. The warm timeout computed above (fallback when cold knob is unset
         at every level — preserves existing behaviour for deployments that
         don't configure the cold window).

    *is_merge_verify* only affects the cold track; for warm resolves (or
    when ``config.merge_verify_cold_command_timeout_secs`` is None) the
    resolver falls through to the existing cascade unchanged.
    """
    # Warm track: module override wins over top-level.
    warm: float
    if module_config is not None and module_config.verify_command_timeout_secs is not None:
        warm = module_config.verify_command_timeout_secs
    else:
        warm = config.verify_command_timeout_secs

    if not is_cold:
        return warm

    # Cold track: merge-verify budget wins first, then cascade module → top → warm.
    if is_merge_verify and config.merge_verify_cold_command_timeout_secs is not None:
        return config.merge_verify_cold_command_timeout_secs
    if module_config is not None and module_config.verify_cold_command_timeout_secs is not None:
        return module_config.verify_cold_command_timeout_secs
    if config.verify_cold_command_timeout_secs is not None:
        return config.verify_cold_command_timeout_secs
    return warm


def merge_verify_command_budget_secs(
    config: OrchestratorConfig, module_configs: list[ModuleConfig],
) -> float:
    """The longest per-command timeout a merge verify of *module_configs* can be granted.

    The max of :func:`_resolve_verify_timeout`'s warm and merge-cold resolutions
    over the global fallback and every module the merge verify covers, so it is
    never shorter than the command timeout that would actually kill the verify.
    Consumer: the restart drain's in-flight deadlines (task 5371).
    """
    covered: list[ModuleConfig | None] = [
        None, *verify_plan.effective_merge_module_configs(config, module_configs),
    ]
    return max(
        _resolve_verify_timeout(config, module, is_cold=is_cold, is_merge_verify=True)
        for module in covered
        for is_cold in (False, True)
    )


def _resolve_concurrent_verify(
    config: OrchestratorConfig,
    module_config: ModuleConfig | None,
) -> bool:
    """Return whether test/lint/type should run concurrently.

    Module override wins over top-level config.
    """
    if module_config is not None and module_config.concurrent_verify is not None:
        return module_config.concurrent_verify
    return config.concurrent_verify


def _resolve_sequential_lint_first(
    config: OrchestratorConfig,
    module_config: ModuleConfig | None,
) -> bool:
    """Return whether the merge-role sequential branch should run lint first.

    Module override wins over top-level config.  Consulted only for the
    merge-role sequential lint-first branch in ``run_verification`` (gated
    additionally on ``role == 'merge'`` and ``not concurrent``).
    """
    if module_config is not None and module_config.sequential_lint_first is not None:
        return module_config.sequential_lint_first
    return config.sequential_lint_first


def _resolve_verify_env(
    config: OrchestratorConfig,
    module_config: ModuleConfig | None,
    *,
    role: VerifyRole = 'task',
) -> dict[str, str]:
    """Return the effective env injected into verify commands.

    Merges ``config.verify_env`` with ``module_config.verify_env``; module
    keys override top-level keys.  The orchestrator-supplied *role* is then
    stamped in as ``DF_VERIFY_ROLE`` and is always authoritative — it overrides
    any ``DF_VERIFY_ROLE`` entry that may appear in static config.
    """
    merged: dict[str, str] = {}
    merged.update(config.verify_env or {})
    if module_config is not None and module_config.verify_env:
        merged.update(module_config.verify_env)
    merged['DF_VERIFY_ROLE'] = role
    return merged


def _resolve_governed_exec_path(
    config: OrchestratorConfig,
    worktree: 'Path | None',
    role: str,
) -> 'str | None':
    """Return the resolved cpu-governed-exec path to apply for *role*, or ``None``.

    Only ``role == 'merge'`` uses the merge-weighted cgroup scope. Returns
    ``None`` (fail-open) when ``config.cpu_governance`` is absent/disabled or
    ``resolved_exec_path`` cannot resolve an executable path (non-executable,
    missing, or *worktree* is ``None``) — the caller (``_govern_cpu_str``)
    then no-ops on a falsy *exec_path*.
    """
    if role != 'merge':
        return None
    gov = getattr(config, 'cpu_governance', None)
    if gov is None or not gov.enabled:
        return None
    return gov.resolved_exec_path(worktree)


def _govern_cpu_str(cmd: 'str | None', exec_path: 'str | None') -> 'str | None':
    """Wrap *cmd* in a cpu-governed-exec.sh invocation via VerifyCmd, when *exec_path* resolves.

    Thin string-level wrapper around ``parse_config_command`` -> ``govern_cpu``
    -> ``render`` (replaces ``_maybe_govern_merge_cmd``'s bash-wrap). Renders as::

        <shlex.quote(exec_path)> --role merge -- /bin/bash -c <shlex.quote(rendered_cmd)>

    so that shell operators (``&&``, ``|``, leading env assignments) in *cmd*
    survive intact inside the merge-weighted cgroup scope.  The inner
    ``/bin/bash -c <quoted>`` makes the whole rendered command a single argv
    payload for ``cpu-governed-exec.sh``.

    Returns *cmd* unchanged when: *cmd* is ``None``; *exec_path* is falsy
    (governance disabled/unresolved — see ``_resolve_governed_exec_path``,
    fail-open); or *cmd* parses OPAQUE (P1 — ``govern_cpu`` no-ops on an
    unparseable command rather than blindly bash-wrapping it).

    Does NOT alter ``_run_cmd``'s signature, the ``use_cgroup_scope`` path, or
    any merge PSI/semaphore bypass.

    **Interaction with verify_use_cgroup_scope**: when both
    ``config.cpu_governance.enabled`` *and* ``config.verify_use_cgroup_scope``
    are ``True``, ``_run_or_skip_timed`` wraps the command here first
    (so ``cpu-governed-exec.sh`` becomes ``argv[0]``), then passes
    ``use_cgroup_scope=True`` to ``_run_cmd``.  ``_run_cmd`` in turn launches
    the already-wrapped command inside a ``systemd-run --user --scope``
    (outer ``df-verify`` scope).  ``cpu-governed-exec.sh``, on its governed
    path, creates an *inner* ``systemd-run --user --scope --slice=...``
    scope.  The inner scope MOVES the governed workload out of the outer
    ``df-verify`` scope into its own scope under that slice, so the outer
    scope's CPUWeight does not reach that workload — ``cpu-governed-exec.sh``
    sets the workload's weight itself.  The kill still reaches it: an abnormal
    exit kills the relocated scope too (``verify.py::_reap_command_subtree``).
    ``cpu-governed-exec.sh`` also has a runtime probe + fail-open, so a
    nested-scope failure degrades gracefully.
    """
    if cmd is None or not exec_path:
        return cmd
    parsed = parse_config_command(cmd)
    governed = govern_cpu(parsed, exec_path)
    if governed is parsed:
        return cmd
    return render(governed)


def _resolve_nice_prefix(config: OrchestratorConfig, role: str) -> list[str]:
    """Return the argv ``nice``/``ionice`` prefix to apply for *role*.

    A non-empty per-role override knob (``verify_admission_nice_{merge,task,
    background}``) wins, ``shlex.split``. Empty (default) defers to T1's
    canonical ``shared.verify_admission.nice_prefix(role)`` tier table —
    ``offline`` and any unrecognized role resolve to ``[]`` (no adjustment).
    """
    overrides = {
        'merge': config.verify_admission_nice_merge,
        'task': config.verify_admission_nice_task,
        'background': config.verify_admission_nice_background,
    }
    override = overrides.get(role, '')
    if override:
        return shlex.split(override)
    return nice_prefix(role)


def _resolve_scope_cpu_weight(
    config: OrchestratorConfig, role: Literal['merge', 'task', 'background'],
) -> int:
    """Return the cgroup CPUWeight a verify scope for *role* is spawned with.

    Reads ``verify_cgroup_cpu_weight_{merge,task,background}`` at each spawn.
    """
    match role:
        case 'merge':
            return config.verify_cgroup_cpu_weight_merge
        case 'task':
            return config.verify_cgroup_cpu_weight_task
        case 'background':
            return config.verify_cgroup_cpu_weight_background


def _verify_admission_active(config: OrchestratorConfig) -> bool:
    """Whether the verify-admission gate (flock slot + nice tier) is active.

    The single module seam the autouse ``_neutralize_verify_admission``
    conftest fixture (task 2390 pre-1) patches to force every pre-existing
    verify test to run ungated, regardless of ``config.verify_admission_enabled``.
    """
    return config.verify_admission_enabled


def admission_active(config: OrchestratorConfig) -> bool:
    """Whether verify admission is on now."""
    return _verify_admission_active(config)


_ADMISSION_EXECUTOR_MAX_WORKERS = 64

_admission_executor_singleton: concurrent.futures.ThreadPoolExecutor | None = None


def _admission_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Dedicated thread pool for the admission mkdir + flock poll-wait.

    Kept separate from asyncio's shared default executor (process-wide,
    capped at ``min(32, cpu_count+4)`` and used by unrelated
    ``asyncio.to_thread`` callers throughout the orchestrator) so a burst of
    concurrent task-role verifies polling ``acquire_task_slot`` can never
    starve that unrelated work — or each other's ``slots_dir.mkdir``. Workers
    spend nearly all their time asleep in T1's 0.1s poll loop, so a fixed
    size decoupled from the cpu-bound default-executor formula is cheap.
    Lazily created, never torn down (matches the default executor's
    process-lifetime scope).
    """
    global _admission_executor_singleton
    if _admission_executor_singleton is None:
        _admission_executor_singleton = concurrent.futures.ThreadPoolExecutor(
            max_workers=_ADMISSION_EXECUTOR_MAX_WORKERS,
            thread_name_prefix='df-verify-admission',
        )
    return _admission_executor_singleton


def admission_policy(config: OrchestratorConfig) -> AdmissionPolicy:
    """The admission gate's policy as *config* states it now (read at each grant)."""
    return AdmissionPolicy(
        slots=config.verify_admission_task_slots,
        order=config.verify_admission_order,
        promote_after_secs=config.verify_admission_background_promote_secs,
        priority_age_secs=config.verify_admission_priority_age_secs,
    )


@contextlib.asynccontextmanager
async def _admission_slot(
    role: str, config: OrchestratorConfig, request: AdmissionRequest | None,
) -> AsyncIterator[AdmissionGrant | None]:
    """Admit one verify test leg: the in-process gate decides whose turn it is
    (task 5628, plans/verify-admission-fifo-prd.md), then ``_flock_slot`` takes
    the cross-process flock slot.

    Yields the gate's grant with the flock's answer stamped on as
    ``slot_held``. Only an admitted waiter polls the flock, so the admission
    executor holds at most ``verify_admission_task_slots`` pollers, plus any
    cancelled leg's thread still finishing its poll. Callers gate only a
    verify's test leg; WHICH roles are gated is T1's ``is_gated_role`` to
    decide, never re-derived here. An ungated role yields None and never
    touches the gate or the executor (task 5424).
    """
    if not is_gated_role(role):
        async with _flock_slot(role, config):
            yield None
        return
    if request is None:
        raise ValueError(
            f'a gated verify role reaches the admission gate only with an AdmissionRequest: '
            f'role={role!r} came without one',
        )
    gate = gate_for(Path(config.verify_admission_slots_dir))
    async with gate.admit(request, lambda: admission_policy(config)) as grant:
        _mark_plan_granted(grant.request)
        report_pick(grant)
        async with _flock_slot(role, config) as held:
            yield replace(grant, slot_held=held)


def _mark_plan_granted(request: AdmissionRequest | None) -> None:
    if request is not None and request.plan_latch is not None:
        request.plan_latch.mark_granted()


@contextlib.asynccontextmanager
async def _flock_slot(role: str, config: OrchestratorConfig) -> AsyncIterator[bool]:
    """Async CM around T1's ``shared.verify_admission.acquire_task_slot``;
    yields whether a slot is held.

    Gated role — the mkdir (T1 never creates ``slots_dir`` itself, and fails
    open when it is absent) and the blocking, potentially-unbounded
    ``__enter__`` (a synchronous flock poll-loop) both run on the dedicated
    ``_admission_executor``, so the wait neither blocks the event loop nor
    contends with unrelated ``asyncio.to_thread`` work: a loop-blocking
    acquire would stall the current holder's own subprocess-exit callback
    from ever firing on this same loop, deadlocking cross-verify contention.
    The await is shielded because cancellation (shutdown, or a sibling
    verify's failure cancelling this one via ``asyncio.gather``) cannot
    interrupt that worker thread mid-``time.sleep`` — a bare cancel would
    leave the slot acquired-but-never-released if the thread goes on to
    succeed, so a done-callback releases it instead. That release race, and
    its adjacent never-entered-CM guard, are pinned by
    ``test_verify_admission_cancel_release.py``.

    Ungated role — ``__enter__`` is a synchronous no-op (T1's own role check
    short-circuits before any I/O), so it runs inline on the event loop
    thread and ``slots_dir`` is never even created. Routing it through the
    executor instead would subject a role T1 guarantees is instant to that
    shared pool's queueing delay, reintroducing inside this CM the very
    head-of-line ``merge`` starvation T1's no-op exists to prevent
    (C-merge-priority; task 5424).

    Release (``os.close`` under the hood) is synchronous and instant on both
    paths, so it runs directly in ``finally`` without an executor thread.
    Fails open (runs ungated) on any ``OSError`` — most commonly a
    ``slots_dir`` that cannot be created (C-fail-open, mirroring T1's own
    fail-open contract for acquisition itself).
    """
    slots_dir = Path(config.verify_admission_slots_dir)
    n = config.verify_admission_task_slots
    cm = None
    held = False
    try:
        # Constructing the CM runs none of acquire_task_slot's body (it is a
        # @contextlib.contextmanager generator function); only __enter__ does,
        # and the branch below differs solely in HOW that __enter__ is invoked.
        cm = acquire_task_slot(role, slots_dir=slots_dir, n=n, wait=True)
        if is_gated_role(role):
            loop = asyncio.get_running_loop()
            executor = _admission_executor()
            await loop.run_in_executor(
                executor, lambda: slots_dir.mkdir(parents=True, exist_ok=True),
            )
            enter_future = loop.run_in_executor(executor, cm.__enter__)
            try:
                held = await asyncio.shield(enter_future)
            except asyncio.CancelledError:
                def _release_if_acquired(fut: 'asyncio.Future[bool]') -> None:
                    if cm is None or fut.cancelled() or fut.exception() is not None:
                        return
                    with contextlib.suppress(OSError):
                        cm.__exit__(None, None, None)
                enter_future.add_done_callback(_release_if_acquired)
                raise
        else:
            held = cm.__enter__()
    except OSError:
        cm = None
        held = False
    try:
        yield held
    finally:
        if cm is not None:
            with contextlib.suppress(OSError):
                cm.__exit__(None, None, None)


# Cold-verify shared-venv pre-provision coalescing guard (task 2997).
# run_verification is invoked N times concurrently in fan-outs (run_scoped_
# verification's per-module gather; the post-merge type-only pyright gather in
# merge_queue.py).  Without coalescing, each call would spawn its own `uv sync`
# on the same cold `.venv` — itself the concurrent-uv-on-cold-venv operation
# this task exists to eliminate.  A per-worktree lock + a TTL'd completed-path
# map (both keyed by the RESOLVED worktree path) make overlapping callers await a
# single in-flight provision and later callers skip.  Follows the module-level
# cache + TTL precedent (_PROBE_CACHE / _PROBE_CACHE_TTL).
#
# No separate guard lock protects the dict: the get-or-create below runs with no
# `await` between the read and the write, so under asyncio's cooperative
# scheduling it is atomic (two coroutines cannot interleave within it).  A
# module-level `asyncio.Lock()` created at import would instead bind to the first
# event loop that touched it and raise cross-loop under pytest's per-test loops.
#
# The completed-path map records a monotonic completion time (not a bare set) so
# entries EXPIRE.  Two failure modes a permanent set would have:
#   * LEAK — a fresh-per-merge `.worktrees/_merge-<uuid>` path is never revisited,
#     so an unbounded map/set would pin one entry per merge forever.
#   * STALE SKIP — a warm-lane path later reset IN PLACE to a cold state (its
#     `.venv` wiped and the `verify_warmed` marker cleared, so `_is_verify_cold`
#     reclassifies it cold) would be SKIPPED on its retained "done" key and never
#     re-provision, reintroducing the very concurrent-uv-on-empty-venv race this
#     guard exists to prevent.
# TTL-expiring the entry on read + opportunistically pruning on each completion
# (`_prune_preprovision_guard`) handles both.
_PREPROVISION_LOCKS: dict[str, asyncio.Lock] = {}
_PREPROVISION_DONE: dict[str, float] = {}
_PREPROVISION_DONE_TTL: float = 300.0  # 5 min; >> any single verify fan-out's coalescing window


def _prune_preprovision_guard() -> None:
    """Evict TTL-expired entries from the pre-provision coalescing guard.

    Called opportunistically after each completion so the guard stays bounded:
    a fresh-per-merge ``.worktrees/_merge-<uuid>`` path is never revisited, so
    without a sweep its DONE + LOCKS entries would leak forever.  A DONE entry
    older than :data:`_PREPROVISION_DONE_TTL` is dropped (its worktree either no
    longer exists or, if reset in-place to a cold state, SHOULD re-provision
    rather than skip on the stale key); the companion lock is dropped only when
    uncontended, so an active provision/fan-out still coalescing on it is never
    disturbed.
    """
    now = time.monotonic()
    for key, done_at in list(_PREPROVISION_DONE.items()):
        if now - done_at >= _PREPROVISION_DONE_TTL:
            del _PREPROVISION_DONE[key]
            lock = _PREPROVISION_LOCKS.get(key)
            if lock is not None and not lock.locked():
                del _PREPROVISION_LOCKS[key]


async def _preprovision_shared_venv(
    worktree: Path,
    config: OrchestratorConfig,
    *,
    verify_env: dict[str, str],
    timeout: float,
) -> bool:
    """Synchronously populate the shared ``.venv`` before the test/lint/type gather.

    On a COLD verify worktree the shared ``.venv`` is populated only as a SIDE
    EFFECT of the TEST leg's ``cd <module> && uv run pytest``.  The full-repo-
    scope root LINT (``uv run ruff check …``) and TYPE (``… npx pyright``)
    commands race that sync in the concurrent gather and fail spuriously
    (``Failed to spawn: ruff``; ``Import "pytest" could not be resolved``).
    Running ``config.verify_cold_preprovision_command`` here, synchronously,
    before the gather closes that race by populating the venv first.

    No-op when the knob is empty (the project-agnostic default — the deployed
    uv-workspace value lives only in dark-factory-orchestrator.yaml).  Runs
    through ``_run_cmd`` so it inherits the ghost-venv isolation scrub from
    ``_target_subprocess_env`` (the TARGET's ``uv`` resolves the TARGET's
    ``.venv``) with no new isolation code.

    Returns False only when this call ran the command and it exited non-zero or
    timed out; an empty knob, a coalesced or recently-done skip, and rc 0 are True.
    """
    cmd = config.verify_cold_preprovision_command
    if not cmd:
        return True
    key = str(worktree.resolve())
    # Fast path: recently provisioned for this worktree — skip without taking the
    # lock (the common case once a worktree's first cold verify has run).  TTL'd
    # so a path later reset in-place to a cold state re-provisions instead of
    # skipping on a stale "done" key.
    done_at = _PREPROVISION_DONE.get(key)
    if done_at is not None and time.monotonic() - done_at < _PREPROVISION_DONE_TTL:
        return True
    # Get-or-create the per-worktree lock.  Synchronous (no await between the get
    # and the set) → atomic under asyncio, so no separate guard lock is needed.
    lock = _PREPROVISION_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _PREPROVISION_LOCKS[key] = lock
    async with lock:
        # Double-checked: a concurrent caller may have completed the provision
        # while we awaited the lock — coalesce onto its single sync and skip
        # (freshness re-checked against the TTL, as in the fast path).
        done_at = _PREPROVISION_DONE.get(key)
        if done_at is not None and time.monotonic() - done_at < _PREPROVISION_DONE_TTL:
            return True
        logger.info('Cold-verify shared-venv pre-provision: running %r in %s', cmd, worktree)
        started = time.monotonic()
        rc, out, _ = await _run_cmd(cmd, worktree, timeout, env=verify_env or None)
        logger.info(
            'Cold-verify shared-venv pre-provision finished in %.1fs (rc=%d) in %s',
            time.monotonic() - started, rc, worktree,
        )
        if rc != 0:
            # Fail-open + loud (honours the loud-over-silent-degradation norm;
            # mirrors the _govern_cpu_str fail-open convention).  A SUCCESSFUL
            # sync is what closes the race; a FAILED sync is a real infra problem
            # the gather's own tool spawn + existing failure classification will
            # surface, so the pre-provision must NEVER become a NEW failure
            # source — warn and return normally, always proceeding to the gather,
            # never raising.
            tail = out[-500:] if out else ''
            logger.warning(
                'Cold-verify shared-venv pre-provision failed (rc=%d), proceeding '
                'to the verify gather anyway: %r\noutput tail: %s',
                rc, cmd, tail,
            )
        # Mark done on completion (success OR fail-open failure) so overlapping
        # callers coalesce onto this single in-flight sync and later callers skip.
        # A failed sync is deliberately not retried per-caller (fail-open; the
        # gather surfaces any real breakage) — retrying N times on a cold
        # throwaway worktree would not help and reintroduces the concurrent-uv
        # race this guard exists to prevent.  Record the completion TIME (not a
        # bare membership marker) so the entry TTL-expires, then opportunistically
        # prune stale entries so the guard stays bounded across many worktrees.
        _PREPROVISION_DONE[key] = time.monotonic()
        _prune_preprovision_guard()
        return rc == 0


async def _provision_main_tip_worktree(
    worktree: Path,
    config: OrchestratorConfig,
    *,
    role: Literal['merge', 'task', 'background'],
) -> bool:
    """Provision a throwaway main-tip worktree the way the merge gate provisions its own.

    Goes through ``_preprovision_shared_venv`` (same coalescing and fail-open
    policy), with *role*'s verify env and in the warm timeout tier its verify legs
    use. Such a worktree has no ``.task/``, so ``run_verification``'s ``is_cold``
    gate never provisions it; without this, an environment-only failure on a
    green main reads as red (task 6917). Returns ``_preprovision_shared_venv``'s result.
    """
    return await _preprovision_shared_venv(
        worktree, config,
        verify_env=_resolve_verify_env(config, None, role=role),
        timeout=_resolve_verify_timeout(config, None, is_cold=False),
    )


@contextlib.asynccontextmanager
async def _provisioned_ephemeral_worktree(
    config: OrchestratorConfig,
    git_ops: 'GitOps',
    kind: 'WorktreeKind',
    sha: str,
    *,
    warm_seed: bool,
    role: Literal['merge', 'task', 'background'],
) -> AsyncIterator[Path]:
    """``GitOps.ephemeral_worktree``, provisioned before the body runs.

    Every ``WorktreeKind`` is a main-tip kind, so each takes
    ``_provision_main_tip_worktree``'s policy; a kind that is not would need
    its own. Provisioning follows any warm seed: the seed fills ``target/``,
    provisioning fills the venv and ``node_modules``.
    """
    async with git_ops.ephemeral_worktree(
        kind, sha, warm_seed=warm_seed,
    ) as worktree:
        await _provision_main_tip_worktree(worktree, config, role=role)
        yield worktree


def _log_event_channel(label: str, channel: VerifyEventChannel) -> None:
    if channel.skipped_lines:
        logger.warning(
            'Verification %s leg: event channel had %d unparseable line(s), skipped',
            label, channel.skipped_lines,
        )
    if channel.run_starts or channel.fatal_slot_timeouts or channel.soft_slot_timeouts:
        logger.info(
            'Verification %s leg: event channel run_starts=%d run_finishes=%d '
            'fatal_slot_timeouts=%d soft_slot_timeouts=%d',
            label, channel.run_starts, len(channel.run_finishes),
            channel.fatal_slot_timeouts, channel.soft_slot_timeouts,
        )


async def run_verification(
    worktree: Path,
    config: OrchestratorConfig,
    module_config: ModuleConfig | None = None,
    *,
    allow_cold_cache: bool = True,
    max_retries: int | None = None,
    is_merge_verify: bool = False,
    attempt_id: int | None = None,
    task_id: str | None = None,
    archive_root: Path | None = None,
    role: Literal['merge', 'task', 'background'] = 'task',
    segment_chained_test: bool = False,
    admission_request: AdmissionRequest | None = None,
    junit_report: Path | None = None,
    in_verify_cache: bool = False,
) -> VerifyResult:
    """Run test suite, linter, and type checker. Return structured result.

    *in_verify_cache* is True when the verify joined the verify-result cache:
    only then is the ``cache_record`` built, saying what each leg that ran
    tells the recorder, from the cost junit reports and the test output.

    A caller-named *junit_report* is injected into the test leg at the existing
    chokepoint, cleared before each pytest invocation, and parsed into
    ``failing_test_ids``/``skipped_test_ids``. It is refused with
    *segment_chained_test*, whose segments would each overwrite it.

    *admission_request* places the gated test leg in the admission gate's
    order (task 5628). A caller verifying several modules as one plan passes
    each module its plan's request; when it is None a gated role gets a plan
    of its own, stamped once here so every retry keeps its arrival.

    *segment_chained_test* (task 3338 / esc-3062-2) opts the TEST leg into
    per-segment execution: when the configured command is an `&&` chain
    ``split_and_chain_segments`` accepts, every clause is run separately so
    an unrelated earlier subproject's red can no longer make the SHELL skip
    the clause a task's OWN assigned files live in. Default OFF, and passed
    True from exactly one call site (``run_scoped_verification``'s fallback
    branch): segmenting every chain would silently change the global tail,
    the cargo-scoped path, ``merge_queue._run_unscoped_typechecks`` and
    every module_configs run. When the segmenter REFUSES, this is a no-op
    and the chain runs exactly as it does today.

    Each segment is its own subprocess, so the per-execution details are
    re-applied per segment rather than once for the chain: cpu-governance,
    the admission nice prefix, its own streamed log path (keyed off the
    index-suffixed ``ChainSegment.label``, so two segments sharing a cwd
    cannot collide) and — since task 3478 — the ``verify_admission_pytest_n``
    ``-n`` worker cap. ``CheckRun.cmd`` stays the operator's configured
    chain throughout; all of the above are execution details layered onto
    the segment, not rewrites of what was configured. Since task 5671 a
    cost-record junit report is among them too, one per segment at its own
    path; the junit that ATTRIBUTES failures is not: see the guard and the
    CheckRun comment at the construction site.

    When *module_config* is provided, a ``None`` command means "skip that check"
    (the subproject doesn't define it).  When *module_config* is ``None``,
    global config commands are used for every check.

    If any enabled command times out while the others pass, the whole verify
    is retried up to *max_retries* times (default ``config.verify_timeout_retries``).
    Pass ``max_retries=0`` to disable retries entirely — appropriate for
    merge-queue post-merge verification, where a deterministic hang would
    otherwise triple the queue-wide stall.  A retry that surfaces a genuine
    failure (e.g., a real lint error) is returned immediately instead of
    being retried further.

    When *allow_cold_cache* is ``False`` cold-timeout detection is disabled
    entirely regardless of filesystem state, and the warm timeout is always
    used.  Useful for review-checkpoint or eval callers that pass arbitrary
    paths which may happen to contain a ``.task/`` directory.  Defaults to
    ``True`` (auto-detect from filesystem).

    When *is_merge_verify* is ``True`` the verify is treated as always cold,
    regardless of filesystem state (merge worktrees are freshly created per
    merge — no ``.task/`` dir, but also no warm build cache — and so the
    ``_is_verify_cold`` filesystem heuristic mis-classifies them as warm).
    This bypasses ``_is_verify_cold`` entirely and uses the cold-track timeout
    cascade (``verify_cold_command_timeout_secs``).  Also implies
    ``allow_cold_cache=True`` semantics for the timeout; the warm marker is
    NOT written on success because merge worktrees are ephemeral.  Defaults
    to ``False`` for all non-merge callers so existing cold-detection
    behaviour is preserved.
    """
    if module_config is not None:
        # Scoped: use module command; None → skip
        test_cmd = module_config.test_command
        lint_cmd = module_config.lint_command
        type_cmd = module_config.type_check_command
    else:
        # Global fallback
        test_cmd = config.test_command
        lint_cmd = config.lint_command
        type_cmd = config.type_check_command

    module_prefix = module_config.prefix if module_config is not None else None
    if junit_report is not None and segment_chained_test:
        raise ValueError(
            f'a caller-named junit report cannot be written by a segmented test leg: '
            f'junit_report={junit_report!r}, segment_chained_test={segment_chained_test!r}',
        )
    if admission_request is not None and admission_request.role != role:
        raise ValueError(
            f'an admission request must carry its verify role: request role='
            f'{admission_request.role!r}, verify role={role!r}',
        )
    if admission_request is None:
        admission_request = plan_request(begin_plan(role, task_id=task_id), module_prefix)

    # Task μ (verify-scope-inversion-prd.md): under role=='merge' AND
    # merge_verify_breadth=='full', inject --junitxml into the test leg (see
    # _run_or_skip_timed below) and parse the report afterward into
    # VerifyResult.failing_test_ids — the baseline-attribution signal shared
    # by verify_failure_is_preexisting_on_main. Gated on breadth=='full'
    # because only then does a passing verify mean "this module's suite is
    # genuinely clean" (λ, task 2589); under 'scoped' a pass says nothing
    # about the rest of main, so seeding an empty baseline would be wrong.
    # A task verify with an archive destination also gets a report, as an
    # archive-only cost record that is never parsed (task 5671); see
    # _JunitReportPlan.
    #
    # The plan's path is computed here whenever the leg qualifies, independent
    # of whether test_cmd is actually a structured pytest command — deciding
    # eligibility is left entirely to with_junitxml's own no-op guard
    # (OPAQUE / raw-retained chain / non-pytest tool / cmd is None all leave
    # the flag uninjected), so this never duplicates that check. When
    # nothing ever injects the flag, pytest never writes the report, and
    # _extract_test_ids_from_junit below degrades to None (file not found)
    # — the same B3 degrade signal as an unreadable report.
    #
    # The path is worktree-internal (merge worktrees lack `.task/` —
    # git_ops.py scrubs it) and per-module_prefix (mirrors _stream_log_path's
    # infix immediately below) so concurrent per-module fan-out within one
    # worktree can't collide. Absolute: module commands may `cd <prefix>`,
    # so a relative --junitxml would land in the wrong directory.
    junit = _JunitReportPlan.for_leg(
        worktree,
        module_prefix,
        role=role,
        merge_breadth_full=verify_plan.merge_breadth_is_full(config),
        attempt_id=attempt_id,
        task_id=task_id,
        report=junit_report,
    )

    if is_merge_verify:
        # Merge worktrees are freshly created per merge — cargo caches are
        # cold and the ``.task/`` marker is absent — so the filesystem
        # heuristic mis-classifies them as warm.  Force cold semantics.
        is_cold = True
    elif allow_cold_cache:
        is_cold = _is_verify_cold(worktree, module_prefix)
    else:
        is_cold = False
    timeout = _resolve_verify_timeout(config, module_config, is_cold=is_cold, is_merge_verify=is_merge_verify)
    if max_retries is None:
        max_retries = config.verify_timeout_retries

    if is_cold:
        warm_timeout = _resolve_verify_timeout(config, module_config, is_cold=False)
        if timeout != warm_timeout:
            logger.info(
                'Cold-cache verify: using %ds timeout (warm would be %ds)',
                int(timeout), int(warm_timeout),
            )
    concurrent = _resolve_concurrent_verify(config, module_config)
    # Merge-role fail-fast: lint first, short-circuit test+type on a lint
    # failure.  Only meaningful on the sequential branch (never concurrent) and
    # only for role=='merge' — task/background keep today's test→lint→type order.
    lint_first = (
        role == 'merge'
        and not concurrent
        and _resolve_sequential_lint_first(config, module_config)
    )
    verify_env = _resolve_verify_env(config, module_config, role=role)

    # DF_VERIFY_ROLE is always present (injected by _resolve_verify_env); log at
    # INFO only when user-configured keys also exist so we don't inflate INFO
    # volume on the hot verify path for plain task verifies.
    user_env_keys = set(verify_env.keys()) - {'DF_VERIFY_ROLE'}
    if user_env_keys:
        logger.info(
            'Verification env (mode=%s): %s',
            'concurrent' if concurrent else 'sequential',
            sorted(verify_env.keys()),
        )
    else:
        logger.debug(
            'Verification mode: %s',
            'concurrent' if concurrent else 'sequential',
        )

    # Resolve the streaming log path for each label.  Identical to the
    # filename computed in ``_persist_attempt_logs`` so that ``_run_cmd``'s
    # streamed file is the same file ``_persist_attempt_logs`` would have
    # written via ``write_text`` — the latter now skips the rewrite when the
    # streamed file already exists on disk.  Returns None when ``.task/`` is
    # absent (review-checkpoint / merge-queue paths), preserving the legacy
    # buffered behaviour for those callers.
    def _stream_log_path(label: str, current_attempt: int) -> 'Path | None':
        if attempt_id is None:
            return None
        task_dir = worktree / '.task'
        if not task_dir.is_dir():
            return None
        verify_dir = task_dir / 'verify'
        try:
            verify_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        if module_prefix is not None:
            safe = module_prefix.replace('/', '_').replace(' ', '_')
            infix = f'.{safe}'
        else:
            infix = ''
        return verify_dir / f'attempt-{current_attempt}{infix}.{label}.log'

    def _command_resources(
        capture: CommandCapture, *, label: LegSlot, segment: str | None, started_at: str,
    ) -> CommandResources:
        """One command's C4 record, stamped with this verify's identity."""
        return capture.record(
            project=config.fused_memory.project_id,
            role=role,
            task_id=task_id,
            attempt=attempt_id,
            module=module_prefix,
            leg=label.value,
            segment=segment,
            plan_id=None if admission_request is None else admission_request.plan_id,
            started_at=started_at,
            ended_at=datetime.now(UTC).isoformat(),
        )

    async def _run_leg_command(
        leg_cmd: str,
        *,
        label: LegSlot,
        current_attempt: int,
        leg_env: dict[str, str],
    ) -> CheckRun:
        """Like _run_cmd but returns a CheckRun capturing (rc, output, timed_out,
        started_at, duration_secs) for this check, every spawn under *leg_env*.
        """
        # Optional because the `_*_str` rewrites below return `str | None`.
        cmd: str | None = leg_cmd
        # Capture the un-governed config command before _govern_cpu_str/the
        # nice-wrap below reassign the local `cmd` — CheckRun.cmd must reflect
        # what the caller configured, not the governed/wrapped string handed
        # to _run_cmd, so persisted logs and _summarize_checks see the same
        # command they always have.
        config_cmd = cmd
        # Segmented test leg (task 3338 / esc-3062-2). Segment from
        # `config_cmd`, the pre-junitxml, pre-governance capture. Resolved
        # before the junitxml injection because a segmented leg never runs
        # `cmd` as one command: its reports are per segment, and offering the
        # whole chain the leg path would only log a false "no report will be
        # collected" (task 5671).
        chain_segments = (
            split_and_chain_segments(config_cmd)
            if segment_chained_test and label is LegSlot.TEST
            else None
        )
        # Offers each command of this leg the `-p` pair (decision 19). The
        # PYTHONPATH merge follows from the command the offer produced
        # (`_defect_plugin_kw`), so a command the mutator leaves alone
        # (raw-retained, OPAQUE, not pytest) gets neither half.
        inject_defect_plugin = label is LegSlot.TEST and config.defect_tests.injects_plugin
        _plugin_kw: _DefectPluginKw = {}
        # junitxml injection (task μ, verify-scope-inversion-prd.md): only
        # the 'test' leg, only when it runs as one command and the junit plan
        # above gave it a path. _with_junitxml_str keeps the
        # identity-check semantics this site always had — with_junitxml
        # no-ops for OPAQUE/raw-retained/non-pytest commands, so the
        # parse->render round-trip is skipped and a no-op stays
        # byte-identical — and additionally reports a suppressed injection
        # on a pytest command at INFO (task 3218), since reaching here means
        # a junit report was expected and will not be written. MUST run
        # before the cpu-governance wrap immediately below: once governed,
        # cmd is an opaque outer `<exec> -- /bin/bash -c '...'` string that
        # parse_config_command can no longer see as pytest.
        if junit.leg_path is not None and label is LegSlot.TEST and chain_segments is None:
            # THE chokepoint: every test-leg invocation in this call reaches
            # here — all three branches of the retry loop and the env-recovery
            # re-run — so clearing here is once per pytest run, which is the
            # granularity the report's ownership actually has.
            _clear_junit_report(junit.leg_path)
            cmd = _with_junitxml_str(cmd, str(junit.leg_path))
            assert cmd is not None  # None only when the input is None; guarded above
        # After the junitxml injection and before the `-n` cap and the
        # governance wrap, for the same opaque-after-governance reason.
        if inject_defect_plugin and chain_segments is None:
            cmd = _with_defect_plugin_str(cmd)
            assert cmd is not None  # None only when the input is None; guarded above
            _plugin_kw = _defect_plugin_kw(cmd)
        # Admission gate (task 2390 T2): only the pytest ('test') leg is
        # gated by the shared.verify_admission flock semaphore + role nice
        # tier; lint/type ride alongside within the same verify, ungated.
        # Resolved here rather than after the governance wrap below because
        # the `-n` gate reads it and must itself precede that wrap; it
        # depends on nothing but config/label, so the move is inert.
        admission = _verify_admission_active(config) and label is LegSlot.TEST
        # -n cap (task 2394 T6): capping is a property of the SAME role set
        # the slot semaphore gates, so it asks T1's is_gated_role rather than
        # re-deriving that set (task 5424) — 'merge' bypasses slot-counting
        # and, being latency-critical, is never -n-capped either. No-op when
        # the knob is '' or 'auto' (the apply_pytest_numprocesses no-op
        # guard) — byte-identical to today. config_cmd above intentionally
        # stays un-rewritten (same treatment as the nice prefix: an execution
        # detail layered onto cmd, not the persisted config command).
        #
        # Hoisted into ONE local (task 3478) because the segmented branch
        # below applies the same cap per segment: a second copy of this
        # predicate could drift, letting role/admission/knob eligibility
        # disagree between the segmented and unsegmented paths.
        #
        # `slot_gated` is the one predicate for "this leg competes for a
        # slot"; the slot-wait stamp below reads it too (task 5671).
        slot_gated = admission and is_gated_role(role)
        pytest_n_capped = (
            slot_gated and config.verify_admission_pytest_n not in {'', 'auto'}
        )
        # _with_pytest_numprocesses_str identity-checks the mutation before
        # rendering (mirrors _govern_cpu_str's `governed is parsed` guard
        # below), so a no-op leaves cmd byte-identical rather than
        # reformatting a command that wasn't actually touched.
        #
        # MUST run before the cpu-governance wrap immediately below and after
        # the junitxml injection above — the same ordering constraint, for
        # the same reason: once governed, cmd is an opaque outer `<exec> --
        # /bin/bash -c '...'` string that parse_config_command can no longer
        # see as pytest, so the cap would silently vanish. Both gates are
        # disjoint today (governance resolves only for role=='merge', the cap
        # only for the admission-gated roles), so this is defence in
        # depth; ordering it identically to _run_one_segment below is what
        # keeps the two paths from disagreeing if either gate ever widens.
        if pytest_n_capped:
            cmd = _with_pytest_numprocesses_str(cmd, config.verify_admission_pytest_n)
            assert cmd is not None  # None only when the input is None; guarded above
        # Load stamp (task 3353, ruling D17): read the xdist facts off the
        # RENDERED command — post `-n` cap, post junitxml, PRE the governance
        # wrap below. The SAME ordering constraint those two already document,
        # for the same reason: once governed, cmd is an opaque outer `<exec> --
        # /bin/bash -c '...'` string that parse_config_command can no longer
        # see as pytest, so the flag would read as absent on every merge run.
        # Resolved ONCE here rather than at the CheckRun below, where `cmd` is
        # already governed.
        xdist = _xdist_workers(cmd, verify_env)
        # Wrap the command in cpu-governed-exec.sh when role=='merge' and
        # cpu_governance is enabled + exec resolves.  Fail-open: returns cmd
        # unchanged when governance is disabled or the path is non-executable,
        # so a misconfig never makes a verify spawn fail.
        cmd = _govern_cpu_str(cmd, _resolve_governed_exec_path(config, worktree, role))
        assert cmd is not None  # _govern_cpu_str returns None only when cmd is None; guarded above
        if admission:
            prefix = _resolve_nice_prefix(config, role)
            if prefix:
                cmd = f'{shlex.join(prefix)} /bin/bash -c {shlex.quote(cmd)}'
        if label is LegSlot.TEST and not admission:
            _mark_plan_granted(admission_request)
        slot_requested = time.monotonic()
        async with (
            _admission_slot(role, config, admission_request) if admission
            else contextlib.nullcontext()
        ) as grant, contextlib.AsyncExitStack() as captures:
            # The queueing half of the leg, which `load_start` below excludes.
            slot_taken = time.monotonic()
            slot_wait_secs = slot_taken - slot_requested if slot_gated else None
            started_at = datetime.now(UTC).isoformat()
            # The clock `_run_cmd` enforces this command's timeout on.
            clock = asyncio.get_running_loop().time
            t0 = clock()
            # INSIDE the admission slot, beside the clock it belongs to: the
            # recorded load must be the load the command RAN under, not the
            # load while it queued for a slot — which on a busy host is a
            # different number, and the more flattering one.
            load_start = _load_sample()
            # Pass use_cgroup_scope only when enabled so the default-off call
            # signature stays byte-identical (test doubles stub the legacy kwargs).
            _scope_kw: _ScopeKw = (
                {
                    'use_cgroup_scope': True,
                    'scope_tag': scope_tag_for(config.project_root),
                    'slice_name': project_slice_name(config.fused_memory.project_id),
                    'cpu_weight': _resolve_scope_cpu_weight(config, role),
                    'memory_properties': config.verify_cgroup_memory.systemd_properties(),
                }
                if config.verify_use_cgroup_scope
                else {}
            )
            # Pass clock_stop only when enabled (mirrors _scope_kw pattern) so the
            # default-off call signature stays byte-identical for existing test doubles.
            _clock_kw: _ClockKw = (
                {
                    'clock_stop': ClockStopConfig(
                        marker_stop=config.verify_clock_stop_marker_stop,
                        marker_heartbeat=config.verify_clock_stop_marker_heartbeat,
                        marker_start=config.verify_clock_stop_marker_start,
                        heartbeat_idle_max=config.verify_clock_stop_heartbeat_idle_max,
                        max_total_secs=config.verify_clock_stop_max_total_secs,
                    ),
                }
                if config.verify_clock_stop_enabled
                else {}
            )
            # A segmented leg (chain_segments, resolved above) runs inside the
            # admission slot held ONCE around this whole block, so
            # slot-counting semantics are unchanged no matter how many
            # segments run.
            #
            # Co-occurrence guard (task 3478). An ATTRIBUTING junit report
            # and segmentation do not co-occur today: a caller-named report
            # with segment_chained_test is refused at entry, and the
            # role-derived report requires role=='merge' and breadth=='full'
            # while the one segmenting call site passes
            # `segment_chained_test=role != 'merge'`. So per-segment
            # attribution junit is deliberately UNWIRED, and node-id
            # attribution on this path comes from _extract_failing_test_ids
            # over the aggregated segment stdout instead. The task-path COST
            # record is per segment, each at its own path (task 5671), so it
            # does not warn.
            #
            # If a future change ever relaxes either gate, the tempting
            # "fix" is to hand every segment the SAME --junitxml path, which
            # is last-writer-wins: N pytest runs, one report, silently
            # describing only the last segment. Say so at the point it
            # becomes observable rather than letting it look like it worked.
            # Storm-safe without extra machinery: at most once per test leg,
            # and only in a configuration that does not exist today.
            if chain_segments is not None and junit.kind == 'attributing':
                logger.warning(
                    'Segmented verify (%d segments) co-occurs with a junit report '
                    'path at %s, which will NOT be written: per-segment attribution '
                    'junitxml is deliberately unwired (task 3478). These two do not '
                    'co-occur today — run_verification refuses a caller-named report '
                    'with segment_chained_test, and the role-derived report requires '
                    'role==\'merge\' with merge_verify_breadth==\'full\' while the one '
                    'segmenting call site passes segment_chained_test only for '
                    'role!=\'merge\' — so reaching here means that call site or one of '
                    'those gates changed. Do NOT resolve this by injecting one shared '
                    '--junitxml: %d pytest runs writing one path is last-writer-wins, '
                    'a report describing only the final segment. Node-id attribution '
                    'for THIS run remains available via _extract_failing_test_ids '
                    'over the aggregated segment stdout.',
                    len(chain_segments),
                    junit.leg_path,
                    len(chain_segments),
                )
            if chain_segments is not None:
                # Each segment's own xdist facts (task 5671) and C4 record (task
                # 6355), keyed by label and attached to its segment dict once
                # _run_segmented returns.
                segment_xdist: dict[str, dict] = {}
                segment_resources: dict[str, dict] = {}

                async def _run_one_segment(
                    segment_cmd: str,
                    segment_cwd: Path,
                    segment_timeout: float,
                    segment_label: str,
                ) -> tuple[int, str, bool]:
                    # The `-n` cap, cpu-governance and the nice prefix are all
                    # per-segment: each segment is its own subprocess, so each
                    # needs its own wrap.
                    #
                    # Per SEGMENT is the right granularity, not N times the
                    # parallelism (task 3478, correcting task 3338's comment):
                    # _run_segmented awaits `run_one` once per loop iteration,
                    # so segments run SEQUENTIALLY. A per-segment `-n N`
                    # therefore caps N workers at any instant — exactly what
                    # `-n N` means for a single pytest command. Without this
                    # the cap was silently dropped on this path, since the
                    # rewrite above lands on `cmd` while segments are built
                    # from `config_cmd`.
                    #
                    # BEFORE _govern_cpu_str — the SAME order as the
                    # unsegmented site above (and as the junitxml injection,
                    # which documents the constraint first): a governed
                    # command is an opaque outer `<exec> -- /bin/bash -c
                    # '...'` string that parse_config_command can no longer
                    # see as pytest. Governance is inert here
                    # (_resolve_governed_exec_path returns None for role !=
                    # 'merge', and segmentation only happens for role !=
                    # 'merge'), so ordering it first is defence in depth
                    # against a future change to that gate rather than a live
                    # dependency — but it is deliberately the same defence the
                    # unsegmented path takes, so widening the governance gate
                    # cannot make one path honour the operator's cap while the
                    # other silently discards it (the asymmetry task 3478
                    # exists to remove).
                    # The cost-record junit (task 5671) comes first, in the
                    # unsegmented site's order: junit, cap, xdist, governance.
                    reported = segment_cmd
                    segment_report = junit.segment_path(segment_label)
                    if segment_report is not None:
                        _clear_junit_report(segment_report)
                        reported = _with_junitxml_str(segment_cmd, str(segment_report))
                        assert reported is not None  # None only for a None input
                    segment_plugin_kw: _DefectPluginKw = {}
                    if inject_defect_plugin:
                        reported = _with_defect_plugin_str(reported)
                        assert reported is not None  # None only for a None input
                        segment_plugin_kw = _defect_plugin_kw(reported)
                    capped = reported
                    if pytest_n_capped:
                        capped = _with_pytest_numprocesses_str(
                            reported, config.verify_admission_pytest_n,
                        )
                        assert capped is not None  # None only for a None input
                    # Read at the unsegmented stamp's point, post-cap and
                    # pre-governance, for the same opaque-after-governance reason.
                    segment_xdist[segment_label] = _xdist_workers(capped, verify_env)
                    governed = _govern_cpu_str(
                        capped, _resolve_governed_exec_path(config, worktree, role),
                    )
                    assert governed is not None  # None only for a None input
                    if admission:
                        seg_prefix = _resolve_nice_prefix(config, role)
                        if seg_prefix:
                            governed = (
                                f'{shlex.join(seg_prefix)} /bin/bash -c {shlex.quote(governed)}'
                            )
                    segment_started_at = datetime.now(UTC).isoformat()
                    capture = await captures.enter_async_context(allocate_command_capture())
                    segment_outcome = await _run_cmd(
                        governed,
                        segment_cwd,
                        segment_timeout,
                        env=leg_env or None,
                        log_path=_stream_log_path(
                            f'{label}.{segment_label}', current_attempt,
                        ),
                        **_scope_kw,
                        **_clock_kw,
                        **segment_plugin_kw,
                        capture=capture,
                    )
                    segment_resources[segment_label] = _command_resources(
                        capture, label=label, segment=segment_label,
                        started_at=segment_started_at,
                    ).to_dict()
                    return segment_outcome

                rc, out, timed_out_flag, segment_dicts = await _run_segmented(
                    chain_segments,
                    run_one=_run_one_segment,
                    worktree=worktree,
                    # The single value run_verification already resolved via
                    # _resolve_verify_timeout governs the WHOLE segmented run,
                    # preserving today's total wall-clock contract exactly.
                    budget_secs=timeout,
                )
                # A not_run segment was never rendered, so it ran with nothing.
                segment_dicts = [
                    {
                        **seg,
                        'xdist': segment_xdist.get(seg['label']),
                        'resources': segment_resources.get(seg['label']),
                    }
                    for seg in segment_dicts
                ]
                scope_launch_refused = _segments_red_only_from_scope_launch_refusal(
                    segment_dicts,
                )
                resources = None
            else:
                segment_dicts = None
                capture = await captures.enter_async_context(allocate_command_capture())
                outcome = await _run_cmd(
                    cmd,
                    worktree,
                    timeout,
                    env=leg_env or None,
                    log_path=_stream_log_path(label, current_attempt),
                    **_scope_kw,
                    **_clock_kw,
                    **_plugin_kw,
                    capture=capture,
                )
                resources = _command_resources(
                    capture, label=label, segment=None, started_at=started_at,
                )
                rc, out, timed_out_flag = outcome
                scope_launch_refused = isinstance(outcome, ScopeLaunchRefused)
            # Both branches converge here, still INSIDE the slot and one
            # statement after the command returned. The clock and the load
            # window close at the SAME instant, so `duration_secs` and
            # `load` describe the same interval — and that interval is the
            # command's own, which is what `CheckRun.load` claims and what
            # `load_start`'s placement above is for. Closing them at the
            # `CheckRun` below instead put both ends past the slot release,
            # and on a contended host the release is exactly when the next
            # queued leg is admitted: the end reading would then include load
            # this command did not run under, the same distortion `load_start`
            # sits inside the slot to avoid, in the opposite direction. It
            # also swept in the post-run DIAGNOSTICS below — a lint leg's
            # `_report_ruff_config_escape` spawns a subprocess — which belong
            # to no command's duration. The window also closes before
            # `captures` removes the capture directories, a removal that spawns
            # an `rm -rf` child (orchestrator/tree_removal.py::remove_tree):
            # tests/test_verify_load_stamp.py::TestTheWindowClosesWhenTheCommandDoes::test_the_window_closes_before_the_capture_directories_are_removed.
            elapsed = clock() - t0
            load_end = _load_sample()
        slot_released = time.monotonic()
        # Mis-resolved interpreter (task 3367 / esc-3359-1): make the condition
        # LEGIBLE at the point it is observed. Classification alone routes the
        # merge lane correctly (ENV_TRANSIENT -> a loud infra_issue hold) but
        # says nothing about WHY; an operator reading hundreds of phantom
        # "could not be resolved" lines has no way to tell a mis-resolved
        # interpreter from a branch that genuinely dropped its dependencies.
        #
        # Structurally fires at most ONCE per failing check: this is the single
        # post-_run_cmd path, so hundreds of matching output lines collapse to
        # one statement with no de-dup counter. Uses the SAME shared predicate
        # the classifier does — one detection site, never a second copy of the
        # regex. The raw pyright text still streams to the per-leg log file
        # untouched; this line is an interpretation layered ON TOP of it, not a
        # replacement for it (loud-over-silent-degradation).
        # Ruff config-escape diagnostic (task 3922), sited alongside the
        # interpreter record below for the same reason: this is the single
        # post-_run_cmd path, so the record is structurally at-most-once.
        # Gated to where it can be true at all — a ruff-bearing LINT leg. Note
        # this passes `worktree`, the true worktree ROOT, NOT the leg's cwd:
        # under `_run_segmented` the cwd is a SUBDIRECTORY (see the anchor note
        # in `_run_cmd`), and the escape question is about the worktree
        # boundary, so the root is the only correct thing to ask about. The GATE
        # is load-bearing, not decorative: without it the probe would spawn on
        # the test and type legs too, where its answer is meaningless, and it
        # matches ruff by TOKEN rather than substring so a lint command that
        # merely MENTIONS ruff in a filename does not spend a probe (both
        # pinned by
        # test_verify_ruff_config_boundary.py::TestEscapeProbeIsGated). Fires
        # on green legs too: the escape is about which RULE SET ran, which is
        # exactly the question a green result cannot answer for itself.
        if label is LegSlot.LINT and _command_invokes_ruff(config_cmd):
            await _report_ruff_config_escape(worktree)
        if rc != 0 and is_interpreter_missing_workspace_packages(out):
            logger.error(
                'Verification %r check failed against a Python interpreter that '
                'has NONE of the workspace third-party packages: %d distinct '
                'top-level modules are unresolved, including baseline dev '
                'dependencies. This is an ENVIRONMENT mis-resolution, NOT a '
                'branch defect — pyright resolved an interpreter from the '
                'ambient VIRTUAL_ENV/PATH (which verify strips deliberately) '
                'instead of this worktree\'s own .venv. Fix surface: pin '
                '[tool.pyright] venvPath/venv in the checked subproject\'s '
                'pyproject.toml. See task 3367 / esc-3359-1.',
                label.value,
                len(unresolved_top_level_modules(out)),
            )
        return CheckRun(
            label=label,
            # Deliberately the ORIGINAL full chain even on the segmented path:
            # it feeds _persist_attempt_logs/_build_summary_payload/
            # _summarize_checks, so preserving it keeps every persisted
            # artifact and every failure classification identical. Task 3338
            # changes execution TOPOLOGY and REPORTING, not what any command
            # is. The per-segment `-n` cap below is layered onto the SEGMENT
            # for the same reason the nice prefix and cpu-governance are: an
            # execution detail, not the persisted config command.
            #
            # Task 3478 settled the two dispositions task 3338 recorded here
            # as follow-ups:
            #
            # - ATTRIBUTION junit is NOT wired per segment: it requires
            #   role=='merge' while segmentation requires role!='merge', so it
            #   is unreachable by construction. Node-id attribution here comes
            #   from _extract_failing_test_ids over the aggregated segment
            #   stdout, and the guard above warns if either gate ever relaxes.
            #   The cost-record junit IS per segment (task 5671).
            #
            # - apply_pytest_numprocesses IS now applied per segment, inside
            #   _run_one_segment. Its gate's roles (the admission-gated ones)
            #   are exactly the segmented-path roles, so it was never exempt —
            #   just silently dropped, the rewrite landing on `cmd` while
            #   segments are built from `config_cmd`. Segments run
            #   sequentially, so a per-segment `-n N` keeps its single-command
            #   meaning (N workers at any instant) rather than multiplying
            #   parallelism by the segment count.
            cmd=config_cmd,
            rc=rc,
            output=out,
            timed_out=timed_out_flag,
            started_at=started_at,
            duration_secs=elapsed,
            segments=segment_dicts,
            # Paired with `duration_secs` deliberately: the same instant that
            # closes the clock closes the load window, so the two describe the
            # same interval. Both are taken where the command returns, inside
            # the slot — see the note at that site for why the pair may not
            # close here.
            #
            # ONE assembly serves BOTH execution branches — unlike the `-n` cap
            # above, which genuinely needs two sites. Not an oversight, and the
            # difference is structural: the cap rewrites the COMMAND, and the
            # segmented path builds its commands from `config_cmd` rather than
            # `cmd`, so the rewrite misses them (the asymmetry task 3478
            # removed). The stamp attaches to the CheckRun, and both branches
            # return through this single construction.
            load={'start': load_start, 'end': load_end, 'xdist': xdist},
            slot_wait_secs=slot_wait_secs,
            admission=None if grant is None else AdmissionLeg.of(
                grant, slot_taken=slot_taken, released=slot_released,
                rc=rc, timed_out=timed_out_flag,
            ),
            scope_launch_refused=scope_launch_refused,
            resources=resources,
        )

    async def _run_or_skip_timed(
        cmd: str | None,
        *,
        label: LegSlot,
        current_attempt: int,
    ) -> CheckRun:
        """One leg invocation under its own fresh REIFY_VERIFY_EVENT_LOG channel,
        read back onto ``CheckRun.event_channel``, and its own private
        PYTEST_DEBUG_TEMPROOT, removed once the leg has ended; every pytest
        session in the leg keeps its tree until then (task 11079).
        ``CheckRun.skipped`` when *cmd* is None.
        """
        if cmd is None:
            return CheckRun.skipped(label)
        async with private_pytest_temp_root() as temp_root:
            with allocate_verify_event_log(role=role) as event_log:
                run = await _run_leg_command(
                    cmd, label=label, current_attempt=current_attempt,
                    leg_env=temp_root.export_into(
                        event_log.export_into(verify_env), overlaid_on=os.environ,
                    ),
                )
                channel = event_log.read()
        _log_event_channel(label, channel)
        return replace(run, event_channel=channel)

    # Cold-verify shared-venv pre-provision (task 2997, esc-2913-3): populate
    # the shared .venv ONCE, synchronously, before the concurrent test/lint/type
    # gather below, so the full-repo-scope root LINT/TYPE commands don't race the
    # TEST-driven `uv run pytest` sync and fail spuriously on an empty venv.
    # Gated on is_cold — the race's defining condition (a cold/possibly-empty
    # venv) — so it is a no-op on warm lanes and also covers the post-merge
    # type-only pyright path (test/lint=None → no TEST leg to populate the venv).
    # No-op when the knob is unset (project-agnostic empty default).
    if is_cold:
        await _preprovision_shared_venv(
            worktree, config, verify_env=verify_env, timeout=timeout,
        )

    test_runs: list[CheckRun] = []
    retries = 0
    while True:
        # attempt_id is the persistence ID handed in by the caller (or None for
        # callers that don't persist).  We use it directly as the streaming
        # attempt index so the streamed log path lines up with the path
        # ``_persist_attempt_logs`` computes below; this loop's local
        # ``retries`` counter is for retry bookkeeping only.
        current_attempt_id = attempt_id if attempt_id is not None else 0
        # `attempt` is assigned unconditionally here, before the loop's only
        # `break` below, so it is always bound whenever the loop exits — no
        # pre-loop sentinel scaffolding needed.
        if concurrent:
            attempt = VerifyAttempt(list(await gather_unwound(
                _run_or_skip_timed(test_cmd, label=LegSlot.TEST, current_attempt=current_attempt_id),
                _run_or_skip_timed(lint_cmd, label=LegSlot.LINT, current_attempt=current_attempt_id),
                _run_or_skip_timed(type_cmd, label=LegSlot.TYPE, current_attempt=current_attempt_id),
            )))
        elif lint_first:
            # Merge-role fail-fast: run lint first; on a lint failure, short-
            # circuit — record test+type as skipped (vacuous rc=0 passes) and
            # let the attempt fail on the lint leg, so a lint-only-red merge
            # skips the long test phase entirely.
            lint_run = await _run_or_skip_timed(lint_cmd, label=LegSlot.LINT, current_attempt=current_attempt_id)
            if lint_run.rc != 0:
                attempt = VerifyAttempt([
                    CheckRun.skipped(LegSlot.TEST), lint_run, CheckRun.skipped(LegSlot.TYPE),
                ])
            else:
                # Lint green: run test+type, then assemble in canonical
                # [test, lint, type] order (not execution order) so the green-
                # path VerifyResult and persisted artifacts stay byte-identical
                # to the plain-sequential branch below.
                test_run = await _run_or_skip_timed(test_cmd, label=LegSlot.TEST, current_attempt=current_attempt_id)
                type_run = await _run_or_skip_timed(type_cmd, label=LegSlot.TYPE, current_attempt=current_attempt_id)
                attempt = VerifyAttempt([test_run, lint_run, type_run])
        else:
            attempt = VerifyAttempt([
                await _run_or_skip_timed(test_cmd, label=LegSlot.TEST, current_attempt=current_attempt_id),
                await _run_or_skip_timed(lint_cmd, label=LegSlot.LINT, current_attempt=current_attempt_id),
                await _run_or_skip_timed(type_cmd, label=LegSlot.TYPE, current_attempt=current_attempt_id),
            ])

        test_runs.append(attempt.test)
        if attempt.passed or not attempt.pure_timeout_failure or retries >= max_retries:
            break

        retries += 1
        timed_out_names = [c.label for c in attempt.checks if c.timed_out]
        logger.warning(
            'Verification hit timeout on %s; retry %d/%d',
            ','.join(timed_out_names), retries, max_retries,
        )

    # Classify timed_out: true only when the final failure was a pure timeout
    # (no real non-timeout failure mixed in).
    timed_out = (not attempt.passed) and attempt.pure_timeout_failure

    # Build summary/category/cause_hint (shared with the env-recovery retry
    # below via _summarize_checks — see task 2048 code_duplication fix).
    leg_categories = attempt.classify_failing_legs()
    passed, category, cause_hint, summary, failing_leg_categories = _summarize_checks(
        attempt.test.rc, attempt.test.output, attempt.test.timed_out, attempt.test.cmd,
        attempt.lint.rc, attempt.lint.output, attempt.lint.timed_out, attempt.lint.cmd,
        attempt.type.rc, attempt.type.output, attempt.type.timed_out, attempt.type.cmd,
        test_duration=attempt.test.duration_secs,
        lint_duration=attempt.lint.duration_secs,
        type_duration=attempt.type.duration_secs,
        leg_categories=leg_categories,
        module=module_prefix,
    )
    if timed_out:
        summary = f'Verification timed out after {max_retries} retries' if max_retries > 0 else 'Verification timed out'

    # Bounded env-recovery retry: a shared-venv mutation (a concurrent `uv
    # sync` elsewhere vanishing xdist/pip mid-run) is an infra transient of the
    # TEST leg, not a code regression, so only the test command is re-run,
    # once and forced serial. A green re-run means the env recovered; a re-run
    # still ENV_TRANSIENT stays environmental; any other result is reported.
    #
    # It fires on the test leg's OWN classification: guard 3 makes
    # ENV_TRANSIENT reachable from lint/type legs, and the run-wide category
    # is the worst across legs, so neither says whether the test leg needs
    # recovery (task #4103).
    #
    # The vanished-xdist/pip signatures and the serial rewrite apply only to
    # a test command resolving to ToolKind.PYTEST; any other test command
    # classified ENV_TRANSIENT is re-run unchanged (_serial_pytest_str).
    if leg_categories.get(LegSlot.TEST) == FailureCategory.ENV_TRANSIENT:
        recovered_test_cmd = _serial_pytest_str(attempt.test.cmd, invocation_dir=worktree)
        logger.warning(
            'Verification hit an environmental shared-venv transient '
            '(vanished xdist/pip); retrying test command once, forced serial, '
            'with the addopts verify_cmd.py::serial_pytest keeps: %s',
            recovered_test_cmd,
        )
        new_test = await _run_or_skip_timed(
            recovered_test_cmd, label=LegSlot.TEST, current_attempt=current_attempt_id,
        )
        test_runs.append(new_test)

        # Only the test leg was re-run, so lint/type are carried over; the same
        # VerifyAttempt properties the loop above read recompute timed_out, so
        # the 6-clause consistency holds for the recovery run too.
        attempt = attempt.with_rerun(new_test)
        timed_out = (not attempt.passed) and attempt.pure_timeout_failure

        leg_categories = attempt.classify_failing_legs()
        passed, category, cause_hint, summary, failing_leg_categories = _summarize_checks(
            attempt.test.rc, attempt.test.output, attempt.test.timed_out, attempt.test.cmd,
            attempt.lint.rc, attempt.lint.output, attempt.lint.timed_out, attempt.lint.cmd,
            attempt.type.rc, attempt.type.output, attempt.type.timed_out, attempt.type.cmd,
            test_duration=attempt.test.duration_secs,
            lint_duration=attempt.lint.duration_secs,
            type_duration=attempt.type.duration_secs,
            leg_categories=leg_categories,
            module=module_prefix,
        )
        if timed_out:
            # Distinct wording from the first-pass timeout summary: this
            # timeout happened on the single bounded env-recovery retry, not
            # the pure-timeout retry loop, so "after {max_retries} retries"
            # would misdescribe it.
            summary = 'Verification timed out during env-recovery retry'

    _warn_if_type_leg_read_partially_provisioned_venv(attempt)

    # Bare pytest-xdist worker-crash retry (task 2365): under host overload a
    # starved xdist worker is os._exit()'d by pytest-timeout's thread method,
    # and --max-worker-restart=0 (task 1907, kept intentionally at 0) turns
    # that into a bare "node down: Not properly terminated" / "worker gwN
    # crashed" failure attributed to whatever test happened to be running —
    # not a real code regression (esc-2286-21). _is_bare_xdist_worker_crash
    # is the conservative discriminator: it returns False (no reclassify)
    # whenever a genuine pytest failure marker is also present, so a real
    # failure is never masked. The gate also requires lint_rc == 0 and
    # type_rc == 0: the discriminator only inspects test_out for pytest
    # failure markers, so without this a genuine, co-occurring lint/type
    # regression would be silently diverted onto the infra-retry path
    # instead of being surfaced as its own test_failure. Requiring both
    # other legs to be clean means the reclassification only fires when the
    # crashed test leg is the ONLY non-zero check. Gated on
    # `not is_merge_verify` — mirrors the _mark_verify_warm precedent below
    # — because the merge path (merge_queue.py) has no VerifyInfraError
    # handler and an uncaught raise there would stall the merge queue.
    # Raising (rather than returning a failure category) only after the
    # persistence block below has persisted and archived the attempt's logs
    # (task 5527), so the human who resolves a resulting infra_hold has them,
    # routes through the EXISTING bounded exponential-backoff retry
    # (_run_scoped_verification_with_infra_retry in workflow.py) instead of
    # the debugfix loop's DEBUGGER invocation — the task-path's only
    # auto-retry-without-debugging mechanism.
    #
    # Known accepted tradeoff: a genuine, deterministically-reproducible
    # regression that hangs (e.g. an infinite loop) will, under xdist +
    # pytest-timeout's thread-kill method, also os._exit() the worker and
    # produce this identical bare "node down" signature with no FAILED/E/
    # summary marker — indistinguishable from a host-overload crash by
    # signature alone. Such a hang is routed to the bounded infra retry
    # instead of straight to the debugger; unlike an overload flake it will
    # recur on every retry (a hang doesn't self-heal), so it exhausts the
    # retry window and lands in infra_hold + escalate_to_human rather than
    # being auto-debugged immediately. That is a fail-safe outcome (a human
    # sees it, nothing is silently greened), not a fail-fast one, and is
    # judged acceptable against the status quo of burning debugger
    # iterations on non-reproducible overload flakes.
    #
    # The same tradeoff covers a regression that makes the in-flight test
    # deterministically CRASH its worker (a segfault, an OOM kill): the FAILED
    # line xdist synthesizes for that test is crash-attributed (task 5082), so
    # it too takes the bounded infra retry and, recurring, infra_hold +
    # escalate_to_human instead of the debugger.
    bare_xdist_crash = (
        not is_merge_verify
        and attempt.test.rc != 0
        and attempt.lint.rc == 0
        and attempt.type.rc == 0
        and _is_bare_xdist_worker_crash(attempt.test.output)
    )
    if bare_xdist_crash:
        logger.warning(
            'Task %s: bare pytest-xdist worker crash detected (module_prefix=%r) '
            'with no real failure marker in test output — reclassifying as '
            'transient infra (xdist_worker_crash) and raising VerifyInfraError '
            'for the bounded whole-suite retry instead of invoking the debugger',
            task_id, module_prefix,
        )
        cause_hint = f'{cause_hint} | reclassified as transient infra (xdist_worker_crash)'

    # Name the unrun segments in the one-line verdict (task 3338 / esc-3062-2).
    # `_summarize_checks` already surfaces the NOT RUN block's "unknown is not a
    # pass" wording, so the run is correctly non-green — but non-green is not
    # the same as legible: without the labels a triaging agent still cannot tell
    # WHICH subprojects have no result, which is the human-time cost the whole
    # task is about.
    #
    # Deliberately a small local append rather than a change to
    # `_summarize_checks`: that function's wide positional signature is shared
    # with the env-recovery retry path, and both of its call sites are above, so
    # editing it would be an unrequested blast radius for a purely additive
    # verdict detail. Placed here — after BOTH `_summarize_checks` calls and
    # before `runs`/persistence — so the augmented hint reaches
    # `_persist_attempt_logs`/`archive_verify_logs` too, not just the
    # returned VerifyResult.
    _not_run_labels = [
        seg['label']
        for seg in (attempt.test.segments or [])
        if seg.get('status') == 'not_run'
    ]
    if _not_run_labels:
        cause_hint = f'{cause_hint} | segments not run: {", ".join(_not_run_labels)}'

    # Hoist runs list so both the merge-path and task-path branches can use it.
    runs = [c.to_dict() for c in attempt.checks]

    worktree_log_paths: list[str] = []
    archive_log_paths: list[str] = []
    if role == 'merge':
        # Merge worktrees have .task/ scrubbed by design (git_ops.py); there
        # are no worktree log files to copy.  Write directly to the durable
        # archive instead.  No deny-list check: on the merge path there is no
        # debugger loop — every failure goes straight to a human/steward —
        # so infra_timeout and test_failure (the exact categories that
        # distinguish timeout-vs-real-failure) must be archived
        # unconditionally.  archive_root is not None is the discriminator
        # that auto-excludes cold-shadow / drift paths (left at None).
        if archive_root is not None and task_id is not None and not passed:
            try:
                arch_paths = archive_verify_logs(
                    runs, archive_root, task_id, _archive_attempt_id(attempt_id),
                    category, cause_hint, module_prefix=module_prefix,
                    role=role,
                )
                archive_log_paths = [str(p) for p in arch_paths]
            except Exception as exc:
                logger.warning(
                    'run_verification: merge archival error (non-fatal): %s', exc,
                )
    elif attempt_id is not None and task_id is not None:
        # Task path: one summary record and one archive stamp per attempt.
        # The summary is archived first, green or red, so a failure persisting
        # to worktree/.task/verify/ cannot suppress it; the logs follow it
        # into the archive only when the category warrants it.
        try:
            summary_record = _build_summary_payload(
                runs, category, cause_hint, role=role,
            )
            stamp = _archive_stamp()
            _archive_attempt_summary(
                summary_record, archive_root, task_id, attempt_id,
                module_prefix=module_prefix, stamp=stamp,
            )
            wt_paths = _persist_attempt_logs(
                worktree, attempt_id, runs, summary_record, module_prefix=module_prefix,
            )
            worktree_log_paths = [str(p) for p in wt_paths]
            arch_paths = _archive_attempt_log(
                wt_paths, archive_root, task_id, attempt_id, category, stamp=stamp,
                infra_reclassified=bare_xdist_crash,
            )
            archive_log_paths = [str(p) for p in arch_paths]
        except Exception as exc:
            logger.warning('run_verification: persistence error (non-fatal): %s', exc)

    if bare_xdist_crash:
        raise VerifyInfraError(
            phase='xdist_worker_crash', errno=None,
            message=_xdist_crash_message(
                attempt.test.output, worktree_log_paths, archive_log_paths,
            ),
        )

    # Max for concurrent legs, sum for serial, carried-over legs excluded.
    _wall_secs = attempt.wall_secs(concurrent=concurrent)

    # Task μ: parse the junit report written (if any) by the injection above.
    # None when the report does not attribute failures (not a full-breadth
    # merge verify) or is missing/unparseable (nothing ever injected
    # the flag, or the test leg was skipped/crashed before writing it) — the
    # B3 degrade signal. See _extract_test_ids_from_junit's docstring.
    failing_test_ids: list[str] | None = None
    skipped_test_ids: list[str] | None = None
    junit_testcases: int | None = None
    if junit.kind == 'attributing':
        assert junit.leg_path is not None  # _JunitReportPlan pairs them
        junit_ids = _extract_test_ids_from_junit(junit.leg_path)
        if junit_ids is not None:
            failing_test_ids, skipped_test_ids, junit_testcases = junit_ids
    owned_reports = junit.reports_to_archive(attempt.test.segments)
    if junit.kind == 'cost' and in_verify_cache:
        junit_testcases = await _junit_testcases_of(owned_reports)
    # The report dies with its worktree; the LOG archival above is gated on
    # `not passed`, this deliberately is not. The gzip runs off the event
    # loop, which also carries the scheduler, the MCP server and the merge
    # worker: ~0.2s per 6MB report, and a segmented task leg archives several.
    # A runner has no archive: its reports leave as `junit_reports` instead.
    archived_reports = owned_reports if archive_root is not None else []
    for report, segment_label in archived_reports:
        await asyncio.to_thread(
            _archive_junit_report,
            report, archive_root, task_id, _archive_attempt_id(attempt_id),
            module_prefix=module_prefix, segment_label=segment_label,
        )
    failing_test_ids_by_module = (
        {module_prefix: failing_test_ids}
        if module_prefix is not None and failing_test_ids is not None
        else None
    )

    result = VerifyResult(
        passed=attempt.passed,
        test_output=attempt.test.output,
        lint_output=attempt.lint.output if attempt.lint.rc != 0 else '',
        type_output=attempt.type.output if attempt.type.rc != 0 else '',
        test_leg_failed=attempt.test.rc != 0,
        summary=summary,
        timed_out=timed_out,
        cause_hint=cause_hint,
        category=category,
        worktree_log_paths=worktree_log_paths,
        archive_log_paths=archive_log_paths,
        duration_secs=_wall_secs,
        failing_test_ids=failing_test_ids,
        skipped_test_ids=skipped_test_ids,
        failing_test_ids_by_module=failing_test_ids_by_module,
        failing_leg_categories=failing_leg_categories,
        run_all_failed_members=(
            attempt.test.event_channel.failed_run_all_members()
            if attempt.test.event_channel is not None else None
        ),
        admission_legs=tuple(run.admission for run in test_runs if run.admission is not None) or None,
        units=tuple(
            verify_evidence.module_leg_unit(module_prefix, check.label, check.rc)
            for check in attempt.checks if check.cmd is not None
        ),
        cache_record=CacheRecord(
            role=role, modes=config.verify_cache,
            legs=_leg_runs(attempt.checks, module_config, junit_testcases=junit_testcases),
        ) if in_verify_cache else None,
        junit_reports=tuple(
            JunitReportRef(report, module_prefix, segment_label) for report, segment_label in owned_reports
        ),
    )

    # Mark the worktree warm whenever the build completed (no pure timeout),
    # so subsequent verifies use the faster warm timeout.  The marker is
    # per-subproject (keyed by module_prefix) so a concurrent sibling
    # subproject that times out remains cold on the next attempt.
    # Skip the marker for merge-queue verifies: merge worktrees are
    # ephemeral (cleaned up right after), and their `.task/` dir is absent
    # anyway — `_mark_verify_warm` would be a no-op, but the skip keeps the
    # intent explicit.
    if not result.timed_out and not is_merge_verify:
        _mark_verify_warm(worktree, module_prefix)

    if passed:
        logger.info('Verification passed: %s', summary)
    else:
        # Use the richer format when we have a category and a persisted log path —
        # this avoids dumping the raw blob into the orchestrator log.
        if result.category and result.worktree_log_paths:
            hint_part = result.cause_hint or '<no hint>'
            log_ref = result.worktree_log_paths[0]
            log_msg = 'Verification failed: %s — %s (full log: %s)'
            if timed_out:
                logger.warning(log_msg, result.category, hint_part, log_ref)
            else:
                logger.info(log_msg, result.category, hint_part, log_ref)
        else:
            # Legacy format — no log path available (merge-queue, review-checkpoint,
            # or path outside .task/).
            detail_tail = f' — {cause_hint}' if cause_hint else ''
            if timed_out:
                logger.warning('Verification failed: %s%s', summary, detail_tail)
            else:
                logger.info('Verification failed: %s%s', summary, detail_tail)
    return result


async def _junit_testcases_of(reports: list[tuple[Path, str | None]]) -> int | None:
    """The testcases the cost *reports* hold together; None when any is missing or unparseable."""
    counts = [await asyncio.to_thread(_extract_test_ids_from_junit, report) for report, _ in reports]
    if not counts or any(ids is None for ids in counts):
        return None
    return sum(ids.testcases for ids in counts if ids is not None)


def _leg_runs(
    checks: Iterable[CheckRun], module_config: ModuleConfig | None, *, junit_testcases: int | None,
) -> tuple[LegRun, ...]:
    """What each check that ran says about recording its green (verify_cache/policy.py::LegResult)."""
    never_cache = module_config is not None and module_config.verify_cache == 'never'
    prefix = module_config.prefix if module_config is not None else None
    return tuple(
        LegRun(verify_evidence.module_leg_name(prefix, check.label), LegResult(
            leg=verify_evidence.Leg(check.label), rc=check.rc, timed_out=check.timed_out,
            trivial=False, flake_suppressed=False, never_cache=never_cache,
            junit_tests=junit_testcases if check.label == verify_evidence.Leg.TEST else None,
            collected=(
                pytest_reported_when_complete(check.output)
                if check.label == verify_evidence.Leg.TEST else None
            ),
        ))
        for check in checks if check.cmd is not None
    )


def _aggregate_failing_ids_by_module(
    results: list[VerifyResult],
) -> dict[str, list[str]] | None:
    """Merge the children's module attribution; None unless every collecting child has one."""
    collecting = [r for r in results if r.failing_test_ids is not None]
    if not collecting:
        return None
    merged: dict[str, set[str]] = {}
    for r in collecting:
        if r.failing_test_ids_by_module is None:
            return None
        for prefix, ids in r.failing_test_ids_by_module.items():
            merged.setdefault(prefix, set()).update(ids)
    return {prefix: sorted(ids) for prefix, ids in merged.items()}


def _aggregate_run_all_failed_members(results: list[VerifyResult]) -> list[str] | None:
    # Two channels cannot be unioned: [] conflates "none failed" with "refused to narrow".
    carried = [r.run_all_failed_members for r in results if r.run_all_failed_members is not None]
    if not carried:
        return None
    return list(carried[0]) if len(carried) == 1 else []


def _aggregate_units(results: list[VerifyResult]) -> tuple[verify_evidence.VerifyUnit, ...] | None:
    # Fail closed: a partial list would read as a module whose legs never ran.
    if any(r.units is None for r in results):
        return None
    return tuple(unit for r in results for unit in r.units or ())


def _aggregate_results(results: list[VerifyResult]) -> VerifyResult:
    """Merge per-subproject VerifyResults into one."""
    if len(results) == 1:
        return results[0]

    passed = all(r.passed for r in results)
    test_output = '\n'.join(r.test_output for r in results if r.test_output)
    lint_output = '\n'.join(r.lint_output for r in results if r.lint_output)
    type_output = '\n'.join(r.type_output for r in results if r.type_output)

    # Aggregate timed_out: true only when every failing subproject failed
    # purely due to timeout.  A single real failure poisons the signal.
    failing = [r for r in results if not r.passed]
    timed_out = (not passed) and bool(failing) and all(r.timed_out for r in failing)

    if timed_out:
        summary = 'Verification timed out'
    else:
        parts = []
        if any('tests failed' in r.summary for r in results):
            parts.append('tests failed')
        if any('lint issues' in r.summary for r in results):
            parts.append('lint issues')
        if any('type errors' in r.summary for r in results):
            parts.append('type errors')
        # task 3173: the three literals above are the ONLY fragments this
        # substring scan knows about, so a signal-kill note from
        # `_summarize_checks` matched none of them and a multi-subproject
        # verify silently degraded to a bare 'Failures: ' with no parts at
        # all — erasing the one fact that says the run produced no verdict.
        # Carry every distinct no-verdict note through verbatim, in child
        # order, de-duplicated: only identical notes collapse (such as two
        # unlabelled children), since each module's note names its module.
        for r in results:
            for fragment in r.summary.removeprefix('Failures: ').split(_SUMMARY_FRAGMENT_SEPARATOR):
                if is_no_verdict_summary(fragment) and fragment not in parts:
                    parts.append(fragment)
        summary = 'All checks passed' if passed else f'Failures: {_SUMMARY_FRAGMENT_SEPARATOR.join(parts)}'

    # A failing verdict joins only its failing children's hints, so replay
    # provenance on a passing child never enters a failure signature.
    cause_hint = ' | '.join(r.cause_hint for r in (results if passed else failing) if r.cause_hint)

    # Pick the worst child category by priority.
    # Empty string is filtered out to avoid pulling the aggregate to '' when
    # legacy callers (no-persistence path) produced results with no category.
    # 'passed' is intentionally included when present — _worst_category correctly
    # orders failures above 'passed', so a mix of passing and failing children
    # still resolves to the worst failure.  If all children pass the aggregate
    # category will be 'passed', which is the correct result.
    child_categories = [r.category for r in results if r.category]
    category = _worst_category(child_categories) if child_categories else ''

    # Flatten per-child log path lists.
    worktree_log_paths: list[str] = []
    archive_log_paths: list[str] = []
    for r in results:
        worktree_log_paths.extend(r.worktree_log_paths)
        archive_log_paths.extend(r.archive_log_paths)

    # Task μ: aggregate failing_test_ids — None iff EVERY child's is None
    # (nothing collected anywhere: no merge+full module in this run, or
    # every junit report was unreadable), else the sorted, de-duped union of
    # every non-None child list. A None child contributes nothing but does
    # NOT suppress a sibling's collected ids, and a child that collected an
    # empty list ([] — "clean") still makes the aggregate non-None, distinct
    # from a child that never collected at all (None) — see
    # VerifyResult.failing_test_ids's docstring.
    _child_failing_ids = [r.failing_test_ids for r in results if r.failing_test_ids is not None]
    failing_test_ids = (
        sorted({fid for ids in _child_failing_ids for fid in ids}) if _child_failing_ids else None
    )
    # Same None-child rule, but fail closed on an unattributed collecting
    # child — see VerifyResult.failing_test_ids_by_module.
    failing_test_ids_by_module = _aggregate_failing_ids_by_module(results)

    # Task 3226: aggregate skipped_test_ids by the IDENTICAL rule. The
    # None-contributes-nothing half is what matters here: a module that
    # collected no junit (OPAQUE command, breadth != full) knows nothing about
    # skips, and letting it poison the aggregate to None would discard a
    # SIBLING module's real, collected skip evidence — returning the whole run
    # to the can't-tell state this field exists to escape. Note this is the
    # failing_test_ids rule, NOT the deliberately-different fail-closed rule
    # used by failing_leg_categories just below.
    _child_skipped_ids = [r.skipped_test_ids for r in results if r.skipped_test_ids is not None]
    skipped_test_ids = (
        sorted({sid for ids in _child_skipped_ids for sid in ids}) if _child_skipped_ids else None
    )

    # Task 3173 review amendment: union the per-leg categories across FAILING
    # children only, order-preserved and de-duplicated (same deterministic
    # style as the kill-note fragment merge above).  A PASSING child has no
    # failing legs to report, so its value is irrelevant and never consulted.
    #
    # Deliberately UNLIKE failing_test_ids immediately above, which treats a
    # None child as "contributed nothing": here a FAILING child whose value is
    # None POISONS the aggregate to None.  The consumer (merge_queue's veto
    # gate) may only decline to veto when EVERY failing leg is verdict-less, so
    # an unrecorded failing child means the aggregate cannot make that claim —
    # fail CLOSED rather than silently answering for legs it never saw.
    failing_leg_categories: list[str] | None = []
    for r in failing:
        if r.failing_leg_categories is None:
            failing_leg_categories = None
            break
        for leg_category in r.failing_leg_categories:
            if leg_category not in failing_leg_categories:
                failing_leg_categories.append(leg_category)

    return VerifyResult(
        passed=passed,
        test_output=test_output,
        lint_output=lint_output,
        type_output=type_output,
        summary=summary,
        timed_out=timed_out,
        cause_hint=cause_hint,
        category=category,
        worktree_log_paths=worktree_log_paths,
        archive_log_paths=archive_log_paths,
        # Wall-clock approximation: modules run concurrently via asyncio.gather
        # so the slowest module dominates the total elapsed time.  Single-module
        # tasks hit the len==1 fast path above and carry the exact value.
        duration_secs=max((r.duration_secs for r in results), default=0.0),
        failing_test_ids=failing_test_ids,
        skipped_test_ids=skipped_test_ids,
        failing_test_ids_by_module=failing_test_ids_by_module,
        failing_leg_categories=failing_leg_categories,
        run_all_failed_members=_aggregate_run_all_failed_members(results),
        test_leg_failed=any(r.test_leg_failed for r in results),
        admission_legs=tuple(leg for r in results for leg in (r.admission_legs or ())) or None,
        units=_aggregate_units(results),
        cache_record=CacheRecord.concat(r.cache_record for r in results),
        junit_reports=tuple(report for r in results for report in r.junit_reports),
    )


async def run_full_verification(
    project_root: Path,
    config: OrchestratorConfig,
    *,
    force_rediscover: bool = False,
    role: Literal['merge', 'task', 'background'] = 'task',
    max_retries: int | None = None,
    event_store: 'EventStore | None' = None,
) -> VerifyResult:
    """Run verification for ALL subprojects against the project root.

    Unlike run_scoped_verification, this runs full (unscoped) test suites
    for every subproject that has an orchestrator.yaml. Used by review
    checkpoints to check integration health across the whole codebase.

    *role* is threaded to every internal :func:`run_verification` call
    (both the per-subproject fan-out and the no-subproject global-fallback
    branch).  Defaults to ``'task'``, which keeps the primary production
    caller ``review_checkpoint.py`` (and every other existing caller)
    byte-identical.  ``run_main_tip_sweep`` passes ``role='background'`` so
    the sweep's fan-out runs in the nice-19/ionice-idle CPU tier.  Admission,
    however, comes from the SHARED task pool (``verify_admission_task_slots``
    — no dedicated background pool exists), so at the default single slot a
    sweep leg can add latency to task verifies while it holds the slot.
    Accepted trade-off (operator ruling 2026-08-12, task-2391 suggestion):
    one pool is the admission gate's entire point — a single bound on total
    concurrent pytest — and the inversion is per-leg-bounded and latency-only.

    *max_retries* overrides ``config.verify_timeout_retries`` for every
    internal :func:`run_verification`; ``None`` keeps the config default, and
    ``run_main_tip_sweep`` passes ``0`` (task 5812).

    A gated *role* verifies its subprojects as ONE admission plan, recorded on
    *event_store* as a ``verify_admission_plan`` event (task 5628; see
    :func:`_recorded_admission_plan`).

    Discovery reuse: ``config._module_configs`` uses a sentinel of ``None`` to
    mean "discovery never ran".  When it holds any dict (including ``{}``,
    meaning discovery ran and found no subprojects) and *project_root* resolves
    to the same absolute path as ``config.project_root``, the pre-discovered
    dict is reused directly and no additional filesystem walk is performed.  A
    fresh walk via ``_discover_module_configs`` is retained as a fallback for
    two cases: (1) *project_root* differs from ``config.project_root``; or (2)
    the config was constructed without going through ``load_config`` (e.g.
    direct instantiation in tests) so ``_module_configs`` is still ``None``.

    **Staleness note**: the reuse path reads a load_config-time snapshot, so a
    subproject whose ``orchestrator.yaml`` is added or merged *after* startup
    is absent from full verification for the remainder of the run.  This is an
    intentional trade-off: the snapshot eliminates the redundant filesystem walk
    on the hot production review-checkpoint path, where the vast majority of
    runs see a stable module set.  A mid-run addition is rare; documenting the
    trade-off and providing an explicit escape hatch is the right balance.

    To force fresh discovery (e.g. after a merge that introduces a new module),
    pass ``force_rediscover=True``.  The primary production caller
    ``review_checkpoint.py`` does **not** pass this flag — it keeps the fast
    snapshot path.  The ``force_rediscover`` parameter is keyword-only so call
    sites that opt in must state the intent explicitly.
    """
    from orchestrator.config import _discover_module_configs

    resolved = project_root.resolve()
    if not force_rediscover and config._module_configs is not None and resolved == config.project_root:
        module_configs = config._module_configs
    else:
        module_configs = _discover_module_configs(project_root)
    admission_plan = begin_plan(role, task_id=None)

    async def verify_all() -> VerifyResult:
        if not module_configs:
            logger.info('Full verification: no subproject configs — using global')
            return await run_verification(
                project_root, config, role=role, max_retries=max_retries,
                admission_request=plan_request(admission_plan, None),
            )
        logger.info(
            'Full verification: running %d subprojects in parallel',
            len(module_configs),
        )
        results = await gather_unwound(
            *(
                run_verification(
                    project_root, config, mc, role=role, max_retries=max_retries,
                    admission_request=plan_request(admission_plan, mc.prefix),
                )
                for mc in module_configs.values()
            )
        )
        return _aggregate_results(list(results))

    return await _recorded_admission_plan(config, event_store, admission_plan, verify_all())


async def _recorded_admission_plan(
    config: OrchestratorConfig,
    event_store: 'EventStore | None',
    plan: AdmissionPlan | None,
    verify: Awaitable[VerifyResult],
) -> VerifyResult:
    """Await *verify*, which runs *plan*'s legs, then record the plan on *event_store*.

    A plan that raises while admission is on is recorded as raised, without
    legs. A cancelled plan is not recorded.
    """
    try:
        result = await verify
    except Exception:
        if _verify_admission_active(config):
            emit_admission_plan(event_store, plan, (), outcome='raised')
        raise
    emit_admission_plan(event_store, plan, result.admission_legs or (), outcome='returned')
    return result


def _worktree_reader(
    worktree: Path | None,
    cache: dict[str, str | None] | None = None,
) -> Callable[[str], str | None]:
    """Build a ``verify_plan`` ``worktree_reader`` bound to *worktree*.

    Mirrors the ``is_file()`` + ``read_text(errors='replace')`` pattern used
    inline by ``scope_module_config``'s and ``_build_fallback_config``'s own
    structural-file content reads, so ``derive_verify_plan``'s STRUCTURAL
    detection (task γ, D2) sees exactly the same file content those
    functions do. Always answers ``None`` when *worktree* is ``None``
    (mirrors those functions' own ``worktree is not None`` guards) — no
    STRUCTURAL PlannedRun can be derived without a worktree to read from.

    *cache*, when given, memoizes each path's content (including a ``None``
    miss) for the lifetime of the returned reader. A caller that also passes
    the SAME dict to ``scope_module_config``/``_build_fallback_config``'s own
    ``content_cache`` parameter gets a touched file's content read from disk
    at most once — shared between the execution-scoping structural probe and
    this reader's use by ``derive_verify_plan`` — instead of once per
    consumer (task γ amendment, addressing a duplicate-I/O finding).
    ``run_scoped_verification``'s module_configs branch wires this; its
    fallback branch currently does not (see the "NOTE (task γ amendment)"
    comment at that call site).
    """
    def _read(path: str) -> str | None:
        if cache is not None and path in cache:
            return cache[path]
        if worktree is None:
            value = None
        else:
            full = worktree / path
            if not full.is_file():
                value = None
            else:
                try:
                    value = full.read_text(encoding='utf-8', errors='replace')
                except OSError:
                    value = None
        if cache is not None:
            cache[path] = value
        return value
    return _read


def _worktree_pkg_test_lister(worktree: Path) -> Callable[[str], list[str]]:
    """Build a ``verify_plan`` ``list_pkg_tests`` seam bound to *worktree*.

    Maps a module prefix to every ``.py`` file under ``worktree/<pkg>/tests``
    as worktree-relative POSIX paths. Which of them pytest can collect is the
    consumer's decision, made in ``verify_plan``: the reverse-dependency
    widening and ``derive_verify_plan``'s task-role whole-tree guard-family
    enumeration.
    """
    def _list(pkg: str) -> list[str]:
        tests_dir = worktree / pkg / 'tests'
        if not tests_dir.is_dir():
            return []
        return [p.relative_to(worktree).as_posix() for p in tests_dir.rglob('*.py')]
    return _list


# A PlannedRun renders into its leg's ModuleConfig attribute,
# verify_evidence.py::COMMAND_FIELD_BY_LEG. Used
# by _executed_module_configs_from_plan to recover which of
# test_command/lint_command/type_check_command a PlannedRun belongs to. The
# leg comes from verify_plan.py::planned_run_leg, which decodes the run's
# reason prefix (verify_plan._derive_module_runs's docstring: "Each per-tool
# run's reason is prefixed with the tool name ... so a caller can recover
# tool identity even for a SKIPPED slot") rather than `run.cmd.tool`,
# because an OPAQUE-parsed command — an unrecognised head, e.g. a synthetic
# test-fixture command, or a chain invoking no recognised tool or two of them
# — always resolves to the SAME `ToolKind.OPAQUE` regardless of which slot
# produced it, so `cmd.tool` alone cannot tell an OPAQUE lint command apart
# from an OPAQUE test command. (dark_factory's own fleet lint/type `&&`-chains
# resolve RUFF/PYRIGHT since task 4843, but nothing requires every project's
# commands to.) A SKIPPED run's cmd
# is None and needs no attribution, since the corresponding ModuleConfig
# field is simply left unset (None) there.
def _mc_attr_for_run_or_none(run: verify_plan.PlannedRun) -> str | None:
    """Resolve which ModuleConfig attribute *run* renders into, from its reason prefix.

    Returns ``None`` (rather than raising) when *run*.reason carries no
    recognised tool prefix — the shape ``_derive_fallback_runs`` emits for its
    single "no .py files touched" SKIPPED run (e.g. a fallback diff whose only
    source files are ``.rs``), which is not keyed to any of the three
    ``ModuleConfig`` tool slots. :func:`_mc_attr_for_run` is the raising
    variant for callers that have already excluded that shape.
    """
    leg = verify_plan.planned_run_leg(run)
    return None if leg is None else verify_evidence.COMMAND_FIELD_BY_LEG[leg]


def _mc_attr_for_run(run: verify_plan.PlannedRun) -> str:
    """Resolve which ModuleConfig attribute *run* renders into, from its reason prefix."""
    attr = _mc_attr_for_run_or_none(run)
    if attr is None:
        raise ValueError(f'PlannedRun.reason has no recognised tool prefix: {run.reason!r}')
    return attr


def _test_scope_kind(plan: verify_plan.VerifyPlan | None, module_prefix: str) -> str | None:
    """The scope kind *plan* gave *module_prefix*'s test slot; None when it planned none."""
    if plan is None:
        return None
    return next(
        (
            str(run.scope_kind)
            for run in plan.runs
            if run.module_prefix == module_prefix
            and _mc_attr_for_run_or_none(run) == 'test_command'
        ),
        None,
    )


def _executed_module_configs_from_plan(
    module_configs: list[ModuleConfig],
    plan: verify_plan.VerifyPlan,
) -> list[ModuleConfig]:
    """Build the ModuleConfig(s) *plan* prescribes running, for the module-config branch.

    The plan->execution bridge (task κ, verify-scope-inversion-prd.md): for
    each *mc* in *module_configs* that *plan* executes, rebuilds its three
    commands from the corresponding PlannedRun's scope_kind:

    - SKIPPED -> ``None`` (that check does not run).
    - FULL_SUITE -> *mc*'s OWN verbatim command (preserves e.g.
      ``--directory``, matching ``scope_module_config``'s has_conftest/
      has_test_data/has_structural branches, which reuse
      ``mc.test_command``/``mc.type_check_command`` unmodified).
    - FILE_SCOPED -> ``render(run.cmd)`` (identical to ``_scope_to_keyword``'s
      output, which itself renders a VerifyCmd — see ``verify_cmd.render``).

    Which modules execute is ``verify_plan.py::executed_module_prefixes``'s rule.

    Copies *mc* via ``dataclasses.replace`` so all non-command fields survive.
    """
    executed_prefixes = verify_plan.executed_module_prefixes(plan)
    executed: list[ModuleConfig] = []
    for mc in module_configs:
        if mc.prefix not in executed_prefixes:
            continue

        runs = [run for run in plan.runs if run.module_prefix == mc.prefix]
        commands: dict[str, str | None] = {}
        for run in runs:
            if run.cmd is None:
                continue  # SKIPPED slot — the matching field stays unset (None) below
            attr = _mc_attr_for_run(run)
            commands[attr] = (
                getattr(mc, attr)
                if run.scope_kind is verify_plan.ScopeKind.FULL_SUITE
                else render(run.cmd)
            )

        executed.append(replace(
            mc,
            test_command=commands.get('test_command'),
            lint_command=commands.get('lint_command'),
            type_check_command=commands.get('type_check_command'),
        ))
    return executed


def _only_modules_kept(
    executed: Sequence[ModuleConfig], only_modules: frozenset[str] | None,
) -> frozenset[str] | None:
    """The *executed* modules *only_modules* names; None, which keeps them all, when it names none of them."""
    if only_modules is None:
        return None
    executed_prefixes = sorted(mc.prefix for mc in executed)
    kept = only_modules.intersection(executed_prefixes)
    if not kept:
        logger.info(
            'Verification scope: only_modules %s names none of the executed modules %s; running them all',
            sorted(only_modules), executed_prefixes,
        )
        return None
    logger.info(
        'Verification scope: running only %s of the executed modules %s', sorted(kept), executed_prefixes,
    )
    return frozenset(kept)


def _keep_only_modules(
    executed: list[ModuleConfig], only_modules: frozenset[str] | None,
) -> list[ModuleConfig]:
    """*executed* restricted to :func:`_only_modules_kept`."""
    kept = _only_modules_kept(executed, only_modules)
    return executed if kept is None else [mc for mc in executed if mc.prefix in kept]


# Maps a fallback PlannedRun's ModuleConfig attribute (as resolved by
# _mc_attr_for_run, reused here) to the ToolKind its raw-wrapped executed
# VerifyCmd should carry in _executed_fallback_plan. Fixed rather than
# derived from the DECISION run's own `cmd.tool` because a SKIPPED decision
# run's `cmd` is None — there is no tool to read off it — yet the tool
# identity is still needed to wrap an execution-time value that turned out
# non-None (e.g. the decision skipped pytest for lack of a real suite, but a
# subproject rescoping might yet resolve one).
_FALLBACK_TOOLKIND_BY_ATTR: dict[str, ToolKind] = {
    'test_command': ToolKind.PYTEST,
    'lint_command': ToolKind.RUFF,
    'type_check_command': ToolKind.PYRIGHT,
}


def _executed_fallback_plan(
    plan: verify_plan.VerifyPlan,
    fallback: ModuleConfig,
    *,
    pytest_reason: str | None = None,
) -> verify_plan.VerifyPlan:
    """Rebuild *plan* (``derive_verify_plan``'s fallback-branch DECISION record)
    into the EXECUTED plan, using *fallback* — the ``ModuleConfig``
    :func:`_build_fallback_config` (plus :func:`_apply_cargo_scope`) actually
    produced — as the ground truth for WHAT ran.

    The plan->execution bridge for the fallback branch (task κ,
    verify-scope-inversion-prd.md), mirroring
    :func:`_executed_module_configs_from_plan`'s role for the module-config
    branch but in the OPPOSITE direction: rather than building an executed
    ``ModuleConfig`` FROM the plan, this rebuilds the EXECUTED PLAN from the
    already-executed ``ModuleConfig``, since ``_build_fallback_config``'s
    filesystem-dependent rendering (subproject cd-scoping, mixed
    root+subproject scoping, TYPE/LINT uv-context rescoping, OPAQUE
    fleet-chain first-clause scoping — see its own docstring) is retained
    unchanged as the fallback's execution-layer renderer rather than being
    reimplemented here (or threaded a `plan` parameter to consume directly:
    :func:`_build_fallback_config`'s call site must keep its exact current
    arguments — ``TestRunScopedVerificationForwardsWorktreeToFallback``
    replaces it with a fixed ``(task_files, config=None, worktree=None)``
    fake with no ``**kwargs`` catch-all, so any new call-site keyword breaks
    it, the same constraint the "NOTE (task γ amendment)" comment at that
    call site already documents for ``content_cache``).

    Each of *plan*'s runs (keyed by the same tool-prefixed *reason*
    convention :func:`_mc_attr_for_run` relies on) is replaced by a new
    ``PlannedRun`` whose ``module_prefix`` is *fallback*.prefix (the ACTUAL
    subproject/fallback identity that ran — e.g. ``'cockpit'``, not the
    idealized flat ``'__fallback__'``) and whose ``cmd`` is a raw
    pass-through ``VerifyCmd`` wrapping *fallback*'s corresponding field
    verbatim (``None`` when that field is ``None`` — an execution-time skip,
    which may not match the decision's own ``scope_kind``, e.g. a subproject
    diff with no derivable pytest target). ``scope_kind``/``reason`` carry
    over from the decision unchanged: they answer WHY a tool slot was scoped
    a given way, not WHERE/HOW it actually ran.

    *pytest_reason* is the ONE exception: it carries an execution-layer
    rewrite of the pytest slot (marker widening, task 3513; fallback test
    floor, task 8714), where the fallback branch's WHY genuinely changed. When
    ``verify_plan.widen_fallback_for_marker_deselection`` proves the decision's
    file-scoped pytest run would collect zero items, the call site drops the
    file targets from the ModuleConfig that is about to EXECUTE; passing that
    function's reason here rebuilds the pytest slot as
    ``FULL_SUITE``/``scoped_targets=()`` (``PlannedRun``'s invariant) so the
    record matches. Without it the plan would still read FILE_SCOPED to files
    the executed command no longer names — the very intent-vs-execution gap
    this reconciliation exists to close.

    It is an explicit keyword rather than re-derived from *fallback* because
    after widening a ``test_command == 'pytest'`` is byte-identical to an
    un-widened bare default suite: this layer cannot tell the two apart and
    would have to re-run the probe, which is both a second read and a second
    chance to disagree with what actually executed. Omitted (the default), this
    function's output is byte-identical to its pre-3513 behaviour.

    A run with no recognised tool prefix — ``_derive_fallback_runs``'s single
    "no .py files touched" SKIPPED run, returned when *plan* was derived from
    an ``existing_files`` list with zero ``.py`` files (e.g. a diff touching
    only ``.rs`` sources) — is passed through unchanged rather than resolved
    against :func:`_mc_attr_for_run`: it is not keyed to any of *fallback*'s
    three tool slots, so there is nothing to reconcile it against. (In
    practice ``run_scoped_verification`` only calls this when
    ``_build_fallback_config`` returned non-``None``, which requires at least
    one ``.py`` file — the same precondition under which
    ``_derive_fallback_runs`` never emits this shape — so this guard is
    defense-in-depth against that precondition drifting rather than a
    presently-reachable path.)
    """
    executed_runs = []
    for run in plan.runs:
        attr = _mc_attr_for_run_or_none(run)
        if attr is None:
            executed_runs.append(run)
            continue
        executed_cmd_str = getattr(fallback, attr)
        cmd = (
            VerifyCmd(tool=_FALLBACK_TOOLKIND_BY_ATTR[attr], raw=executed_cmd_str)
            if executed_cmd_str is not None
            else None
        )
        if pytest_reason is not None and attr == 'test_command':
            executed_runs.append(replace(
                run,
                module_prefix=fallback.prefix,
                cmd=cmd,
                scope_kind=verify_plan.ScopeKind.FULL_SUITE,
                reason=pytest_reason,
                scoped_targets=(),
            ))
            continue
        executed_runs.append(replace(run, module_prefix=fallback.prefix, cmd=cmd))
    return replace(plan, runs=tuple(executed_runs))


def _safe_derive_executed_fallback_plan(
    existing_files: list[str],
    module_configs: list[ModuleConfig],
    config: OrchestratorConfig,
    worktree_reader: Callable[[str], str | None],
    *,
    role: Literal['merge', 'task'],
    executed_fallback: ModuleConfig | None = None,
    fallback_pytest_reason: str | None = None,
) -> verify_plan.VerifyPlan | None:
    """Best-effort executed plan for ``VerifyResult.plan`` and the fallback leg's scope kind.

    Used by the fallback (no-``module_configs``) branch of
    :func:`run_scoped_verification` — the module-config branch derives its
    plan directly and executes it (see
    :func:`_executed_module_configs_from_plan`), so this helper's job is
    giving the fallback branch the same ``VerifyResult.plan`` treatment: it
    best-effort-builds the EXECUTED plan without re-deriving it
    inline. When *executed_fallback* is given (the fallback branch's own
    already-executed ``ModuleConfig``), the derived DECISION plan is folded
    through :func:`_executed_fallback_plan` first, so the returned plan
    records what actually ran (module_prefix + rendered command) rather than
    the idealized flat ``'__fallback__'`` decision alone.
    *fallback_pytest_reason* rides along on that same path (and only that
    path — it is meaningless without an *executed_fallback* to reconcile
    against): it is ``widen_fallback_for_marker_deselection``'s or the fallback
    test floor's reason, which :func:`_executed_fallback_plan` needs in order to
    record a pytest-slot rewrite the executed config already applied. With an
    *executed_fallback* the decision is derived before its test floor, so the
    executed record takes its floor from the execution layer alone; without one
    the floored decision is returned. A bug in the
    decision layer or this reconciliation — an unforeseen ``VerifyCmd``/
    dataclass edge — must never fail an otherwise-passing verify attempt
    just because its plan couldn't be built. Catches broadly and logs a
    warning, returning ``None`` (``VerifyResult.plan``'s own default) on any
    failure instead of propagating and failing the gate.
    """
    try:
        plan = verify_plan.derive_verify_plan(
            existing_files, module_configs, config, worktree_reader, role=role,
            fallback_test_floor=executed_fallback is None,
        )
        if executed_fallback is not None:
            plan = _executed_fallback_plan(
                plan, executed_fallback, pytest_reason=fallback_pytest_reason,
            )
        return plan
    except Exception as exc:  # best-effort; must never fail the verify gate
        logger.warning(
            'derive_verify_plan failed — omitting VerifyResult.plan for this attempt: %s',
            exc, exc_info=True,
        )
        return None


def _reverse_dependency_module_configs(
    changed_files: list[str],
    config: OrchestratorConfig,
    worktree: Path,
    already_scoped: set[str],
    content_cache: dict[str, str | None] | None = None,
) -> list[ModuleConfig]:
    """Widen scoped merge-verify to a depended-upon package's reverse-dependents (task 2607).

    Closes the blind spot where a task's diff scoped to orchestrator/ SOURCE
    never runs escalation/'s coupled cross-package tests — module_configs is
    resolved from the TASK's own touched modules only, so escalation's
    ModuleConfig is never a candidate for an orchestrator-only diff. This
    recurred 3x as a RED-main fix-forward (1736->1761, 2173->2038,
    2435->2604) before being structurally closed here.

    *changed_files* should be the RAW (pre-existence-filter) task file list
    — NOT one narrowed to files that still exist on disk (amendment, review
    suggestion 2). :func:`verify_plan.reverse_dependent_test_targets`'s
    trigger gate matches purely on path shape (``<pkg>/src/**.py``), so a
    deleted or renamed-away source path still correctly counts as a
    trigger — precisely the kind of change most likely to break a
    dependent's ``from <pkg> import ...`` contract. An existence-filtered
    list would silently under-trigger whenever the only surviving
    (still-existing) file under the depended-upon package's own prefix is a
    non-source file, e.g. a test edit made alongside the source deletion.
    Note this only helps when the caller reaches this function at all:
    :func:`run_scoped_verification`'s ``if not scoped:`` early-exit means a
    diff with NO surviving file under the task's own module_configs never
    calls this helper in the first place, regardless of *changed_files* —
    that residual gap is architectural (a property of the surrounding
    scoping branch), not something this helper can close on its own.

    Thin impure wrapper around the pure
    :func:`verify_plan.reverse_dependent_test_targets`: builds its
    ``list_pkg_tests`` seam via :func:`_worktree_pkg_test_lister` (every
    ``.py`` file under ``worktree/<pkg>/tests``, mapped to worktree-relative
    POSIX paths; the pure function keeps only the collectable ones) and a
    ``read_content`` reader via :func:`_worktree_reader` (threaded with the
    caller's *content_cache*, so a file already read elsewhere this attempt
    is not read from disk twice).

    For each ``(dependent, coupled_files)`` the pure function returns: skips
    it when *dependent* is already in *already_scoped* (already covered by
    the task's own module_configs, or a prior widening — no double-add);
    looks up its BASE ``ModuleConfig`` via ``config.module_configs_or_empty``
    and skips it when absent or when it has no ``test_command`` configured
    (nothing to scope); else narrows ``test_command`` to *coupled_files* via
    :func:`_scope_to_keyword` (the same scoping :func:`_derive_module_runs`
    uses for an in-diff FILE_SCOPED pytest run). When that scoping is a
    no-op — :func:`_scope_to_keyword` returns *cmd* UNCHANGED when its
    ``'pytest'`` keyword isn't literally present or the prefix doesn't parse
    into a structured command, per its own documented contract — widening
    with the untouched command would silently run the dependent's FULL
    suite instead of just the coupled files, contradicting the
    cost/flake-bounding goal (design decision: import-scoped, not
    whole-suite). So that dependent is skipped (with a warning logged
    rather than silently dropped — amendment, review suggestion 3) instead
    of being widened unscoped. Otherwise appends a ``dataclasses.replace``
    of the base config with the scoped ``test_command`` and
    ``lint_command``/``type_check_command`` forced to ``None`` — the
    widening is pytest-only (design decision: the failure class that
    recurred is a runtime import/attribute break, and reverse-dependency
    pyright is already covered by hooks/project-checks, task 2551). Every
    other ``ModuleConfig`` field (lock_depth, verify_env, timeouts, ...)
    survives via ``replace`` so the widened run uses the dependent's normal
    per-module overrides.
    """
    read_content = _worktree_reader(worktree, cache=content_cache)

    triggered = verify_plan.reverse_dependent_test_targets(
        changed_files, verify_plan._REVERSE_TEST_DEPENDENTS,
        _worktree_pkg_test_lister(worktree), read_content,
    )

    widened: list[ModuleConfig] = []
    for dependent, coupled in triggered:
        if dependent in already_scoped:
            continue
        base = config.module_configs_or_empty.get(dependent)
        if base is None:
            # The map named a dependent this config's registry does not
            # register, so there is no base command to narrow. Log rather
            # than drop silently (amendment, review suggestion 1) — the
            # silent-coverage-loss shape task 2607 exists to prevent.
            # Two ways to land here: (1) a stale _REVERSE_TEST_DEPENDENTS
            # entry naming a package this project doesn't have; (2) the
            # CLI/remote merge leg under merge_verify_breadth='scoped',
            # where verify_runner.run_merge_verify_on_worktree installs the
            # dispatcher's spec set as the registry (task 4536) and that set
            # is exactly `already_scoped` — see that function's KNOWN
            # CONSEQUENCE note for why the trade is deliberate.
            logger.warning(
                'Reverse-dependency widening: %s is a mapped dependent of the '
                'changed files but is absent from this config\'s module registry '
                '(registered: %s) — skipping widening for this dependent; its '
                '%d coupled test file(s) are NOT covered by this run',
                dependent, sorted(config.module_configs_or_empty) or '<none>',
                len(coupled),
            )
            continue
        if not base.test_command:
            continue
        scoped_test_command = _scope_to_keyword(base.test_command, 'pytest', coupled)
        if scoped_test_command == base.test_command:
            # _scope_to_keyword no-op (no literal 'pytest' keyword match, or
            # an unparseable command prefix) — widening this dependent
            # would silently fan out to its FULL, un-narrowed suite.  Skip
            # rather than run unscoped; log so a mis-shaped test_command on
            # a mapped dependent is visible instead of silently missing
            # from merge-verify coverage.
            logger.warning(
                "Reverse-dependency widening: %s's test_command could not be "
                "scoped to %d coupled file(s) via 'pytest' keyword-matching "
                '(no literal match, or an unparseable command prefix) — '
                'skipping widening for this dependent rather than running '
                'its full suite unscoped',
                dependent, len(coupled),
            )
            continue
        widened.append(replace(
            base,
            test_command=scoped_test_command,
            lint_command=None,
            type_check_command=None,
        ))
    return widened


def _module_fanout_semaphore(
    config: OrchestratorConfig, role: Literal['merge', 'task'],
) -> asyncio.Semaphore:
    """Bound one call's per-module fan-out into a single worktree.

    A large (or accidentally polluted) module set must never launch an
    unbounded number of full builds into one worktree at once. Create one per
    call; it is a no-op when only one module runs. (Root cause of the 226-way
    merge-verify storm: a polluted module set turned the no-match fan-out into
    226 concurrent `cargo` pipelines in one `_merge-*` worktree.)

    The cap is role-aware (task 2393, T5): merge-role pytests bypass the T2
    counting admission slot (`_admission_slot` no-ops for role='merge' — the
    anti-livelock/C-merge-priority guarantee), so merge's internal fan-out
    needs its OWN bound (`merge_verify_max_concurrent_modules`), orthogonal to
    `verify_admission_task_slots`. The 'task' role keeps the general
    `max_concurrent_module_verifies` — its pytests are additionally bounded by
    the admission slot, so the general knob mostly just caps burst concurrency
    for it.
    """
    cap = (
        config.merge_verify_max_concurrent_modules
        if role == 'merge'
        else config.max_concurrent_module_verifies
    )
    return asyncio.Semaphore(max(1, cap))


#: Runs one executed module, or the global command set for None, exactly as its call site did.
ModuleRun = Callable[[ModuleConfig | None], Awaitable[VerifyResult]]


async def _execute_with_cache(
    worktree: Path,
    config: OrchestratorConfig,
    *,
    role: Literal['merge', 'task'],
    access: CacheAccess | None,
    plan: verify_plan.VerifyPlan | None,
    executed: Sequence[ModuleConfig | None],
    run: ModuleRun,
    is_merge_verify: bool,
) -> VerifyResult:
    """Run *executed* through *run*, except the units the verify-result cache replays.

    With no *access*, or the cache off for *role*, this is exactly the uncached run.
    """
    replay = await _replay_plan(
        worktree, config, role=role, access=access, plan=plan, executed=executed,
        is_merge_verify=is_merge_verify,
    )
    if replay is None:
        return await _run_executed(executed, run)
    if replay.tree_hit:
        result = _cache_hit_result(replay, replay.tree_replayed)
    else:
        result = await _run_executed(executed, lambda mc: _run_unreplayed(replay, run, mc))
    return _settled_against(replay, result)


def _joined_cache_access(
    config: OrchestratorConfig, role: Literal['merge', 'task'], access: CacheAccess | None,
) -> CacheAccess | None:
    """*access* when a *role* verify given it is decided by, and records into, the verify-result cache; else None."""
    return access if access is not None and config.verify_cache.mode_for(role) is not CacheMode.OFF else None


async def _replay_plan(
    worktree: Path,
    config: OrchestratorConfig,
    *,
    role: Literal['merge', 'task'],
    access: CacheAccess | None,
    plan: verify_plan.VerifyPlan | None,
    executed: Sequence[ModuleConfig | None],
    is_merge_verify: bool,
) -> ReplayPlan | None:
    """The cache's decision for this verify; None outside the cache or with *role*'s mode off."""
    joined = _joined_cache_access(config, role, access)
    if joined is None:
        return None
    # A cold tree's .venv is provisioned before keying: read_toolchain keys its interpreter.
    if is_merge_verify or any(_is_verify_cold(worktree, None if mc is None else mc.prefix) for mc in executed):
        await _preprovision_shared_venv(
            worktree, config, verify_env=_resolve_verify_env(config, None, role=role),
            timeout=_resolve_verify_timeout(config, None, is_cold=True, is_merge_verify=is_merge_verify),
        )
    return await plan_replay(
        worktree, plan, executed, config=config, role=role, access=joined,
        leg_env=lambda mc: _resolve_verify_env(config, mc, role=role),
        verify_outputs=(MERGE_JUNIT_DIR,),
    )


async def _run_executed(executed: Sequence[ModuleConfig | None], run: ModuleRun) -> VerifyResult:
    if len(executed) == 1:
        return await run(executed[0])
    return _aggregate_results(list(await gather_unwound(*(run(mc) for mc in executed))))


async def _run_unreplayed(replay: ReplayPlan, run: ModuleRun, mc: ModuleConfig | None) -> VerifyResult:
    """*mc* run without its replayed legs; a cache-hit verdict when every leg replays.

    A passing run's cause_hint names each replay after its own; a failing run's
    stays what a cache-free run would give, since readers key failures on it.
    """
    if mc is None:
        return await run(None)
    replayed = replay.replayed(mc.prefix)
    remaining = replay.without_replayed(mc)
    if remaining is None:
        return _cache_hit_result(replay, replayed)
    tests = replay.tests_for(mc.prefix)
    if tests is not None and tests.decided and remaining.test_command:
        result = await _run_replaying_tests(tests, run, remaining)
    else:
        result = await run(remaining)
    if not result.passed:
        return result
    return replace(result, cause_hint=_joined_hints(result.cause_hint, _replay_hint(replayed)))


async def _run_replaying_tests(decisions: PerTestDecisions, run: ModuleRun, mc: ModuleConfig) -> VerifyResult:
    """*mc* run with the plugin replaying the tests *decisions* decided HIT, its verdict
    on them attached to the module's test leg; no verdict when that is unreadable or
    disagrees with *decisions*. Its manifest and verdicts live outside the worktree."""
    scratch_dir = await asyncio.to_thread(tempfile.TemporaryDirectory, prefix='df-verify-cache-replay-')
    try:
        scratch = Path(scratch_dir.name)
        overlay = await asyncio.to_thread(decisions.write_manifest, scratch)
        result = await run(replace(mc, verify_env={**(mc.verify_env or {}), **overlay}))
        verdict = await asyncio.to_thread(per_test.read_verdict, scratch)
    finally:
        await asyncio.to_thread(scratch_dir.cleanup)
    if verdict is None:
        return result
    unit_id = verify_evidence.module_leg_name(mc.prefix, verify_evidence.Leg.TEST)
    if isinstance(verdict, per_test.Unreadable):
        return _replay_verdict_result(result, unit_id, verdict.reason)
    disagreement = per_test.check(decisions, verdict)
    if disagreement is not None:
        return _replay_verdict_result(result, unit_id, disagreement)
    attached = _with_test_verdict(result, unit_id, verdict)
    if not attached.passed or not verdict.replayed:
        return attached
    replayed = f'replayed {len(verdict.replayed)} tests of {unit_id} from recorded greens'
    return replace(attached, cause_hint=_joined_hints(attached.cause_hint, replayed))


def _with_test_verdict(result: VerifyResult, unit_id: str, verdict: PerTestVerdict) -> VerifyResult:
    """*result* with *verdict* attached to the leg that ran test unit *unit_id*."""
    record = result.cache_record
    if record is None:
        return result
    legs = tuple(replace(leg, tests=verdict) if leg.unit_id == unit_id else leg for leg in record.legs)
    return replace(result, cache_record=replace(record, legs=legs))


def _joined_hints(*hints: str) -> str:
    return ' | '.join(hint for hint in hints if hint)


def _settled_against(replay: ReplayPlan, result: VerifyResult) -> VerifyResult:
    """*result* with its units settled against *replay*'s decisions, and what it leaves to record."""
    mode = replay.modes.mode_for(replay.role)
    if result.units is None or result.cache_record is None:
        return replace(result, cache_record=None, cache_mode=mode)
    units, record = replay.settle(result.units, result.cache_record.legs)
    return replace(result, units=units, cache_record=record, cache_mode=mode)


async def _run_narrow_gate(
    decision: NarrowGateDecision | None,
    registry: list[ModuleConfig],
    execute: Callable[[verify_plan.VerifyPlan, list[ModuleConfig]], Awaitable[VerifyResult]],
    persist: Callable[[dict], None],
) -> VerifyResult | None:
    """The verdict of *decision*'s narrow plan over *registry*; None when the full gate must run instead.

    A full decision carries no plan. A plan the registry would run no command of is refused too:
    a merge verdict never vouches for a tree nothing ran on (INV-1).
    """
    if decision is None or decision.plan is None:
        return None
    scoped = _executed_module_configs_from_plan(registry, decision.plan)
    commands = sum(cmd is not None for mc in scoped for cmd in (mc.test_command, mc.lint_command, mc.type_check_command))
    if not commands:
        logger.warning('Verification mode: %s has no registered command to run; full gate', decision.resolution)
        return None
    logger.info('Verification mode: %s (%d command(s))', decision.resolution, commands)
    plan_dict = decision.plan.to_dict()
    persist(plan_dict)
    result = await execute(decision.plan, scoped)
    return replace(result, plan=plan_dict, narrow_gate=decision.resolution)


async def run_scoped_verification(
    worktree: Path,
    config: OrchestratorConfig,
    module_configs: list[ModuleConfig],
    task_files: list[str] | None = None,
    *,
    max_retries: int | None = None,
    is_merge_verify: bool = False,
    attempt_id: int | None = None,
    task_id: str | None = None,
    archive_root: Path | None = None,
    force_workspace: bool = False,
    role: Literal['merge', 'task'] = 'task',
    event_store: 'EventStore | None' = None,
    admission_plan: AdmissionPlan | None = None,
    verify_cache: CacheAccess | None = None,
    narrow_gate: NarrowGateDecision | None = None,
    only_modules: frozenset[str] | None = None,
) -> VerifyResult:
    """Run verification scoped to specific subprojects and optionally to task files.

    A narrow *narrow_gate* at role ``'merge'`` runs exactly its plan instead (docs/narrow-merge-gate.md).

    *only_modules* (role ``'task'`` only) makes the module-config branch run only the
    executed modules it names, each exactly as the full plan scopes it, and run them
    all when it names none of them. Narrowing below a module is never offered: each
    module is its own pytest invocation (task 4585).

    *verify_cache* joins the verify-result cache: dispatcher-side callers pass
    the harness's one ``CacheAccess.on_dispatcher``, keyed on its deployed sha;
    a remote runner passes ``await CacheAccess.on_runner()``, keyed on its gate
    checkout; and None leaves the verify outside the cache.

    A gated *role* verifies as ONE admission plan, stamped here so every leg
    and retry keeps the plan's place in the admission gate's order, and
    recorded on *event_store* as a ``verify_admission_plan`` event (task 5628;
    see :func:`_recorded_admission_plan`). The task-verify dispatcher passes
    the *admission_plan* it began, which carries the priority wiring; a verify
    it moves between hosts keeps that plan's arrival.

    Scoping modes (in priority order):

    1. **File-scoped within subprojects** — when *module_configs* is non-empty
       and *task_files* is provided, each ModuleConfig's commands are narrowed
       to the specific files via :func:`scope_module_config`.  Subprojects
       with zero matching files are skipped entirely.
    2. **Fallback-scoped** — when *module_configs* is empty and *task_files* is
       provided, a synthetic ModuleConfig is built via
       :func:`_build_fallback_config`, bypassing the global commands entirely.
    3. **Global** — when *task_files* is ``None`` (or falsy) with no
       module_configs, or when fallback returns ``None`` (no .py files).
    4. **Workspace (train-member override)** — when *force_workspace* is
       ``True``, all scoping is bypassed and the project-wide commands from
       *config* (e.g. ``cargo test --workspace``) run against the worktree
       branch tip.  Mirrors the *is_merge_verify* flag-threading pattern
       (PRD §9.5, γ₁).  Non-train callers leave this at its default ``False``
       for byte-identical existing behaviour.

    *max_retries* overrides ``config.verify_timeout_retries`` for this call;
    pass ``0`` from the merge-queue path so a deterministic hang doesn't
    triple the stall.

    *is_merge_verify* is forwarded unchanged to every :func:`run_verification`
    call.  Merge worktrees are freshly created (no warm cargo cache) but lack
    ``.task/``, which would otherwise misclassify them as warm via
    :func:`_is_verify_cold`.  Set this to ``True`` from the merge-queue
    call sites so post-merge verifies get the cold timeout.
    """
    if only_modules is not None and not only_modules:
        raise ValueError(
            f'only_modules names the modules to run, so it is None or non-empty: got only_modules={only_modules!r}',
        )
    if only_modules is not None and role == 'merge':
        raise ValueError(
            f'only_modules is task-role only, since a merge verify runs its gate breadth: got role={role!r} '
            f'with only_modules={sorted(only_modules)!r}',
        )
    if admission_plan is None:
        admission_plan = begin_plan(role, task_id=task_id)
    elif (admission_plan.role, admission_plan.task_id) != (role, task_id):
        raise ValueError(
            f'an admission plan must carry its verify role and task: plan role='
            f'{admission_plan.role!r}, task_id={admission_plan.task_id!r}; verify role='
            f'{role!r}, task_id={task_id!r}',
        )
    scoped_verify = _run_scoped_verification_body(
        worktree, config, module_configs, task_files,
        max_retries=max_retries,
        is_merge_verify=is_merge_verify,
        attempt_id=attempt_id,
        task_id=task_id,
        archive_root=archive_root,
        force_workspace=force_workspace,
        role=role,
        event_store=event_store,
        admission_plan=admission_plan,
        verify_cache=verify_cache,
        narrow_gate=narrow_gate,
        only_modules=only_modules,
    )
    return await _recorded_admission_plan(config, event_store, admission_plan, scoped_verify)


async def _run_scoped_verification_body(
    worktree: Path,
    config: OrchestratorConfig,
    module_configs: list[ModuleConfig],
    task_files: list[str] | None,
    *,
    max_retries: int | None,
    is_merge_verify: bool,
    attempt_id: int | None,
    task_id: str | None,
    archive_root: Path | None,
    force_workspace: bool,
    role: Literal['merge', 'task'],
    event_store: 'EventStore | None',
    admission_plan: AdmissionPlan | None,
    verify_cache: CacheAccess | None,
    narrow_gate: NarrowGateDecision | None = None,
    only_modules: frozenset[str] | None = None,
) -> VerifyResult:
    """``run_scoped_verification``'s scoping and execution; every leg joins *admission_plan*,
    and every execution goes through the verify-result cache's funnel."""
    scope_cargo_enabled = config.scope_cargo
    _fanout_sem = _module_fanout_semaphore(config, role)
    in_verify_cache = _joined_cache_access(config, role, verify_cache) is not None

    async def _verify_alone(mc: ModuleConfig | None, scope_kind: str | None = None) -> 'VerifyResult':
        return await run_verification(
            worktree, config, mc,
            max_retries=max_retries,
            is_merge_verify=is_merge_verify,
            attempt_id=attempt_id, task_id=task_id, archive_root=archive_root,
            role=role,
            admission_request=plan_request(admission_plan, None if mc is None else mc.prefix, scope_kind),
            in_verify_cache=in_verify_cache,
        )

    async def _verify_module(mc: ModuleConfig | None, scope_kind: str | None = None) -> 'VerifyResult':
        async with _fanout_sem:
            return await _verify_alone(mc, scope_kind)

    def _verify_planned(plan: verify_plan.VerifyPlan | None) -> ModuleRun:
        """Each module verified under the test scope kind *plan* gave it."""
        return lambda mc: _verify_module(mc, None if mc is None else _test_scope_kind(plan, mc.prefix))

    async def _execute(
        plan: verify_plan.VerifyPlan | None, executed: Sequence[ModuleConfig | None], run: ModuleRun,
    ) -> VerifyResult:
        return await _execute_with_cache(
            worktree, config, role=role, access=verify_cache, plan=plan, executed=executed, run=run,
            is_merge_verify=is_merge_verify,
        )

    # When the plan didn't provide a file list, try to derive one from git —
    # but only when we're not bypassing scoping entirely (force_workspace=True
    # goes straight to the global run_verification call without needing a file
    # list).
    if task_files is None and not force_workspace:
        task_files = await _derive_task_files_from_git(worktree, config)

    # _prune_archive runs exactly once in the finally block regardless of which
    # branch returns, preventing concurrent per-module prune races and removing
    # the repetitive guard at every return site.
    try:
        # Train-member workspace override: bypass ALL scoping and run the
        # project-wide workspace command verbatim (config.test_command/…).
        # Cargo --workspace→-p rewrites only fire when task_files are passed,
        # so this path runs `cargo test --workspace` (or the configured command)
        # unchanged against the worktree branch tip.
        if force_workspace:
            # λ (task 2589, T1): merge_verify_breadth forks WHAT this
            # bypassed-scoping path executes, not WHETHER it executes.
            # role=='merge' + breadth=='full' replaces the single OPAQUE
            # global command below with a per-module full-suite fan-out
            # across every REGISTERED module (config.module_configs_or_empty
            # — whose registry that is on each leg:
            # see verify_runner.run_merge_verify_on_worktree, task 4536),
            # reusing the SAME _derive_full_suite_runs /
            # _executed_module_configs_from_plan bridge the module_configs-
            # branch merge+full expansion above uses (PRD Resolved decision
            # 2: the broad gate must be per-module parseable commands, never
            # the opaque chain). breadth=='scoped' (the explicit per-project opt-down)
            # falls through to the legacy single global call below,
            # byte-identical (R4 rollback golden). This is the
            # merge_verify_workspace=True routing
            # verify_runner.LocalRunner._run threads role='merge' into; the
            # role=='task' train-member override (workflow.py,
            # _run_scoped_verification_with_infra_retry) never takes this
            # fork — breadth is merge-role-gated only, so that call stays on
            # the legacy path unconditionally regardless of the knob.
            if role == 'merge' and verify_plan.merge_breadth_is_full(config):
                # The expansion itself lives in
                # verify_plan.effective_merge_module_configs (flake-ledger PRD
                # §8.2 / task 3787 γ) — ONE implementation of "the effective
                # merge module set" in the tree, shared with the merge-request
                # boundary in merge_queue._run_post_merge_verify so the local
                # runner, the wire spec and the merge-flake suppression gate
                # all reason against the identical set BY CONSTRUCTION
                # (INV-5). The enclosing breadth guard stays: it gates this
                # whole per-module fan-out branch, not just the module set.
                # The call is IDEMPOTENT, so on the merge path — where the
                # boundary has already resolved the set — it is a
                # value-preserving no-op, while every other caller (CLI,
                # tests, the remote in-worktree path) still gets the real
                # expansion here.
                registered_modules = verify_plan.effective_merge_module_configs(
                    config, module_configs,
                )
                if registered_modules:
                    plan = verify_plan.VerifyPlan(runs=tuple(
                        run
                        for mc in registered_modules
                        for run in verify_plan._derive_full_suite_runs(mc, role)
                    ))
                    scoped = _executed_module_configs_from_plan(registered_modules, plan)
                    # Guard this block's own stated intent ("degrade ...
                    # rather than silently verifying nothing"): a registered
                    # module always survives into `scoped` here —
                    # _derive_full_suite_runs always emits 3 runs per module
                    # (never the single-SKIPPED shape
                    # _executed_module_configs_from_plan drops) — but if
                    # EVERY module has zero configured commands (all
                    # lint/pyright/test None), every surviving ModuleConfig
                    # is itself all-None, and gathering over them would be a
                    # vacuous per-module pass that aggregates to an overall
                    # passed=True with nothing actually executed. Only take
                    # this path when at least one module contributes at
                    # least one real command; otherwise fall through to the
                    # legacy global call below (loud-over-silent-degradation).
                    if any(
                        mc.test_command or mc.lint_command or mc.type_check_command
                        for mc in scoped
                    ):
                        logger.info(
                            'Verification mode: workspace (merge_verify_breadth=full — '
                            'per-module full suite across %d registered module(s))',
                            len(registered_modules),
                        )
                        plan_dict = plan.to_dict()
                        _persist_verify_plan(
                            plan_dict, worktree, attempt_id=attempt_id,
                            task_id=task_id, archive_root=archive_root,
                        )
                        aggregated = await _execute(plan, scoped, _verify_planned(plan))
                        aggregated.plan = plan_dict
                        return aggregated
                    logger.warning(
                        'Verification mode: workspace (merge_verify_breadth=full) found '
                        'no configured commands across %d registered module(s) — '
                        'falling back to the legacy global command rather than '
                        'silently verifying nothing',
                        len(registered_modules),
                    )
                # No registered modules AND nothing passed to fall back to —
                # degrade to the legacy global call below rather than
                # silently verifying nothing.
            logger.info(
                'Verification mode: workspace (train member — file-scoping bypassed)'
            )
            return await _execute(None, [None], _verify_alone)
        # Filter to files that still exist — tasks may delete files as part of
        # their work. The artifact widening and both planner sites below read
        # this one on-disk set.
        existing_files = [f for f in task_files or () if (worktree / f).exists()]
        # Shared structural-content cache (task γ amendment): threaded into
        # every worktree_reader below, so a touched file or the screen
        # manifest is read from disk at most once per attempt instead of once
        # per (module, observability) consumer.
        _content_cache: dict[str, str | None] = {}
        narrowed = await _run_narrow_gate(
            narrow_gate if role == 'merge' else None,
            list(config.module_configs_or_empty.values()),
            lambda plan, scoped: _execute(plan, scoped, _verify_planned(plan)),
            lambda plan_dict: _persist_verify_plan(
                plan_dict, worktree, attempt_id=attempt_id, task_id=task_id, archive_root=archive_root,
            ),
        )
        if narrowed is not None:
            return narrowed
        screen: verify_plan.TaskScreen | None = None
        if task_files:
            # Tasks 5296 and 7920: the task-role module set is widened by the
            # registered modules the plan demands, the consumers of a touched
            # behavioural artifact and the modules holding runnable merge
            # screen ids (verify_plan.py::with_demanded_modules). Idempotent:
            # the remote task leg already receives the widened set from
            # task_verify_dispatch.py::TaskVerifyDispatcher._scope_of. The
            # screen is evaluated once per attempt, on a worker thread, and
            # shared with derive_verify_plan below (verify_plan.py::task_screen).
            screen = await asyncio.to_thread(
                verify_plan.task_screen, config, module_configs, existing_files, role,
                _worktree_reader(worktree, cache=_content_cache),
            )
            widened_modules = verify_plan.with_demanded_modules(
                config, module_configs, existing_files, role, screen,
            )
            added = [mc.prefix for mc in widened_modules[len(module_configs):]]
            if added:
                logger.info(
                    'Verification scope: adding %d module(s) the plan demands '
                    '(behavioural-artifact consumers, merge screen): %s',
                    len(added), ', '.join(added),
                )
            module_configs = widened_modules
        if module_configs:
            # λ (task 2589, R1): the broad merge gate. role=='merge' +
            # merge_verify_breadth=='full' expands module_configs from the
            # FULL registry (config.module_configs_or_empty) — not just the
            # task's/train's OWN modules passed in — so every REGISTERED
            # module is covered, not only the ones this diff happens to
            # touch (the gap the task-role pytest floor, R3, deliberately
            # leaves open — see verify_plan._derive_full_suite_runs'
            # docstring). Placed ahead of BOTH the file-scoped and
            # unscoped-fan-out sub-branches below, so it broadens either
            # execution path uniformly. An empty registry (e.g. a
            # direct-instantiated config in most unit tests) falls back to
            # the passed module_configs unchanged — degrades safely rather
            # than silently verifying nothing.
            #
            # THIS is the site dark_factory's production merge gate actually
            # takes: dark-factory-orchestrator.yaml sets
            # merge_verify_breadth: "full" but leaves merge_verify_workspace
            # at its False default, so the force_workspace fan-out above is
            # NOT the live routing. Whose registry the read here is on each
            # leg: see verify_runner.run_merge_verify_on_worktree, task 4536.
            #
            # The expansion lives in verify_plan.effective_merge_module_configs
            # (flake-ledger PRD §8.2 / task 3787 γ), which also owns the
            # breadth predicate and is the IDENTITY at breadth='scoped' — so
            # the guard here narrows to the role only. That helper is the ONE
            # implementation of "the effective merge module set": the
            # merge-request boundary (merge_queue._run_post_merge_verify)
            # resolves it once up front and hands the SAME set to the local
            # runner, the wire spec and the merge-flake suppression gate, so
            # local and remote agree BY CONSTRUCTION rather than by two sites
            # being asserted to match (INV-5). The call is IDEMPOTENT, which
            # is what makes it a value-preserving no-op on that already-
            # resolved merge path while still being the real expansion for
            # every other caller (CLI, tests, the remote in-worktree path).
            if role == 'merge':
                module_configs = verify_plan.effective_merge_module_configs(
                    config, module_configs,
                )
            # Apply file-level scoping within each subproject when task_files given
            if task_files:
                # Plan-authoritative execution (task κ,
                # verify-scope-inversion-prd.md): derive_verify_plan is the
                # SOLE decision tree for module scope now — classify_file
                # runs exactly once per touched file here, not a second time
                # in a hand-mirrored scope_module_config tree.
                # _executed_module_configs_from_plan renders each module's
                # PlannedRuns into the ModuleConfig run_verification actually
                # executes; a module whose only run is "no files under
                # prefix" is dropped entirely (mirrors scope_module_config's
                # `return None` "caller must skip this subproject" contract).
                plan = verify_plan.derive_verify_plan(
                    existing_files, module_configs, config,
                    _worktree_reader(worktree, cache=_content_cache), role=role,
                    list_pkg_tests=_worktree_pkg_test_lister(worktree),
                    screen=screen,
                )
                scoped = _executed_module_configs_from_plan(module_configs, plan)
                scoped_prefixes = {mc.prefix for mc in scoped}
                skipped = [mc.prefix for mc in module_configs if mc.prefix not in scoped_prefixes]
                if skipped:
                    logger.info(
                        'Verification scope: skipping %d subproject(s) with no matching files: %s',
                        len(skipped), ', '.join(skipped),
                    )
                if not scoped:
                    # No subproject has matching files. Two sub-cases:
                    #   (a) nothing in the diff needs verifying
                    #       (verify_plan.is_trivial_diff) —
                    #       every existing scope branch would no-op anyway; the
                    #       previous global-pytest fall-through was unsafe in
                    #       this layout. Trivially pass — UNLESS the merge-role
                    #       verify-pipeline-guard says a full gate is required
                    #       (e.g. diff touches verify.sh which shifts plan-line
                    #       counts — the drift-ambush class).
                    #   (b) Source files exist but don't fit any prefix
                    #       (e.g. root-level conftest.py + skills/*.md). Fan
                    #       out per-subproject so each runs in its own venv
                    #       with its own pyproject options.
                    if verify_plan.is_trivial_diff(existing_files, module_configs, role):
                        if role == 'merge' and is_merge_verify:
                            # INV-1 (task 2883): the ADOPTABLE merge verdict must
                            # never trivially pass a no-evidence resolution. Any
                            # 'nothing to run' outcome (no source files, or an
                            # empty existing_files set from an ENOENT-clobbered
                            # worktree) escalates to the full per-subproject gate
                            # when at least one module carries a real command;
                            # otherwise it FAILs loud rather than vouching for a
                            # tree no gate ever ran on.
                            reason = _trivial_pass_reason(existing_files)
                            if any(
                                mc.test_command or mc.lint_command
                                or mc.type_check_command
                                for mc in module_configs
                            ):
                                _emit_trivial_pass_escalated(
                                    event_store, task_id,
                                    reason=reason, resolution='full_gate',
                                )
                                logger.info(
                                    'INV-1: merge gate escalating would-be trivial'
                                    ' pass (%s) to the per-subproject full gate',
                                    reason,
                                )
                                # Fall through to per-subproject fan-out below.
                            else:
                                _emit_trivial_pass_escalated(
                                    event_store, task_id,
                                    reason=reason, resolution='loud_fail',
                                )
                                logger.warning(
                                    'INV-1: merge gate has no full-gate command'
                                    ' (%s) — failing loud (merge_no_evidence)',
                                    reason,
                                )
                                return _merge_no_evidence_fail(reason)
                        else:
                            # Cheap deterministic backstop (task 2838) OR'd first so
                            # it short-circuits the verify-pipeline-guard.sh
                            # subprocess on the merge hot path; empty globs (default)
                            # → False → expression byte-identical to guard-only.
                            # The backstop matches the FULL changed set (task_files)
                            # — including DELETED manifest-relevant paths, which are
                            # absent from existing_files — because removing a file a
                            # manifest enumerates shifts the manifest just as adding
                            # one does (reviewer amendment, task 2838). The reify
                            # consult keeps its existing on-disk existing_files
                            # contract.
                            should_override = role == 'merge' and (
                                _merge_config_only_diff_forces_full_gate(config, task_files)
                                or await _verify_pipeline_guard_requires_full_gate(
                                    worktree, existing_files,
                                )
                            )
                            if should_override:
                                logger.info(
                                    'config-only fast-path overridden by manifest-drift'
                                    ' backstop or verify-pipeline-guard'
                                    ' — running full gate (module_configs merge path)',
                                )
                                # Fall through to per-subproject fan-out below.
                            else:
                                logger.info(
                                    'Verification mode: trivial pass (no source files in diff)',
                                )
                                return _trivial_pass(
                                    'No source files changed — verify trivially passes',
                                )
                    fanned_out = _keep_only_modules(module_configs, only_modules)
                    logger.info(
                        'Verification mode: per-subproject fan-out (%d subprojects)',
                        len(fanned_out),
                    )
                    return await _execute(None, fanned_out, _verify_module)
                kept = _only_modules_kept(scoped, only_modules)
                if kept is not None:
                    plan = plan.restricted_to(kept)
                    scoped = _executed_module_configs_from_plan(module_configs, plan)
                # Rewrite cargo --workspace → cargo -p <crate> when all task files
                # are .rs and map to known workspace crates.
                scoped = [
                    _apply_cargo_scope(mc, existing_files, worktree, scope_cargo_enabled)
                    for mc in scoped
                ]
                n_files = len(existing_files)
                n_mods = len(scoped)
                logger.info('Verification mode: file-scoped (%d files across %d subprojects)', n_files, n_mods)
                # `plan` (derived once, above) IS the execution driver for
                # this branch — `scoped` was built from it by
                # _executed_module_configs_from_plan. Reuse the same object
                # for VerifyResult.plan rather than deriving a second time.
                plan_dict = plan.to_dict()
                logger.info('Verify plan: %s', plan_dict)
                _persist_verify_plan(
                    plan_dict, worktree, attempt_id=attempt_id,
                    task_id=task_id, archive_root=archive_root,
                )
                # Reverse-dependency test widening (task 2607): the plan
                # above is authoritative for file-classification scope (task
                # κ, verify-scope-inversion-prd.md) over the task's OWN
                # module_configs — but a diff scoped to orchestrator/ SOURCE
                # alone never puts escalation's ModuleConfig in
                # module_configs, so escalation's coupled cross-package
                # merge_queue tests never ran. That blind spot caused
                # RED-main fix-forward 3x (1761/2038/2604), each patched
                # reactively. Append any reverse-dependent test targets to
                # the EXECUTED `scoped` list rather than folding them into
                # `plan`/`plan_dict` — derive_verify_plan would SKIP
                # escalation (no escalation files changed; the widening
                # keys off the orchestrator SOURCE change, orthogonal to
                # file-classification scope) — see design decision 6.
                # Mirrors the pyright-only reverse-dep precedent in
                # hooks/project-checks (task 2551), scoped to pytest/import
                # coupling instead of whole-package lint fan-out.
                #
                # `scoped` (surviving) union `skipped` (no matching files) is
                # every mc.prefix in `module_configs` — the task's OWN
                # modules — by construction (skipped is defined as
                # module_configs minus scoped_prefixes above). So when the
                # task's own diff already touches escalation, 'escalation' is
                # already in already_scoped and the helper's own dedup
                # (`if dependent in already_scoped: continue`) skips it — no
                # double-add. Pinned by TestRunScopedVerificationReverse-
                # DependencyGuards (test_verify_reverse_dep.py, task 2607
                # step-9): orchestrator-test-only diffs don't trigger (the
                # verify_plan `<pkg>/src/` gate), an escalation-in-diff task
                # isn't double-widened (this union), and a no-map-entry
                # package (e.g. dashboard) widens to nothing.
                #
                # Merge-only (amendment, review suggestion 4): every design
                # decision above is framed as "merge-verify path" / "merge-
                # path flake/cost surface" — the 3x recurrence this closes
                # was always a merge-time escape, never a task-role dev-loop
                # gap. Gating on role=='merge' leaves per-task verify
                # latency for every orchestrator-source task unchanged; a
                # task-role diff still gets its normal coverage plus the
                # whole-tree main-tip sweep and hooks/project-checks'
                # pyright reverse-dep backstops.
                #
                # `task_files` — the RAW, pre-existence-filter list, NOT
                # `existing_files` — drives the trigger gate (amendment,
                # review suggestion 2): a deleted/renamed orchestrator
                # SOURCE path still counts as a trigger, since
                # reverse_dependent_test_targets matches on path shape
                # alone, never on-disk existence. See
                # _reverse_dependency_module_configs' docstring for the
                # residual gap this narrows but does not fully close (a
                # diff with no surviving file under the task's own
                # module_configs never reaches this call at all).
                already_scoped = {mc.prefix for mc in scoped} | set(skipped)
                widened = (
                    _reverse_dependency_module_configs(
                        task_files, config, worktree, already_scoped,
                        content_cache=_content_cache,
                    )
                    if role == 'merge'
                    else []
                )
                if widened:
                    logger.info(
                        'Verification scope: widening to %d reverse-dependent subproject(s): %s',
                        len(widened), ', '.join(mc.prefix for mc in widened),
                    )
                    scoped = scoped + widened
            else:
                scoped = _keep_only_modules(module_configs, only_modules)
                plan = None
                plan_dict = None
                logger.info('Verification mode: subproject-scoped (%d subprojects)', len(scoped))
            aggregated = await _execute(plan, scoped, _verify_planned(plan))
            if plan_dict is not None:
                aggregated.plan = plan_dict
            return aggregated

        # No module_configs — try fallback or global
        if task_files:
            # Mirror the same docs-only short-circuit as the module_configs
            # branch: with no .py/.rs files _build_fallback_config would
            # return None and we'd fall through to the unsafe global pytest.
            if verify_plan.is_trivial_diff(existing_files, module_configs, role):
                if role == 'merge' and is_merge_verify:
                    # INV-1 (task 2883): the ADOPTABLE merge verdict must never
                    # trivially pass a no-evidence resolution. Escalate to the
                    # global full gate when a global command exists (fall through:
                    # _build_fallback_config→None for a no-source diff, cargo-scope
                    # is skipped, and control reaches the global run_verification
                    # tail which runs config.test_command/lint/type). If NO global
                    # command exists, FAIL loud INLINE so the global-tail backstop
                    # never double-emits.
                    reason = _trivial_pass_reason(existing_files)
                    if (
                        config.test_command
                        or config.lint_command
                        or config.type_check_command
                    ):
                        _emit_trivial_pass_escalated(
                            event_store, task_id,
                            reason=reason, resolution='full_gate',
                        )
                        logger.info(
                            'INV-1: merge gate escalating would-be trivial pass'
                            ' (%s) to the global full gate',
                            reason,
                        )
                        # Fall through to the global run_verification tail below.
                    else:
                        _emit_trivial_pass_escalated(
                            event_store, task_id,
                            reason=reason, resolution='loud_fail',
                        )
                        logger.warning(
                            'INV-1: merge gate has no global full-gate command'
                            ' (%s) — failing loud (merge_no_evidence)',
                            reason,
                        )
                        return _merge_no_evidence_fail(reason)
                else:
                    # Cheap deterministic backstop (task 2838) OR'd first so it
                    # short-circuits the verify-pipeline-guard.sh subprocess on the
                    # merge hot path; empty globs (default) → False → expression
                    # byte-identical to the guard-only behaviour.
                    # The backstop matches the FULL changed set (task_files) —
                    # including DELETED manifest-relevant paths, which are absent
                    # from existing_files — because removing a file a manifest
                    # enumerates shifts the manifest just as adding one does
                    # (reviewer amendment, task 2838). The reify consult keeps its
                    # existing on-disk existing_files contract.
                    should_override = role == 'merge' and (
                        _merge_config_only_diff_forces_full_gate(config, task_files)
                        or await _verify_pipeline_guard_requires_full_gate(
                            worktree, existing_files,
                        )
                    )
                    if should_override:
                        logger.info(
                            'config-only fast-path overridden by manifest-drift'
                            ' backstop or verify-pipeline-guard'
                            ' — running full gate (no-module_configs merge path)',
                        )
                        # Fall through to the existing global run_verification path.
                    else:
                        logger.info(
                            'Verification mode: trivial pass (no source files, no module configs)',
                        )
                        return _trivial_pass(
                            'No source files changed — verify trivially passes',
                        )
            # NOTE (task γ amendment): unlike the module_configs branch below,
            # this call site deliberately does NOT thread a shared
            # content_cache into _build_fallback_config — doing so would add
            # a keyword argument that TestRunScopedVerificationForwardsWorktreeToFallback
            # .test_worktree_forwarded_to_build_fallback_config (test_verify.py,
            # outside this task's locked modules) cannot accept: it replaces
            # _build_fallback_config with a fixed `(task_files, config=None,
            # worktree=None)` fake with no **kwargs catch-all, so any new
            # call-site keyword breaks it. _build_fallback_config still
            # accepts content_cache for direct/future callers; only this
            # branch's dedup between it and derive_verify_plan's reader below
            # is left unwired pending a follow-up that updates the test double.
            fallback = _build_fallback_config(existing_files, config, worktree=worktree)
            if fallback is not None:
                fallback, floor_reason = verify_fallback_floor.apply_fallback_test_floor(
                    fallback, existing_files, config.test_command, role,
                )
                if floor_reason is not None:
                    logger.info(
                        'Fallback test floor: %s — running %r',
                        floor_reason, fallback.test_command,
                    )
                fallback = _apply_cargo_scope(
                    fallback, existing_files, worktree, scope_cargo_enabled,
                )
                # MARKER DESELECTION (task 3513, the task-3494 twin): widen a
                # file-scoped pytest command whose every target is provably
                # deselected by the effective `-m`, BEFORE it executes. It must
                # happen here and not in _derive_fallback_runs: that pure
                # decision function cannot see the subproject rescoping
                # _build_fallback_config performs, whereas `fallback` IS the
                # rescoped result — so the command's own shape decides. One
                # reader serves both this probe and the plan derivation below.
                fallback_reader = _worktree_reader(worktree)
                fallback, widen_reason = (
                    verify_plan.widen_fallback_for_marker_deselection(
                        fallback, fallback_reader,
                    )
                )
                if widen_reason is not None:
                    # Loud over silent: this is DEGRADATION (the widened run
                    # applies the same addopts, so the trigger files stay
                    # deselected and unrun), not a free coverage upgrade.
                    logger.warning(
                        'Fallback pytest widened to %r — %s',
                        fallback.test_command, widen_reason,
                    )
                fallback_pytest_reason = widen_reason if widen_reason is not None else floor_reason
                logger.info('Verification mode: fallback-scoped (%d files)', len(existing_files))
                # Plan-authoritative execution (task κ,
                # verify-scope-inversion-prd.md): derive_verify_plan's
                # fallback branch supplies the D1/D2 scope_kind DECISION (why
                # a tool slot is FULL_SUITE/FILE_SCOPED/SKIPPED);
                # _build_fallback_config (above) still owns the
                # filesystem-dependent RENDERING (subproject cd-scoping,
                # mixed root+subproject scoping, TYPE/LINT uv-context
                # rescoping, OPAQUE fleet-chain first-clause scoping — see
                # its own docstring) exactly as before this task. Passing
                # `fallback` (the already-executed, already-cargo-scoped
                # ModuleConfig) as `executed_fallback` below folds that
                # rendering back onto the plan via _executed_fallback_plan,
                # so VerifyResult.plan records the EXECUTED command
                # (module_prefix + cmd) rather than an idealized flat
                # '__fallback__' guess that ignores subproject rescoping. Its
                # structural-content read is still NOT deduped against
                # _build_fallback_config's own read above (see the NOTE at
                # the _build_fallback_config call site) — unchanged from
                # before this task.
                fallback_plan = _safe_derive_executed_fallback_plan(
                    existing_files, module_configs, config, fallback_reader, role=role,
                    executed_fallback=fallback,
                    fallback_pytest_reason=fallback_pytest_reason,
                )
                plan_dict = fallback_plan.to_dict() if fallback_plan is not None else None
                if plan_dict is not None:
                    logger.info('Verify plan: %s', plan_dict)
                _persist_verify_plan(
                    plan_dict, worktree, attempt_id=attempt_id,
                    task_id=task_id, archive_root=archive_root,
                )
                fallback_scope_kind = _test_scope_kind(fallback_plan, fallback.prefix)

                async def _verify_fallback(mc: ModuleConfig | None) -> VerifyResult:
                    return await run_verification(
                        worktree, config, mc, max_retries=max_retries,
                        is_merge_verify=is_merge_verify,
                        attempt_id=attempt_id, task_id=task_id, archive_root=archive_root,
                        role=role,
                        # Task 3338 / esc-3062-2: the fallback runs the fleet-wide
                        # `&&` chain, where the shell's short-circuit means an
                        # unrelated earlier subproject's red skips the clause a
                        # task's OWN assigned files live in — and one rc cannot say
                        # so. This is the ONLY call site that opts in.
                        #
                        # ...and NOT for role='merge' (amendment). Removing the
                        # short-circuit is a cost/benefit trade that inverts on the
                        # merge lane. Benefit: the per-segment diagnostic exists so
                        # a task AGENT can read its own result instead of proving
                        # an unrelated red unrelated — but a merge failure goes
                        # straight to a human, who has the whole chain anyway. Cost:
                        # a merge verify whose first subproject goes red would now
                        # run the remaining seven segments, up to the full resolved
                        # budget, with the queue blocked behind it — on the one path
                        # this module already treats as latency-critical (see the
                        # `-n`-cap comment in _run_or_skip_timed: 'merge' is never
                        # -n-capped for exactly this reason). Budget exhaustion is
                        # strictly MORE likely once every segment always runs; the
                        # measured fleet-chain floor (tests/scripts/
                        # test_fallback_verify_config.py::MEASURED_FLEET_SEGMENT_SECS)
                        # is a lower bound, not the whole chain.
                        segment_chained_test=role != 'merge',
                        admission_request=plan_request(admission_plan, fallback.prefix, fallback_scope_kind),
                        in_verify_cache=in_verify_cache,
                    )

                fallback_result = await _execute(fallback_plan, [fallback], _verify_fallback)
                fallback_result.plan = plan_dict
                return _no_tests_ran_verdict(fallback_result, fallback, config, existing_files)

            # For Rust projects with no module_configs and no Python fallback
            # (Reify's layout), try to scope the global commands.
            if existing_files and scope_cargo_enabled:
                synthetic = ModuleConfig(
                    prefix='__cargo_scoped__',
                    test_command=config.test_command,
                    lint_command=config.lint_command,
                    type_check_command=config.type_check_command,
                )
                rewritten = _apply_cargo_scope(
                    synthetic, existing_files, worktree, scope_cargo_enabled,
                )
                if rewritten is not synthetic:
                    logger.info(
                        'Verification mode: cargo-scoped (%d .rs files)',
                        len(existing_files),
                    )
                    return await _execute(None, [rewritten], _verify_alone)

        # INV-1 (task 2883) GLOBAL-tail backstop: the merge gate must never
        # reach the final global run_verification with an empty command set —
        # a config whose test/lint/type commands are all None/'' would make
        # _summarize_checks return a vacuous 0==0==0 PASS, vouching for a tree
        # no gate ever ran on. This path is reached only when Site 2 was NOT
        # entered (task_files empty/None-derived-to-empty) — Site 2 already
        # returns inline for the no-source case — so there is no double emission.
        if role == 'merge' and is_merge_verify and not (
            config.test_command or config.lint_command or config.type_check_command
        ):
            _emit_trivial_pass_escalated(
                event_store, task_id,
                reason='empty_command_set', resolution='loud_fail',
            )
            logger.warning(
                'INV-1: merge gate reached the global tail with no command to run'
                ' — failing loud (merge_no_evidence) rather than a vacuous pass',
            )
            return _merge_no_evidence_fail('empty_command_set')

        logger.info('Verification mode: global (no scope info)')
        return await _execute(None, [None], _verify_alone)
    finally:
        _maybe_prune_archive(archive_root)


#: Receives the task-mu fork's ``passes_in_isolation`` observation and the main
#: SHA it was re-run on. The merge lane binds it to the flake recorder
#: (``merge_lane/worker.py::_main_probe_flake_sink``); this module never imports
#: the recorder, so the discriminator stays pure.
FlakeObservationSink = Callable[[FlakeSuppression, str], Awaitable[None]]

#: The verify role of whoever asks for a main-health probe or an isolated
#: re-run; every verify run on its behalf is admitted under it.
CallerVerifyRole = Literal['merge', 'task']


def _signature_probe_cache(role: CallerVerifyRole) -> dict[tuple[str, str, str], tuple[float, bool]]:
    """The signature verdicts measured at *role*'s probe breadth."""
    return _PROBE_CACHE if role == 'merge' else _TASK_PROBE_CACHE


def _mu_fork_confirmed_red_key(main_sha: str, branch_ids: frozenset[str]) -> tuple[str, str, str]:
    digest = hashlib.sha1('\n'.join(sorted(branch_ids)).encode()).hexdigest()
    return main_sha, 'mu_fork_confirmed_red', digest


async def _wholly_preexisting_after_flake_gate(
    failing_result: VerifyResult,
    branch_ids: frozenset[str],
    config: 'OrchestratorConfig',
    module_configs: 'list[ModuleConfig]',
    git_ops: object,
    main_sha: str,
    flake_sink: FlakeObservationSink | None,
    *,
    role: CallerVerifyRole,
) -> tuple[bool, str]:
    """The task-mu fork's verdict once every one of *branch_ids* is red in main's baseline.

    ``(True, main_sha)`` stands unless the named failures, re-run in isolation
    on main, all PASS: a load flake can starve the same test in the branch's
    gate and in main's one-shot baseline probe, so matching id sets alone can
    declare a green main broken. On ``passes_in_isolation`` the answer is
    ``(False, '')`` and *flake_sink* receives the observation.

    The re-run happens in a worktree pinned at *main_sha*, never the task's
    worktree the caller passes: the verdict is a claim about main, and the
    merge worktree that produced *failing_result* is already gone by the time
    the merge lane classifies (``merge_lane/worker.py::_classify_main_health_red``).
    A task tree is older main plus the branch, so a break that main gained
    after the branch's base would pass there and be wrongly suppressed.

    One-way ratchet: every other outcome keeps ``(True, main_sha)`` — no
    recoverable node-id (checked before any worktree is made), a worktree that
    could not be made, ``unconfirmable``, or an isolated pass that examined
    fewer tests than the junit report names. A confirmed red is cached per
    (main SHA, id set) so sibling merges against a genuinely red main pay one
    re-run; a pass or an unconfirmable answer is a statement about host load
    and is never cached. A raising *flake_sink* is logged and changes nothing.
    """
    if not _extract_failing_test_ids(failing_result.test_output):
        return True, main_sha
    cache_key = _mu_fork_confirmed_red_key(main_sha, branch_ids)
    cached = _PROBE_CACHE.get(cache_key)
    if cached is not None and time.monotonic() - cached[0] < _PROBE_CACHE_TTL:
        return True, main_sha
    # Widened here, not by the caller: at breadth='full' the merge gate ran every
    # registered module, so a red id from a module the task never touched must still
    # map to its subproject.
    rerun_modules = verify_plan.effective_merge_module_configs(config, module_configs)
    observation = await _on_main_probe_worktree(
        git_ops, main_sha,
        lambda probe_worktree: confirm_isolated_rerun_verdict(
            probe_worktree, config, rerun_modules, failing_result,
            call_site=FlakeCallSite.main_probe, role=role,
        ),
        log_label='verify_failure_is_preexisting_on_main mu-fork flake gate',
    )
    if observation is None:
        return True, main_sha
    if observation.verdict is FlakeVerdict.fails_in_isolation:
        _PROBE_CACHE[cache_key] = (time.monotonic(), True)
        return True, main_sha
    if observation.verdict is not FlakeVerdict.passes_in_isolation:
        return True, main_sha
    examined = frozenset(observation.test_ids)
    if len(examined) < len(branch_ids):
        logger.info(
            'verify_failure_is_preexisting_on_main: isolated re-run on main %.8s '
            'passed but examined %d test(s) of the %d the junit report names; '
            'keeping the preexisting verdict', main_sha, len(examined), len(branch_ids),
        )
        return True, main_sha
    logger.warning(
        'verify_failure_is_preexisting_on_main: %s passed on isolated re-run on '
        'main %.8s; downgrading the wholly-preexisting baseline verdict to task-own '
        '(main is not red for these tests)', sorted(examined), main_sha,
    )
    if flake_sink is not None:
        try:
            await flake_sink(observation, main_sha)
        except Exception:
            logger.warning(
                'verify_failure_is_preexisting_on_main: recording the mu-fork flake '
                'observation failed (main_sha=%.8s); the verdict is unaffected',
                main_sha, exc_info=True,
            )
    return False, ''


def _red_modules_to_probe(
    failing_result: VerifyResult, config: 'OrchestratorConfig', module_configs: 'list[ModuleConfig]',
) -> frozenset[str] | None:
    """The modules *failing_result* is red in, among the task's and the registry's; None probes them all.

    Reads units, not :func:`red_module_prefixes_of`'s junit ids, because the
    probe must also attribute lint and type reds, which carry no test id.
    """
    if failing_result.units is None:
        return None
    candidates = {mc.prefix for mc in module_configs} | config.module_configs_or_empty.keys()
    red = verify_evidence.red_modules(failing_result.units, candidates)
    if red is None:
        legs = sorted(verify_evidence.red_module_legs(failing_result.units))
        reason = (
            f'its red module legs {legs} are not all legs of the candidate modules {sorted(candidates)}'
            if legs else 'it has no red module leg'
        )
        logger.info('Main probe: probing the full scoped plan, since the failing verify cannot be narrowed: %s', reason)
    return red


async def verify_failure_is_preexisting_on_main(
    worktree: Path,
    config: 'OrchestratorConfig',
    module_configs: 'list[ModuleConfig]',
    task_files: 'list[str] | None',
    failing_result: VerifyResult,
    git_ops: object,
    *,
    role: CallerVerifyRole,
    flake_sink: FlakeObservationSink | None = None,
) -> tuple[bool, str]:
    """Detect whether *failing_result* is inherited from the current main HEAD.

    The caller's *role* admits every verify this probe runs: the signature
    probe and both isolated confirm re-runs. The junit baseline diff runs only
    for ``role='merge'``. Design: plans/verify-oversubscription-control-prd.md §10.

    LEASE-SAFETY & HOST-AFFINITY (task 2565): this is a leaseless,
    local-only detective classifier.  It NEVER acquires or holds a merge
    :class:`~orchestrator.verify_runner.HostLease` or host slot — it
    verifies via a local ``_mainprobe-`` ephemeral worktree (see below)
    and ``run_scoped_verification`` directly, never routing through
    :class:`~orchestrator.verify_runner.HostAllocator` or
    :class:`~orchestrator.verify_runner.RemoteRunner`.  It also NEVER runs
    remote-affine (probing on the failing verify's origin host, e.g. a
    laptop lease) even when the triggering post-merge verify ran remote —
    it always runs on the dispatching/trust-anchor host.  This is
    deliberate, not incidental: the verdict drives a queue-halting
    born-at-L2 escalation and a "fix main" auto-heal, a
    correctness-critical GLOBAL decision that must answer "is main
    actually broken on the trust anchor?" — reproducing a HOST-SPECIFIC
    toolchain/env/flock/disk quirk from a remote host onto that same
    host's main would falsely conclude main is red (a false queue halt
    plus a false fix-main task), and a remote-affine probe would
    re-introduce the remote-lease / orphaned-remote-build hazards task
    1757's ``_abort_remote_verify`` teardown exists to avoid.  The
    (category, normalised cause_hint) signature comparison below is
    environment-robust for genuine main breaks; a host-specific failure
    that doesn't reproduce locally correctly falls through to
    ``(False, '')`` (task-fault, fail-safe).  Callers thread an
    ``origin_is_local`` signal (derived from the triggering verify's
    ``runner``) through ``_run_deferred_main_health_probe`` down to the
    ``origin_host``/``probe_host`` pair recorded on the
    ``main_health_red`` merge-attempt telemetry purely for OBSERVABILITY
    of the placement decision — it never changes where or how this
    function itself probes.

    Returns:
        ``(True, main_sha)`` iff the same (category, normalised cause_hint) signature
        reproduces on main — the break is preexisting.  The caller can reuse
        *main_sha* for fingerprint composition without a second ``get_main_sha`` call.

        ``(False, '')`` (fail-safe) for any of:
          - Main probe passes (break is task-own).
          - Different signature (break is task-own or different inherited break).
          - A ``no_tests_ran`` failure: a property of the diff's fallback
            scoping, never of main, so it is never probed (task 7041).
          - ``git_ops.get_main_sha()`` fails or returns empty.
          - ``git worktree add --detach`` fails after retries.
          - Any unexpected exception during probing.
          - UNATTRIBUTABLE IDS (task 3226): the task-μ id-diff fast path
            found branch-failing ids absent from main's failing baseline,
            and EVERY one of them is in main's SKIPPED baseline — main never
            RAN them, so the diff is evidence of nothing.  The function then
            falls through to the (category, cause_hint) signature comparison
            and returns whatever THAT concludes.  One attributable id (main
            ran it green) is enough to establish task fault, so a mixed set
            still returns ``(False, '')`` from the diff — the same partition
            :func:`partition_new_failing_ids` gives the merge-queue reason.
            See the 2026-07-29 reify-allowlist incident, whose shape was a
            guard that skipped on one side of a comparison and looked
            pass-shaped on the other.
          - CONFIRM GATE (task 3788): every branch-failing id is red in
            main's baseline, but each named failure passed on an isolated
            re-run on main (``_wholly_preexisting_after_flake_gate``).
          - CONFIRM GATE (task 3597): the signature matched, but
            ``_main_probe_failure_is_isolated_flake`` positively confirmed
            every named failing test passes in isolation on the main
            probe — a CPU-starvation load flake, not a real break.  See
            that function's docstring for the full contract (what it
            re-runs, the precondition that guards against a co-occurring
            genuine lint/type break, the one-way-ratchet guarantee, and
            why the downgrade is deliberately not cached).

    CONFIRM GATES: neither decision path trusts a match blindly.  The
    signature-comparison path re-runs through
    ``_main_probe_failure_is_isolated_flake`` (task 3597); the task-μ
    baseline-diff fork (``failing_result.failing_test_ids is not None``)
    re-runs through ``_wholly_preexisting_after_flake_gate`` (task 3788),
    which hands a ``passes_in_isolation`` observation to *flake_sink*.  Both
    re-run on main, and both are documented on those functions.

    A process-wide TTL cache (keyed by (main_sha, category, normalised cause_hint))
    avoids redundant probes from the same or sibling tasks against an unchanged main.
    Each *role* has its own (``_signature_probe_cache``): the role sets the
    probe's breadth, so a verdict measured at one role never answers the other.
    A task-role signature probe re-runs only the modules red in the failing
    verify (task 12047), and the cache key deliberately ignores that breadth:
    the narrowed and full probes differ only when a module green in the
    failing verify is red on main.

    The task worktree is NEVER mutated — all git ops target *config.project_root*
    (for worktree-level commands) and the detached probe path (for probe verify).
    Cleanup (worktree remove --force + remove_tree of the probe dir) always
    runs in a ``finally`` block.  No broad ``git worktree prune`` is issued so
    concurrently-active sibling probes are not disturbed.

    The probe worktree is created under *git_ops.worktree_base* with a
    ``_mainprobe-<id>`` prefix (mirroring ``_create_merge_worktree``'s
    ``_merge-<id>`` scheme).  Placement under worktree_base ensures environment
    parity: upward directory traversal resolves node_modules / repo-root shared
    installs exactly as task worktrees do.  The ``_mainprobe-`` prefix is
    distinct from ``_merge-`` so the disk-pressure prune
    (``prune_stale_merge_worktrees``, targeting ``_merge-*`` only) never
    reclaims the probe mid-run.
    """
    from orchestrator.git_ops import EphemeralWorktreeError, WorktreeKind

    # Lazy-import normalisation helper from workflow to avoid the
    # verify<->workflow import cycle (workflow imports verify at module level).
    # Using the same normaliser as the loop-guard ensures the comparison is
    # apples-to-apples.
    def _normalize(hint: str | None) -> str:
        try:
            from orchestrator.workflow import _normalize_cause_hint
            return _normalize_cause_hint(hint)
        except Exception:
            return (hint or '').strip().lower()

    try:
        if failing_result.category == verify_fallback_floor.NO_TESTS_RAN_CATEGORY:
            return False, ''
        # Resolve the current main SHA.
        try:
            main_sha: str = await git_ops.get_main_sha()  # type: ignore[union-attr]
        except Exception:
            logger.debug('verify_failure_is_preexisting_on_main: get_main_sha failed', exc_info=True)
            return False, ''
        if not main_sha:
            return False, ''

        # Task μ (verify-scope-inversion-prd.md): when a merge-role caller's
        # failing result carries junit-derived failing_test_ids (merge+full
        # breadth — see run_verification), decide via a per-main-SHA
        # failing-test-id baseline diff instead of the (category, cause_hint)
        # signature comparison below (B1). A baseline of None (B3 degrade —
        # OPAQUE/non-pytest command, or the baseline probe itself failed)
        # falls through to the existing signature-comparison path unchanged,
        # and a task-role caller (task-verify at workflow.py) always takes
        # that legacy path, so it never launches a merge-role baseline probe.
        #
        # Cost (task 5627): DF runs merge_verify_breadth='full', so every red
        # merge gate takes this fork. A cold baseline probes only the modules
        # holding the branch's red ids, each with its unchanged full-suite
        # command. Each module is its own pytest invocation, so its failing
        # set on main does not depend on the others running: exactly as
        # apples-to-apples as a whole-tree probe. It is never narrowed to
        # single test ids (task 4585 measured selection-dependent failures;
        # that would false-halt the queue). Unattributable ids fall back to
        # the whole-tree probe. Baselines live for the SHA's lifetime (see
        # _BASELINE_FAILING_IDS_CACHE), so a gate-pass seed or an earlier
        # probe at the same tip answers without probing.
        if role == 'merge' and failing_result.failing_test_ids is not None:
            baseline = await main_baseline_failing_ids(
                config, module_configs, git_ops, main_sha,
                red_module_prefixes=red_module_prefixes_of(failing_result),
            )
            if baseline is not None:
                branch_ids = frozenset(failing_result.failing_test_ids)
                if is_wholly_preexisting(branch_ids, baseline):
                    return await _wholly_preexisting_after_flake_gate(
                        failing_result, branch_ids, config, module_configs,
                        git_ops, main_sha, flake_sink, role=role,
                    )
                # Task 3226: a SKIP is not a PASS.  An attributable id (main
                # ran it green) blames the branch; a diff made up entirely of
                # ids main skipped proves nothing and defers to the signature
                # comparison below.  An empty branch set keeps the task-fault
                # verdict, exactly as before.
                attributable, unattributable = partition_new_failing_ids(
                    diff_new_failures(branch_ids, baseline), main_sha,
                )
                if attributable or not unattributable:
                    return False, ''
                logger.warning(
                    'verify_failure_is_preexisting_on_main: all %d new branch-'
                    'failing id(s) were SKIPPED on main %.8s (%s) — main never '
                    'ran them, so the id diff supports no verdict; deferring to '
                    'the signature probe instead of blaming the branch',
                    len(unattributable), main_sha, ', '.join(sorted(unattributable)),
                )
            # baseline is None (B3), or every new id was unattributable — fall
            # through to the legacy probe below.

        # Check this role's probe cache before paying the worktree-add cost.
        _norm_hint = _normalize(failing_result.cause_hint)
        _cache_key = (main_sha, failing_result.category or '', _norm_hint)
        _probe_cache = _signature_probe_cache(role)
        _now = time.monotonic()
        if _cache_key in _probe_cache:
            _cached_at, _cached = _probe_cache[_cache_key]
            if _now - _cached_at < _PROBE_CACHE_TTL:
                logger.debug(
                    'verify_failure_is_preexisting_on_main: cache hit '
                    '(main_sha=%.8s, preexisting=%s)', main_sha, _cached,
                )
                return _cached, (main_sha if _cached else '')

        # Probe worktree lifecycle (mint under worktree_base with the
        # '_mainprobe-' band, retry-on-lock-contention add, GUARANTEED scoped
        # cleanup on exit — never a broad 'git worktree prune', DD5) is owned
        # by GitOps.ephemeral_worktree; see its docstring for the full
        # contract.
        #
        # warm_seed=True (task 2567): CoW-seeds the probe's target/ from the
        # shared warm-lane base (reusing GitOps._seed_warm_lane) so the probe
        # starts from a pre-built main and verifies in the warm timeout tier
        # instead of a cold ~30-45min recompile. Fails soft to cold when no
        # warm base exists — see ephemeral_worktree's warm_seed docstring.
        # Sharing the warm base with ordinary task verification means any
        # stale-artifact bias is common-mode across the "preexisting on
        # main?" comparison; the COLD ground truth is the main-tip sweep's
        # periodic cold control plus the cold '_mainsweepconfirm-' confirm
        # worktree (task 5812, superseding 2026-08-12 — cold here would
        # cost 30-45min per probe on the contagion-guard hot path).
        async with git_ops.ephemeral_worktree(  # type: ignore[union-attr]
            WorktreeKind.MAIN_PROBE, main_sha, warm_seed=True,
        ) as tmp_path:
            # A task-role probe re-runs only the modules red in the failing
            # verify, each scoped as the full plan scopes it: module level is
            # sound per the task-4585 note above. Under breadth='full' a
            # merge-role probe runs every registered module, the gate's breadth.
            try:
                main_result = await run_scoped_verification(
                    tmp_path, config, module_configs,
                    task_files=task_files,
                    max_retries=0,
                    role=role,
                    only_modules=(
                        _red_modules_to_probe(failing_result, config, module_configs) if role == 'task' else None
                    ),
                )
            except Exception:
                logger.debug(
                    'verify_failure_is_preexisting_on_main: probe verify raised', exc_info=True,
                )
                return False, ''

            if main_result.passed:
                # Main is clean — the break is task-own.
                _probe_cache[_cache_key] = (time.monotonic(), False)
                return False, ''

            # Compare (category, normalised cause_hint).
            branch_sig = (failing_result.category or '', _norm_hint)
            main_sig = (main_result.category or '', _normalize(main_result.cause_hint))
            is_preexisting = branch_sig == main_sig

            if is_preexisting:
                # CONFIRM GATE (task 3597): a signature match alone is not
                # trusted blindly — see _main_probe_failure_is_isolated_flake's
                # docstring for the full contract.
                flake_ids = await _main_probe_failure_is_isolated_flake(
                    tmp_path, config, module_configs, main_result, role=role,
                )
                if flake_ids is not None:
                    # Repeat-count observability (reviewer_comprehensive
                    # finding 4, task 3597 amendment): the downgrade below is
                    # deliberately not cached (see comment further down), so
                    # a sustained load-flake storm re-pays the full probe +
                    # isolated-rerun cost on every sibling task that hits
                    # this exact signature. That no-cache decision is
                    # unchanged — caching would reintroduce the false-
                    # negative risk it exists to avoid — but the repetition
                    # itself is now named in the WARNING and recorded on the
                    # audit entry instead of recurring silently.
                    _repeat_count = _MAIN_PROBE_DOWNGRADE_REPEAT_COUNTS.get(_cache_key, 0) + 1
                    _MAIN_PROBE_DOWNGRADE_REPEAT_COUNTS[_cache_key] = _repeat_count
                    logger.warning(
                        'verify_failure_is_preexisting_on_main: %s passed on '
                        'isolated re-run on the main probe (sha=%.8s) — '
                        'downgrading from preexisting-main-break to '
                        'task-own (main is not red for these tests)%s',
                        flake_ids, main_sha,
                        (
                            f' [repeat #{_repeat_count} for this exact '
                            f'signature — the verdict is deliberately not '
                            f'cached, so a persistent load-flake storm '
                            f're-probes and re-downgrades every time]'
                        ) if _repeat_count > 1 else '',
                    )
                    _suppressed_flake_records.append({
                        'sha': main_sha,
                        'node_ids': flake_ids,
                        'first_pass_category': main_result.category,
                        'first_pass_cause_hint': main_result.cause_hint,
                        'suppressed_via': 'main_probe_isolated_rerun',
                        'repeat_count': _repeat_count,
                    })
                    # Deliberately NOT cached: a load-flake verdict is a
                    # statement about transient host state, not the main
                    # tip, so caching it would mis-attribute a LATER genuine
                    # red main (same signature) to every sibling task that
                    # hits this cache key within the TTL.
                    return False, ''

            _probe_cache[_cache_key] = (time.monotonic(), is_preexisting)
            return is_preexisting, (main_sha if is_preexisting else '')

    except EphemeralWorktreeError as e:
        logger.warning(
            'verify_failure_is_preexisting_on_main: %s — contagion guard '
            'disabled for this attempt', e,
        )
        return False, ''
    except Exception:
        logger.debug('verify_failure_is_preexisting_on_main: unexpected error', exc_info=True)
        return False, ''


async def run_main_tip_sweep(
    config: 'OrchestratorConfig',
    git_ops: 'GitOps',
    *,
    main_sha: str | None = None,
    seed_mode: SweepSeedMode = SweepSeedMode.COLD,
    event_store: 'EventStore | None' = None,
) -> 'tuple[str, VerifyResult] | None':
    """Run a full unscoped verification sweep against the current main-tip SHA.

    Creates a throwaway detached worktree pinned at *main_sha* under
    ``git_ops.worktree_base`` (``_mainsweep-<hex>`` prefix — distinct from
    ``_merge-``/``_mainprobe-`` so the disk-pressure prune never reclaims it
    mid-run).  Runs ``run_full_verification`` (all subprojects: test + lint +
    typecheck in parallel) and returns ``(main_sha, result)``.

    Args:
        config: Orchestrator configuration.
        git_ops: GitOps instance (needs ``get_main_sha``, ``worktree_base``).
        main_sha: Optional pre-resolved SHA.  When provided the internal
            ``git_ops.get_main_sha()`` call is skipped, eliminating a redundant
            subprocess and closing the TOCTOU window between the harness
            SHA-dedup gate and the worktree pin.  Callers that already resolved
            the SHA (e.g. ``_run_main_tip_sweep`` in harness.py) should pass it.
        seed_mode: Chosen per sweep by the harness's ``MainSweepColdControl``.
            ``COLD`` (the default) builds from nothing: the ground truth.
            ``WARM`` CoW-seeds ``target/`` from the warm-lane base as a
            read-only consumer, failing soft to cold.  The
            ``_mainsweepconfirm-`` confirm worktree always stays cold.
            Either mode provisions the worktree first
            (``_provision_main_tip_worktree``), as a merge verify does; the
            seed mode governs only ``target/``.

    Returns:
        ``(main_sha, VerifyResult)`` on success (result.passed may be False).
        ``None`` (fail-safe) when:
          - ``get_main_sha()`` raises or returns an empty string.
          - ``git worktree add --detach`` fails after retries.
          - Any unexpected exception during sweep setup.
          - ``run_full_verification`` returns ``category`` in
            ``{'pytest_internalerror', 'env_transient'}`` on either the first
            pass or the retry (infra crash / shared-venv-mutation transient,
            not drift).
        The harness treats ``None`` as "no signal — retry next tick" and does
        NOT mark the SHA as swept, so the same tip is retried on the next interval.

    Isolated PRE-FILTER (task 3095, gated by
    ``config.main_tip_sweep_isolated_prefilter_enabled``, default on): when the
    first pass fails, ``_sweep_failure_reproduces_in_isolation`` re-runs JUST
    the named failing node-ids — scoped, forced-serial, generous-timeout — in
    this same pinned worktree BEFORE the full retry is paid for.  Only a
    deterministic reproduction (``True``) short-circuits: the full retry is
    skipped and the FIRST-PASS failing result is returned.  ``False``
    (did-not-reproduce) and ``None`` (unconfirmable) both fall through to the
    unchanged full retry below.  Setting the flag False restores
    byte-identical pre-3095 behavior.

    This is a COST gate, never a verdict.  The pre-filter can shorten the path
    to a failing return but can never produce a passing one, so the sweep
    NEVER returns a ``passed=True`` result derived from subset-only evidence —
    which is what keeps the harness's self-heal precondition intact
    (``_close_superseded_main_sweep_escalations`` fires on a passing sweep
    result, and that must mean a genuine full-verify PASS; an isolated subset
    re-run is weaker evidence than that).  Both error directions are safe:
    a residue-induced false ``True`` only hands a FAILING result to the
    harness, which still re-runs the node-ids in a FRESH worktree via
    ``confirm_main_tip_failure_is_real`` — the sole suppression authority —
    before filing anything; a false ``False`` merely pays for the retry as
    before.

    Retry-on-flake: when the first ``run_full_verification`` call fails (and its
    category is NOT one of the infra sentinels above, NOT ``INFRA_TIMEOUT``, and
    the pre-filter did not short-circuit), the function re-runs it ONCE in the
    same pinned worktree (idempotent; no second ``git worktree add``).  **The
    retry reuses first-pass worktree state by design** — no cleanup of temp
    files, partially-written DBs, or caches is performed before the re-run.  This is intentional: the
    purpose is a fast flake-vs-drift heuristic, not a hermetic isolation
    guarantee.  A first run that fails partway may leave residue that makes the
    retry non-representative in either direction; the single-retry bound and the
    two-failure-escalates rule limit the blast radius.  Host CPU is the
    throughput bottleneck (task 5812), so both passes run with
    ``max_retries=0`` and an ``INFRA_TIMEOUT`` first pass is returned as-is,
    never retried in full.  It names no failing test, so the harness's confirm
    gate cannot check it: the harness files it unless main has moved on, and
    does not count it as a cold verdict.

    - Retry PASSES → emit a WARNING, append a record to
      ``verify._suppressed_flake_records`` (durable in-process audit trail), and
      return ``(main_sha, retry_result)`` so the harness files no drift
      escalation.  NOTE: this suppresses the flake but **MAY MASK a real
      intermittent regression** introduced by a merge.  Since task 3095 that
      masking window is NARROWER but not closed: it is now reachable only when
      the pre-filter did NOT see the named tests reproduce, i.e. the failure
      already looks load-induced — and a genuine FULL green is still required
      to reach it.  A deterministic failure no longer gets a second lottery
      ticket at being masked.
    - Retry FAILS → return ``(main_sha, retry_result)`` so deterministic drift
      still escalates.
    - Retry hits pytest INTERNALERROR or env_transient → return ``None``
      (infra, retry next tick).

    Cleanup: scoped ``git worktree remove --force <tmp_path>`` + ``remove_tree``
    always runs in a ``finally`` block.  NO broad ``git worktree prune`` (DD5
    guarantee: a broad prune would deregister concurrently-active sibling
    probe/merge worktrees).
    """
    from orchestrator.git_ops import (  # lazy, mirrors verify_failure_is_preexisting_on_main
        EphemeralWorktreeError,
        WorktreeKind,
    )

    try:
        # Resolve the current main SHA unless the caller pre-resolved it.
        # Accepting a pre-resolved value eliminates a redundant git rev-parse
        # subprocess and closes the TOCTOU window between the harness SHA-dedup
        # gate and the worktree pin (both now use the same resolved value).
        if main_sha is None:
            try:
                main_sha = await git_ops.get_main_sha()
            except Exception:
                logger.debug('run_main_tip_sweep: get_main_sha failed', exc_info=True)
                return None
        if not main_sha:
            return None

        # Sweep worktree lifecycle (mint under worktree_base with the
        # '_mainsweep-' band, retry-on-lock-contention add, GUARANTEED scoped
        # cleanup on exit — never a broad 'git worktree prune', DD5) is owned
        # by GitOps.ephemeral_worktree; see its docstring for the full
        # contract. _provisioned_ephemeral_worktree provisions it before the
        # body runs.
        async with _provisioned_ephemeral_worktree(
            config, git_ops, WorktreeKind.MAIN_SWEEP, main_sha,
            warm_seed=seed_mode is SweepSeedMode.WARM, role='background',
        ) as tmp_path:
            def _enoent_on_self(r: 'VerifyResult') -> bool:
                """SECONDARY backstop (task 2507): True iff *r* is a
                not-passed result whose cause_hint names an ENOENT ('No
                such file or directory' / '[Errno 2]') referencing THIS
                sweep's own tmp_path — i.e. the worktree vanished mid-run.

                Narrowly scoped to this sweep's own path — deliberately
                NOT a blanket 'unknown_test_failure' addition to
                INFRA_TRANSIENT_CATEGORIES, which would silently swallow
                genuine main-tip drift under that broad category. This is
                defense-in-depth behind the PRIMARY fix (
                GitOps.ephemeral_worktree's flock-liveness guard, which
                stops the warm-lane-GC race that used to cause exactly
                this ENOENT); it backstops residual worktree-vanish causes
                (disk fault, a manual ``rm``) after the flock closes the
                GC race.
                """
                if r.passed or not r.cause_hint:
                    return False
                hint_lower = r.cause_hint.lower()
                return (
                    ('no such file or directory' in hint_lower or '[errno 2]' in hint_lower)
                    and str(tmp_path) in r.cause_hint
                )

            # Run full (unscoped) verification — all discovered subprojects, no scope filter.
            # role='background' (lowest nice tier — task 2391/PRD T3): the sweep is a
            # background asyncio.Task with no dispatch/merge/deploy path awaiting it, so
            # its fan-out should never contend with real task/merge lane verifies.
            # max_retries=0 (task 5812): no pure-timeout re-runs on either pass.
            result = await run_full_verification(
                tmp_path, config, role='background', max_retries=0, event_store=event_store,
            )

            # pytest INTERNALERROR means the test infrastructure itself crashed (e.g. an
            # xdist worker was killed by os._exit).  env_transient means a concurrent
            # `uv sync` elsewhere transiently mutated the shared venv mid-run (vanished
            # xdist/pip).  Both are infra failures, not drift — return the None sentinel
            # so the harness retries next tick and files no false-positive drift L1.
            # The CM's guaranteed cleanup still runs on the way out.
            if result.category in INFRA_TRANSIENT_CATEGORIES:
                logger.warning(
                    'run_main_tip_sweep: %s in first-pass sweep — '
                    'treating as infra crash, not drift (retrying next tick); '
                    'cause_hint=%r',
                    'pytest INTERNALERROR' if result.category == 'pytest_internalerror'
                    else 'environmental shared-venv transient (env_transient)',
                    result.cause_hint,
                )
                return None

            if _enoent_on_self(result):
                logger.warning(
                    'run_main_tip_sweep: sweep worktree %s vanished mid-run '
                    '(cause_hint=%r) — treating as infra transient, not '
                    'drift (retrying next tick)',
                    tmp_path, result.cause_hint,
                )
                return None

            if not result.passed:
                _sha_prefix = main_sha[:12] if main_sha else '?'
                if result.category == FailureCategory.INFRA_TIMEOUT:
                    logger.warning(
                        'run_main_tip_sweep: first-pass sweep timed out at %s '
                        '(cause_hint=%r) — returning the timeout verdict '
                        'without a full-suite retry (task 5812)',
                        _sha_prefix, result.cause_hint,
                    )
                    return (main_sha, result)
                # First pass failed (not an INTERNALERROR).  Re-run once in the same
                # pinned worktree to distinguish a transient load-sensitive flake from
                # deterministic drift.  A second worktree add is NOT needed — the
                # worktree is already pinned at main_sha, so re-running is idempotent.
                # NOTE: worktree state (temp files, partially-written DBs, caches) from
                # the first run is NOT reset before the retry — this is intentional (fast
                # heuristic, not hermetic isolation; see docstring for tradeoff discussion).
                logger.warning(
                    'run_main_tip_sweep: first-pass verification failed at %s '
                    '(category=%r, cause_hint=%r) — retrying once in the same '
                    'worktree to distinguish transient flake from deterministic drift',
                    _sha_prefix, result.category, result.cause_hint,
                )

                # COST pre-filter (task 3095): before paying for a whole
                # second full-suite run, re-run just the named failing
                # node-ids in isolation.  A deterministic reproduction means
                # the full retry is near-certainly wasted work AND that the
                # sweep would otherwise keep adding minutes of background load
                # during a red-main investigation.  Only True short-circuits;
                # False/None both fall through to the unchanged full retry, so
                # a passing sweep result still requires a genuine FULL green.
                #
                # Defense-in-depth: the helper already wraps its own body, so
                # in practice it cannot raise — but a raise escaping HERE would
                # hit run_main_tip_sweep's outer `except Exception` and
                # silently collapse a REAL red-main signal into the None
                # "no signal" sentinel, dropping the drift on the floor. That
                # failure mode is severe and silent enough to be worth pinning
                # against a future edit to the helper, so the call is caught
                # locally and degraded to "did not short-circuit".
                _reproduced: bool | None = None
                if config.main_tip_sweep_isolated_prefilter_enabled:
                    try:
                        _reproduced = await _sweep_failure_reproduces_in_isolation(
                            tmp_path, config, result,
                        )
                    except Exception:
                        logger.warning(
                            'run_main_tip_sweep: isolated pre-filter raised at '
                            '%s — falling through to the full-suite retry',
                            _sha_prefix, exc_info=True,
                        )
                if _reproduced is True:
                    logger.warning(
                        'run_main_tip_sweep: first-pass failure at %s '
                        'reproduced deterministically in isolation '
                        '(category=%r, cause_hint=%r) — skipping the '
                        'full-suite retry and returning the first-pass '
                        'failure; the harness confirm gate still adjudicates '
                        'before any escalation is filed',
                        _sha_prefix, result.category, result.cause_hint,
                    )
                    return (main_sha, result)

                retry = await run_full_verification(
                    tmp_path, config, role='background', max_retries=0, event_store=event_store,
                )

                if retry.category in INFRA_TRANSIENT_CATEGORIES:
                    logger.warning(
                        'run_main_tip_sweep: retry at %s hit %s — '
                        'treating as infra crash, not drift (retrying next tick); '
                        'cause_hint=%r',
                        _sha_prefix,
                        'pytest INTERNALERROR' if retry.category == 'pytest_internalerror'
                        else 'an environmental shared-venv transient (env_transient)',
                        retry.cause_hint,
                    )
                    return None

                if _enoent_on_self(retry):
                    logger.warning(
                        'run_main_tip_sweep: sweep worktree %s vanished '
                        'mid-run on retry (cause_hint=%r) — treating as '
                        'infra transient, not drift (retrying next tick)',
                        tmp_path, retry.cause_hint,
                    )
                    return None

                if retry.passed:
                    logger.warning(
                        'run_main_tip_sweep: first-pass failure at %s did NOT '
                        'reproduce on retry (first-pass category=%r, '
                        'cause_hint=%r) — treating as transient flake and '
                        'suppressing drift escalation. '
                        'NOTE: retry-on-flake MAY MASK a real intermittent '
                        'regression introduced by a recent merge.',
                        _sha_prefix, result.category, result.cause_hint,
                    )
                    # Append to the in-process audit registry so suppressed flakes
                    # remain observable beyond the log stream (tests can inspect
                    # verify._suppressed_flake_records; operators can too via the
                    # live object graph).
                    _suppressed_flake_records.append({
                        'sha': main_sha,
                        'first_pass_category': result.category,
                        'first_pass_cause_hint': result.cause_hint,
                    })
                else:
                    # DETERMINISTIC DRIFT — the exit that used to be silent.
                    # Before this line the failing-retry return logged NOTHING,
                    # so from outside the process a confirmed red main and the
                    # outer `except Exception` swallow below (which also
                    # returns "nothing") were indistinguishable: the last thing
                    # the journal held was the first-pass WARNING above, and
                    # the retry itself can run for hours (5h16m on 2026-09-22).
                    # An operator watching a red main could not tell "detected,
                    # handed to the harness" from "dropped on the floor".
                    logger.warning(
                        'run_main_tip_sweep: first-pass failure at %s '
                        'REPRODUCED on retry (category=%r, cause_hint=%r) — '
                        'deterministic drift confirmed; returning the failing '
                        'result to the harness, which adjudicates it through '
                        'confirm_main_tip_failure_is_real and files the '
                        'red-main L1 unless that gate suppresses it',
                        _sha_prefix, retry.category, retry.cause_hint,
                    )

                # Return the retry result: passing (flake suppressed) or failing
                # (deterministic drift — harness files L1 escalation as usual).
                return (main_sha, retry)

            return (main_sha, result)

    except EphemeralWorktreeError as e:
        logger.warning(
            'run_main_tip_sweep: %s — sweep skipped for this tick', e,
        )
        return None
    except Exception:
        # THE SWALLOW.  Anything reaching here collapses a possibly-REAL
        # red-main signal into the None "no signal" sentinel: the harness does
        # not mark the SHA as swept and files nothing, so a genuine drift is
        # dropped on the floor until the tip moves.  At DEBUG — below the
        # journal's effective level — that drop was completely invisible, and
        # indistinguishable from the (correct) deterministic-drift return
        # above.  ERROR, with the sha and the phase, so it can never again be
        # silent.  Control flow is deliberately UNCHANGED (still the sentinel):
        # raising here would turn a swallowed sweep into a background-service
        # pass failure, a behaviour change well outside this fix.
        logger.error(
            'run_main_tip_sweep: unexpected error during the main-tip sweep '
            'at %s (phase=sweep-body) — returning the "no signal" sentinel, '
            'so any red-main drift at this SHA is NOT reported and will be '
            're-attempted only when the tip advances or the next tick '
            'resolves a different SHA',
            (main_sha[:12] if main_sha else '<unresolved>'),
            exc_info=True,
        )
        return None


# Bound on isolated-rerun attempts per confirm-gate subproject group (task
# 2370). A PASS on ANY attempt within this bound is treated as a confirmed
# flake for that group — mirrors run_main_tip_sweep's single-retry heuristic,
# widened slightly since this re-run is already scoped to just the named
# tests (cheap) and serial (verify_cmd.py::serial_confirm_pytest).
# No config flag: the gate is a strict fail-safe
# improvement over the status quo (a bare, unconfirmed alarm), so it is
# always-on.
_SWEEP_CONFIRM_MAX_ATTEMPTS = 2

#: Generous per-test timeout (seconds) injected into the main-tip-sweep
#: CONFIRM gate's isolated re-run command via ``_with_pytest_timeout_str``.
#: Same rationale as ``_MERGE_FLAKE_CONFIRM_TIMEOUT_SECS`` /
#: ``_SWEEP_PREFILTER_TIMEOUT_SECS``: the
#: ``[tool.pytest.ini_options] timeout`` default is its own ini key, which
#: addopts never carries, so without this
#: explicit override a still-loaded host can starve the isolated confirm
#: run into a false "still fails" verdict — and unlike the merge gate
#: (which only holds a merge), a false verdict HERE files a red-main L1.
#: Kept as a SEPARATE constant from the pre-filter's and the merge gate's
#: so the three are retuned on their own signals.
_SWEEP_CONFIRM_TIMEOUT_SECS: int = 300


class _RerunOutcome(StrEnum):
    """What a bounded isolated re-run actually observed — verify's INTERNAL
    engine vocabulary, deliberately distinct from the wire-facing
    :class:`orchestrator.flake_ledger.FlakeVerdict`.

    Exists because ``bool`` cannot say the third thing. ``_run_isolated_confirm_group``'s
    own log line has always said ``'unconfirmable, not counted as a pass'`` for an
    infra-sentinel attempt, while its return type collapsed that into the same
    ``False`` a genuine red produces — the fact lived in a variable and died in a
    log (INV-2, structured-facts-at-failure). ``confirm_isolated_rerun_verdict``
    needs the distinction to map an infra-sentinel re-run to
    ``FlakeVerdict.unconfirmable`` rather than mislabelling it as a real red.

    PRECEDENCE WITHIN ONE GROUP, when that group's attempts disagree:
    ``passed`` (a pass anywhere is proof the group can run green) > ``failed``
    (a genuine red observed anywhere is real evidence) > ``unconfirmable`` (we
    never actually got a verdict). So a group's ``unconfirmable`` means EVERY
    attempt on THAT group was uninformative, never "some were".

    ACROSS GROUPS, ``confirm_isolated_rerun_verdict`` applies the same relative
    order to the two non-pass outcomes — a ``failed`` group outranks an
    ``unconfirmable`` one, which is why an unconfirmable group does NOT
    short-circuit the groups still to run — with ONE deliberate difference:
    ``passed`` is conjunctive there rather than disjunctive. Every group must
    confirm green, so one group's pass never rescues another group's red.
    """

    passed = 'passed'  # some attempt ran and PASSED — a confirmed flake for this group
    failed = 'failed'  # some attempt ran and genuinely FAILED, none passed
    unconfirmable = 'unconfirmable'  # no attempt produced a usable verdict at all


class _NonVerdictCause(StrEnum):
    """Why an isolated re-run produced no verdict about the code. Each value is
    the prefix of the ledger reason ``_unconfirmable_rerun_reason`` renders.

    The causes are kept apart because a triager acts on each differently.
    ``INFRA_TRANSIENT``: the HOST was unusable; wait, or look at the box.
    ``COMMAND_REJECTED``: pytest refused OUR OWN argv; read the rendered
    command. Folding it into the first would file a code defect as host
    pressure, which is how 350 merge-gate observations came to read as real
    reds with nothing saying the command had been refused (task 5580).
    ``SETUP_ERRORS_ONLY``: the serial re-run named only ERRORs, none of which
    reproduces an original failure; read its ERRORS section, e.g. for
    ``fixture 'worker_id' not found`` (task 3880).
    """

    INFRA_TRANSIENT = 'infra_transient_rerun'
    COMMAND_REJECTED = 'rerun_command_rejected'
    SETUP_ERRORS_ONLY = 'rerun_setup_errors_only'


@dataclass(frozen=True)
class _RerunObservation:
    """What ONE call-site engine actually saw re-running ONE subproject group.

    Richer than a bare :class:`_RerunOutcome` because the ledger row has to
    NAME why a re-run was uninformative (``non_verdict_cause``, present exactly
    when the outcome is ``unconfirmable``), and because the merge gate's
    existing log line renders the observed ``category``/``passed`` pair
    verbatim.
    """

    outcome: _RerunOutcome
    category: str  # VerifyResult.category of the attempt the outcome rests on ('' when none was observed)
    passed: bool  # VerifyResult.passed of that attempt (False when none was observed)
    non_verdict_cause: _NonVerdictCause | None = None

    def __post_init__(self) -> None:
        if (self.outcome is _RerunOutcome.unconfirmable) != (self.non_verdict_cause is not None):
            raise ValueError(
                f'a {self.outcome} re-run observation carries non_verdict_cause='
                f'{self.non_verdict_cause!r}; it must be set exactly when unconfirmable'
            )


#: The categories under which an ISOLATED RE-RUN produced no verdict ABOUT THE
#: CODE: the infra-transient family (a host condition), plus a pytest usage
#: error, which means pytest REJECTED THE ARGV WE BUILT before running a test.
#:
#: Deliberately a SUPERSET used ONLY on the re-run path, and NOT a widening of
#: ``INFRA_TRANSIENT_CATEGORIES`` — that set's consumers are bounded RETRY
#: windows (merge_queue, workflow, the env-recovery retry here), and re-running
#: a byte-identical rejected command cannot help; they would burn their
#: attempts and file a blocking L1 anyway. The honest distinction is narrower
#: than any category flag: only when the command was one WE SYNTHESISED for an
#: isolated re-run does its rejection mean "we could not re-run". That is a
#: property of this path, so it lives here (task 5580).
_RERUN_NON_VERDICT_CATEGORIES = (
    INFRA_TRANSIENT_CATEGORIES | {FailureCategory.PYTEST_USAGE_ERROR}
)


def _classify_rerun_result(
    result: VerifyResult, original: Sequence[PytestFailure],
) -> _RerunObservation:
    """Map ONE completed re-run ``VerifyResult`` to a :class:`_RerunObservation`,
    judging its failures against *original*, the failures it re-runs.

    Both call-site engines classify every attempt here. Category-FIRST,
    deliberately independent of the ``passed`` flag: a non-verdict category is
    never trusted as confirmation EITHER WAY, even in the (normally
    impossible) case it were paired with ``passed=True``, the same rule
    ``run_main_tip_sweep`` applies.
    """
    if result.category in _RERUN_NON_VERDICT_CATEGORIES:
        cause = (
            _NonVerdictCause.COMMAND_REJECTED
            if result.category == FailureCategory.PYTEST_USAGE_ERROR
            else _NonVerdictCause.INFRA_TRANSIENT
        )
        return _RerunObservation(
            _RerunOutcome.unconfirmable, result.category, result.passed, cause,
        )
    if result.passed:
        return _RerunObservation(_RerunOutcome.passed, result.category, result.passed)
    if _rerun_errors_reproduce_nothing(original, parse_pytest_failures(result.test_output)):
        return _RerunObservation(
            _RerunOutcome.unconfirmable, result.category, result.passed,
            _NonVerdictCause.SETUP_ERRORS_ONLY,
        )
    return _RerunObservation(_RerunOutcome.failed, result.category, result.passed)


def _rerun_errors_reproduce_nothing(
    original: Sequence[PytestFailure], rerun: Sequence[PytestFailure],
) -> bool:
    """Whether *rerun* named failures, all of them ERRORs, and none reproduces
    *original*, as ``verify.py::reproduced_failures`` judges reproduction.

    A re-run naming nothing is not covered: a timeout or a crash is red
    evidence that names no test.
    """
    return (
        bool(rerun)
        and all(failure.kind is FailureKind.ERROR for failure in rerun)
        and not reproduced_failures(original, rerun)
    )


def _group_originals(
    original: Sequence[PytestFailure], prefix: str, group_node_ids: Sequence[str],
) -> tuple[PytestFailure, ...]:
    """The *original* failures one subproject group re-runs, re-keyed onto
    *group_node_ids*, the worktree-root-relative ids
    ``_group_node_ids_by_subproject`` qualified them to.

    The scoped re-run runs from the worktree root
    (``verify_plan.py::scope_prefix_to_keyword`` strips the module's cwd), and
    ``reproduced_failures`` compares ids printed from one cwd only.
    """
    targets = set(group_node_ids)
    rekeyed = (
        replace(failure, node_id=f'{prefix}/{failure.node_id}')
        if f'{prefix}/{failure.node_id}' in targets else failure
        for failure in original
    )
    return tuple(failure for failure in rekeyed if failure.node_id in targets)


#: What the main-probe engine reports when every attempt raised.
_NO_ATTEMPT_OBSERVED = _RerunObservation(
    _RerunOutcome.unconfirmable, '', False, _NonVerdictCause.INFRA_TRANSIENT,
)


async def _run_isolated_confirm_group_observation(
    worktree: Path,
    config: 'OrchestratorConfig',
    module_config: ModuleConfig,
    original: Sequence[PytestFailure] = (),
    *,
    role: CallerVerifyRole,
) -> _RerunObservation:
    """Run *module_config* (already scoped + forced-serial) up to
    ``_SWEEP_CONFIRM_MAX_ATTEMPTS`` times against *worktree*, preserving WHAT
    was observed, each attempt judged against *original* by
    ``_classify_rerun_result``.

    The source of truth for this family; ``_run_isolated_confirm_group`` is the
    one lossier shim over it, kept only because its single legacy caller wants
    a bool. This is also the ``main_probe`` call-site engine
    (``_CALL_SITE_POLICY``).

    Reports ``passed`` as soon as any attempt PASSES (that group is a confirmed
    flake). Otherwise ``failed`` if any attempt produced a genuine red — a real
    failure, or a timeout (``VerifyResult.timed_out`` with ``passed=False``) —
    and ``unconfirmable`` only when EVERY attempt was uninformative: classified
    ``unconfirmable``, or raised (caught here so a transient error on one
    attempt doesn't abort the remaining attempts). The observation returned is
    the last attempt of the outcome it reports. Never raises.
    """
    genuine_red: _RerunObservation | None = None
    uninformative = _NO_ATTEMPT_OBSERVED
    for attempt in range(_SWEEP_CONFIRM_MAX_ATTEMPTS):
        try:
            result = await run_verification(
                worktree, config, module_config, max_retries=0, role=role,
            )
        except Exception:
            logger.debug(
                'confirm_main_tip_failure_is_real: isolated re-run raised '
                '(attempt %d/%d) for %r',
                attempt + 1, _SWEEP_CONFIRM_MAX_ATTEMPTS, module_config.test_command,
                exc_info=True,
            )
            continue
        observation = _classify_rerun_result(result, original)
        if observation.outcome is _RerunOutcome.passed:
            return observation
        if observation.outcome is _RerunOutcome.failed:
            genuine_red = observation
            continue
        logger.debug(
            'confirm_main_tip_failure_is_real: isolated re-run hit %s '
            '(attempt %d/%d) for %r — unconfirmable, not counted as a pass',
            _unconfirmable_rerun_reason(observation), attempt + 1,
            _SWEEP_CONFIRM_MAX_ATTEMPTS, module_config.test_command,
        )
        uninformative = observation
    return genuine_red if genuine_red is not None else uninformative


async def _run_isolated_confirm_group(
    worktree: Path,
    config: 'OrchestratorConfig',
    module_config: ModuleConfig,
) -> bool:
    """Run *module_config* (already scoped + forced-serial) up to
    ``_SWEEP_CONFIRM_MAX_ATTEMPTS`` times against *worktree*.

    Returns ``True`` as soon as any attempt PASSES (that group is a confirmed
    flake). Returns ``False`` if every attempt exhausts without a pass —
    covers a genuine failure, a timeout (``VerifyResult.timed_out`` with
    ``passed=False``), a ``_RERUN_NON_VERDICT_CATEGORIES`` member (an infra
    sentinel, or a rejected argv — never trusted as confirmation either way),
    and a raised exception (caught here so a transient error on one attempt
    doesn't abort the remaining attempts).
    Never raises.

    A lossy shim over ``_run_isolated_confirm_group_observation``, which is the
    outcome-preserving source of truth: both ``failed`` and ``unconfirmable``
    flatten to ``False`` here, deliberately, so the ONE remaining caller —
    ``confirm_main_tip_failure_is_real`` — observes no behaviour change at all.
    (The merge gate and the main probe were the other two callers before they
    became thin wrappers over ``confirm_isolated_rerun_verdict``, which consumes
    the observation directly and must NOT lose the distinction.)
    """
    return (await _run_isolated_confirm_group_observation(
        worktree, config, module_config, role='task',
    )).outcome is _RerunOutcome.passed


def _group_node_ids_by_subproject(
    worktree: Path,
    module_configs: dict[str, ModuleConfig],
    node_ids: list[str],
    *,
    log_label: str,
) -> dict[str, list[str]] | None:
    """Map each pytest node-id in *node_ids* to its owning subproject prefix.

    PURE (no I/O beyond ``Path.exists`` probes against the on-disk
    *worktree*), sync, never raises on ordinary input. Extracted from
    ``confirm_main_tip_failure_is_real`` so the main-tip-sweep isolated
    pre-filter reuses it rather than the tree gaining a THIRD copy of this
    block (task 3095). All THREE call sites now share this one implementation
    — ``confirm_main_tip_failure_is_real``,
    ``_sweep_failure_reproduces_in_isolation``, and the merge gate
    ``confirm_merge_verify_flake_suppressible`` (task 3290, which folded in
    the last inline copy; it passes ``{mc.prefix: mc for mc in
    module_configs}`` built from its list-shaped parameter).

    For each node-id, the file component (``node_id.split('::', 1)[0]``) is
    probed against EVERY discovered subproject — not just the first match —
    so a bare relative path that happens to exist under more than one
    subproject can be flagged rather than silently mis-attributed to
    whichever prefix iterates first:

    * ``<worktree>/<prefix>/<relpath>`` exists → subproject-relative node-id;
      the qualified id ``<prefix>/<node_id>`` is recorded.
    * ``<relpath>`` already starts with ``<prefix>/`` and
      ``<worktree>/<relpath>`` exists → already worktree-root-relative; the
      node-id is recorded verbatim.

    Returns:
        ``dict[prefix, list[qualified_node_id]]`` — node-ids owned by the same
        subproject grouped together, INPUT ORDER preserved within each group,
        so a caller can build one scoped re-run command per subproject.
        An empty *node_ids* yields ``{}`` (NOT the None sentinel — "nothing to
        map" is distinct from "unmappable"; callers early-out on empty input
        themselves).

        ``None`` when ANY node-id maps to no discovered subproject (logged at
        INFO with *log_label*). This is the callers' fail-safe signal — one
        unmappable node-id poisons the whole batch rather than the helper
        guessing which subproject it belongs to, or silently running a
        partial subset.

    An ambiguous node-id (relpath present under >1 subproject) resolves
    deterministically to the FIRST candidate by *module_configs* iteration
    order and logs a WARNING naming every candidate prefix and *log_label* —
    a low-likelihood, non-fatal ambiguity, not a fail-safe path.

    A ModuleConfig keyed on an empty prefix is never probed (it would match
    every node-id and yield a leading-slash qualified id); it is skipped with
    a WARNING, so node-ids it alone could own map to nothing (``None``).

    Args:
        worktree: Tree the existence probes run against.
        module_configs: Prefix -> ModuleConfig, freshly discovered on
            *worktree* by the caller (never a snapshot for a different tree).
        node_ids: Extracted failing pytest node-ids, in output order.
        log_label: Caller name, embedded in every log line so an operator can
            attribute the message to the right call site.
    """
    if node_ids and '' in module_configs:
        logger.warning(
            '%s: ignoring ModuleConfig with an empty prefix (test_command=%r) '
            "— an empty prefix would match every node-id and qualify it as "
            "'/<node_id>'",
            log_label, module_configs[''].test_command,
        )
    probe_prefixes = [prefix for prefix in module_configs if prefix]
    groups: dict[str, list[str]] = {}
    for node_id in node_ids:
        file_part = node_id.split('::', 1)[0]
        candidates: list[tuple[str, str]] = []
        for prefix in probe_prefixes:
            if (worktree / prefix / file_part).exists():
                candidates.append((prefix, f'{prefix}/{node_id}'))
            elif file_part.startswith(f'{prefix}/') and (worktree / file_part).exists():
                candidates.append((prefix, node_id))
        if not candidates:
            logger.info(
                '%s: node-id %r did not map to any discovered subproject in '
                '%s — unconfirmable',
                log_label, node_id, worktree,
            )
            return None
        if len(candidates) > 1:
            logger.warning(
                '%s: node-id %r matched %d discovered subprojects (%s) in %s '
                '— using %r; a relative path shared across subprojects can '
                'mis-attribute the isolated re-run to the wrong ModuleConfig',
                log_label, node_id, len(candidates), [c[0] for c in candidates],
                worktree, candidates[0][0],
            )
        matched_prefix, matched_node_id = candidates[0]
        groups.setdefault(matched_prefix, []).append(matched_node_id)
    return groups


def _root_fallback_rerun_module(test_command: str | None) -> ModuleConfig | None:
    """The root *test_command* as the one rerun module of a project with no module configs.

    Only a command that, its uv sync flags aside, is one structured pytest run
    from the worktree root qualifies: it prints root-relative node ids, and
    ``_node_id_test_config`` can scope it, make it serial and bound it.
    """
    if not test_command:
        return None
    parsed = parse_config_command(peel_uv_run_sync_flags(test_command).core)
    if parsed.tool is ToolKind.PYTEST and parsed.raw is None and parsed.cwd_rel is None:
        return ModuleConfig(prefix=verify_plan.FALLBACK_PREFIX, test_command=test_command)
    logger.info(
        'isolated rerun: root test_command %r is not one pytest run from the '
        'worktree root — no root fallback module',
        test_command,
    )
    return None


def _group_node_ids_at_root(
    worktree: Path, prefix: str, node_ids: list[str], *, log_label: str,
) -> dict[str, list[str]] | None:
    """*node_ids* verbatim under *prefix* when every one's file is at the *worktree* root.

    Mirrors ``_group_node_ids_by_subproject``'s contract: ``None`` means unmappable.
    """
    for node_id in node_ids:
        if not (worktree / node_id.split('::', 1)[0]).exists():
            logger.info(
                '%s: node-id %r is not a file at the root of %s — unconfirmable',
                log_label, node_id, worktree,
            )
            return None
    return {prefix: list(node_ids)}


def _rerun_groups(
    worktree: Path,
    config: 'OrchestratorConfig',
    module_configs: list[ModuleConfig],
    node_ids: list[str],
    *,
    log_label: str,
) -> tuple[dict[str, ModuleConfig], dict[str, list[str]] | None]:
    """The rerun modules by prefix, and *node_ids* grouped under those prefixes.

    Registered *module_configs* map through ``_group_node_ids_by_subproject``;
    with none, the root test command is the one module when
    ``_root_fallback_rerun_module`` admits it.
    """
    if module_configs:
        mc_by_prefix = {mc.prefix: mc for mc in module_configs}
        return mc_by_prefix, _group_node_ids_by_subproject(
            worktree, mc_by_prefix, node_ids, log_label=log_label,
        )
    root = _root_fallback_rerun_module(config.test_command)
    if root is None:
        return {}, None
    return {root.prefix: root}, _group_node_ids_at_root(
        worktree, root.prefix, node_ids, log_label=log_label,
    )


def _node_id_test_config(
    module_config: ModuleConfig,
    node_ids: Sequence[str],
    *,
    tree: Path,
    timeout_secs: int,
) -> ModuleConfig:
    """The module's test leg alone, scoped to *node_ids*, serial in the confirm form
    (``verify_cmd.py::serial_confirm_pytest``), with a per-test timeout; uv sync
    flags (``uv_run_sync_flags.py``) are set aside around the rewrite and put back."""
    test_command = module_config.test_command
    if test_command is not None:
        peeled = peel_uv_run_sync_flags(test_command)
        rewritten = _with_pytest_timeout_str(
            _serial_confirm_pytest_str(
                _scope_to_keyword(peeled.core, 'pytest', list(node_ids)),
                invocation_dir=tree,
            ),
            timeout_secs,
            invocation_dir=tree,
        )
        test_command = None if rewritten is None else peeled.restore(rewritten)
    return replace(
        module_config,
        test_command=test_command,
        lint_command=None,
        type_check_command=None,
    )


#: Per-test timeout (seconds) injected into every ``run_node_ids`` run, so a
#: hung test is bounded by it rather than by the verify command timeout.
_NODE_ID_RUN_TIMEOUT_SECS: int = 300

#: An id no testcase reported: no verdict and no failure text.
_NODE_ID_UNREPORTED = NodeIdResult('error')


def _node_id_results(
    report: Path, prefix: str, qualified_by_id: Mapping[str, str],
) -> dict[str, NodeIdResult] | None:
    """The result of each id the junit *report* records; ``None`` when no report parsed.

    An id names the testcase spelled from its qualified id with the rootdir at
    the tree root or at the module dir; a function id without parameters
    names every parametrization of it, and a module or class id every
    testcase under it. An id that names no testcase is left out.
    """
    testcases = _junit_testcase_results(report)
    if testcases is None:
        return None
    results: dict[str, NodeIdResult] = {}
    for node_id, qualified in qualified_by_id.items():
        rooted = (qualified, qualified.removeprefix(f'{prefix}/'))
        spellings = {_junit_spelling(spelled) for spelled in rooted}
        containers = {_junit_container(spelled) for spelled in rooted}
        named = [
            result for testcase, result in testcases.items()
            if spellings & {testcase, testcase.partition('[')[0]}
            or _junit_classname_under(testcase.partition('::')[0], containers)
        ]
        if named:
            results[node_id] = min(named, key=_by_node_id_precedence)
    return results


async def _node_id_run(
    tree: Path,
    config: OrchestratorConfig,
    module_config: ModuleConfig,
    qualified_by_id: Mapping[str, str],
    report: Path,
) -> dict[str, NodeIdResult] | None:
    """One run of *qualified_by_id* into *report*, read back per reported id; ``None`` when no report was read."""
    try:
        await run_verification(
            tree, config,
            _node_id_test_config(
                module_config, list(qualified_by_id.values()),
                tree=tree, timeout_secs=_NODE_ID_RUN_TIMEOUT_SECS,
            ),
            max_retries=0, role='merge', junit_report=report,
        )
    except Exception:
        logger.warning(
            'run_node_ids: running %s in module %r raised — each reads error',
            list(qualified_by_id), module_config.prefix, exc_info=True,
        )
        return None
    return _node_id_results(report, module_config.prefix, qualified_by_id)


_NodeIdSubsetRun = Callable[[Sequence[str]], Awaitable[dict[str, NodeIdResult] | None]]


async def _bisect_refused_run(
    run: _NodeIdSubsetRun, refused: Sequence[str],
) -> dict[str, NodeIdResult]:
    """The results of the *refused* ids, a run that reported none of them, found by bisection.

    The halves run in turn, and a half that reports nothing is split again.
    When the first half reports, the cause lies in the second, so the second
    is split without being run. An id refused alone reports nothing.
    """
    if len(refused) < 2:
        return {}
    first, second = refused[:len(refused) // 2], refused[len(refused) // 2:]
    first_statuses = await run(first)
    if first_statuses:
        return first_statuses | await _bisect_refused_run(run, second)
    first_statuses = await _bisect_refused_run(run, first)
    second_statuses = await run(second) or await _bisect_refused_run(run, second)
    return first_statuses | second_statuses


async def _run_node_id_group(
    tree: Path,
    config: OrchestratorConfig,
    module_config: ModuleConfig,
    qualified_by_id: Mapping[str, str],
    report: Path | None,
) -> dict[str, NodeIdResult]:
    """Every id of one module's group, run together into *report*, which is removed afterwards.

    A run whose written report records none of its ids is bisected.
    """
    if report is None:
        logger.warning(
            'run_node_ids: no junit report path in %s for module %r — %s each read error',
            tree, module_config.prefix, list(qualified_by_id),
        )
        return {node_id: _NODE_ID_UNREPORTED for node_id in qualified_by_id}

    async def run(node_ids: Sequence[str]) -> dict[str, NodeIdResult] | None:
        subset = {node_id: qualified_by_id[node_id] for node_id in node_ids}
        return await _node_id_run(tree, config, module_config, subset, report)

    try:
        results = await run(list(qualified_by_id))
        if results == {}:
            results = await _bisect_refused_run(run, list(qualified_by_id))
    finally:
        _clear_junit_report(report)
    reported = results or {}
    return {node_id: reported.get(node_id, _NODE_ID_UNREPORTED) for node_id in qualified_by_id}


def _node_ids_by_module(
    tree: Path, mc_by_prefix: dict[str, ModuleConfig], ids: Collection[str],
) -> dict[str, dict[str, str]]:
    """``{prefix: {id: qualified id}}``, each id mapped on its own; an unmappable id is left out."""
    by_prefix: dict[str, dict[str, str]] = {}
    for node_id in ids:
        mapped = _group_node_ids_by_subproject(
            tree, mc_by_prefix, [node_id], log_label='run_node_ids',
        )
        if mapped:
            [(prefix, [qualified])] = mapped.items()
            by_prefix.setdefault(prefix, {})[node_id] = qualified
    return by_prefix


async def run_node_ids(
    tree: Path,
    config: OrchestratorConfig,
    module_configs: Sequence[ModuleConfig],
    ids: Collection[str],
    *,
    concurrent_groups: bool = False,
) -> Mapping[str, NodeIdStatus]:
    """Each id's status alone: the projection of :func:`run_node_id_results`, the one node-id runner (INV-5)."""
    results = await run_node_id_results(
        tree, config, module_configs, ids, concurrent_groups=concurrent_groups,
    )
    return MappingProxyType({node_id: result.status for node_id, result in results.items()})


async def run_node_id_results(
    tree: Path,
    config: OrchestratorConfig,
    module_configs: Sequence[ModuleConfig],
    ids: Collection[str],
    *,
    concurrent_groups: bool = False,
) -> Mapping[str, NodeIdResult]:
    """Run exactly the pytest node *ids* in *tree*; return each one's result, keyed as given.

    ``'pass'`` and ``'fail'`` are verdicts on the test. ``'skipped'`` means it
    never ran, which is not a pass: SKIP is not ALLOW. ``'error'`` means no
    verdict was obtained: the id maps to no module in *module_configs*,
    names no testcase, was never reported, errored in setup or teardown, or
    its run raised or wrote no junit report.

    A function id without its parameters names every parametrization, and a
    module or class id every testcase under it: ``'fail'`` if any failed,
    else ``'error'`` if any errored, else ``'skipped'`` if any was skipped,
    else ``'pass'`` (every one passed).

    Each id is mapped to its module on its own, so one unmappable id errors
    alone. The ids of one module run together, serially, scoped and with a
    per-test timeout, through ``_node_id_test_config`` and
    ``run_verification``'s junit chokepoint; each group writes its own report,
    removed after it is read. The isolated-rerun discriminator shares the
    mapping (``_group_node_ids_by_subproject``) and ``_node_id_test_config``.

    pytest refuses a whole argv for one not-found id, and a collection error
    interrupts the session even under ``--continue-on-collection-errors``, so
    a run whose written report records none of its ids is bisected, serially.
    Each id that refuses a run reads ``'error'`` and costs re-runs logarithmic
    in the group's size, not one per sibling. A run that records any of its
    ids finished its session, so an id it does not record is ``'error'``
    without a re-run; a group that wrote no report at all is not re-run.

    *concurrent_groups* runs the module groups at once, each writing its own
    report; the serial default is what an isolation-sensitive caller needs.

    Each result's ``detail`` is its junit failure or error text (see
    :class:`NodeIdResult`): the assertion message, never captured output.
    An id that got no testcase, including every unmappable one, has
    ``detail == ''``.
    """
    mc_by_prefix = {mc.prefix: mc for mc in module_configs}
    qualified_by_prefix = _node_ids_by_module(tree, mc_by_prefix, ids)
    token = uuid.uuid4().hex

    def run_group(prefix: str) -> Awaitable[dict[str, NodeIdResult]]:
        return _run_node_id_group(
            tree, config, mc_by_prefix[prefix], qualified_by_prefix[prefix],
            _prepare_junit_report_path(tree, prefix, group=f'node-ids-{token}'),
        )

    if concurrent_groups:
        group_results = await gather_unwound(*map(run_group, qualified_by_prefix))
    else:
        group_results = [await run_group(prefix) for prefix in qualified_by_prefix]
    results: dict[str, NodeIdResult] = {}
    for one_group in group_results:
        results.update(one_group)
    return MappingProxyType({node_id: results.get(node_id, _NODE_ID_UNREPORTED) for node_id in ids})


#: Generous per-test timeout (seconds) injected into the main-tip-sweep
#: isolated PRE-FILTER's re-run command via ``_with_pytest_timeout_str``.
#: Same rationale as ``_MERGE_FLAKE_CONFIRM_TIMEOUT_SECS``: the
#: ``[tool.pytest.ini_options] timeout`` default is its own ini key, which
#: addopts never carries, so without this explicit
#: override a still-loaded host could starve the isolated run into a false
#: "reproduces" verdict. Kept as a SEPARATE constant from the merge gate's so
#: sweep tuning is not coupled to merge-gate tuning (they are retuned on
#: different signals).
_SWEEP_PREFILTER_TIMEOUT_SECS: int = 300


async def _sweep_failure_reproduces_in_isolation(
    worktree: Path,
    config: 'OrchestratorConfig',
    failing_result: VerifyResult,
) -> bool | None:
    """Does *failing_result*'s named failing test set reproduce in ISOLATION?

    A COST pre-filter for ``run_main_tip_sweep``'s expensive full-suite retry
    — **never a suppression verdict** (task 3095). The sole suppression
    authority remains the harness's fresh-worktree
    ``confirm_main_tip_failure_is_real`` gate; this helper only decides
    whether paying for a second full ``run_full_verification`` is worthwhile.

    Re-runs just the originally-failing node-ids, scoped + forced-serial +
    generous-timeout, in the sweep's OWN already-pinned *worktree* (no second
    ``git worktree add``). First-pass residue in that reused tree is
    deliberately accepted: both error directions are safe by construction (see
    Returns), so hermetic isolation would buy no precision here.

    Returns:
        ``True`` — REPRODUCES: at least one named test still fails in
        isolation, so the failure is deterministic and the full retry is
        near-certainly wasted work. A spurious True (residue-induced) only
        skips the retry and hands a FAILING result to the harness, which still
        re-runs the node-ids in a FRESH worktree before filing — so this
        direction can never manufacture a false alarm.

        ``False`` — DOES NOT REPRODUCE: every named test passed in isolation,
        i.e. a suspected contention flake. The caller must run the full retry
        as before, so a genuine FULL green is still required for the harness's
        self-heal precondition.

        ``None`` — UNCONFIRMABLE: no recoverable node-id (a lint/type failure
        or an unparseable crash notice), a node-id owned by no discovered
        subproject, an infra-sentinel re-run category
        (``INFRA_TRANSIENT_CATEGORIES`` — never trusted as evidence either
        way, independent of the ``passed`` flag), or ANY raised exception. The
        caller falls through to byte-identical pre-3095 behavior.

    Never raises: the whole body is wrapped, and the handler logs at WARNING
    (not debug) — a pre-filter that keeps silently degrading to the expensive
    path must be visible in the log stream.
    """
    try:
        # Cheap early-out: nothing named means nothing to re-run — pay no
        # subprocess at all.
        node_ids = _extract_failing_test_ids(failing_result.test_output)
        if not node_ids:
            return None

        # Discover module configs on the SWEEP worktree (never config's
        # snapshot — that is for a different worktree/SHA). Lazy import
        # mirrors confirm_main_tip_failure_is_real.
        from orchestrator.config import _discover_module_configs

        module_configs = _discover_module_configs(worktree)

        groups = _group_node_ids_by_subproject(
            worktree, module_configs, node_ids,
            log_label='run_main_tip_sweep prefilter',
        )
        # None = an unmapped node-id. An empty dict is unreachable here (the
        # empty-node_ids early-out above already returned), but `not groups`
        # keeps a hypothetical {} from being mistaken for "all groups clean"
        # -> False, which would assert a not-reproduced verdict on zero
        # evidence.
        if not groups:
            return None

        for prefix, group_node_ids in groups.items():
            scoped_mc = _node_id_test_config(
                module_configs[prefix], group_node_ids,
                tree=worktree, timeout_secs=_SWEEP_PREFILTER_TIMEOUT_SECS,
            )
            result = await run_verification(
                worktree, config, scoped_mc, max_retries=0, role='background',
            )
            # Category-first, independent of the passed flag (mirrors
            # run_main_tip_sweep / _run_isolated_confirm_group): an infra
            # sentinel is evidence of nothing, so it maps to UNCONFIRMABLE
            # rather than to either verdict.
            if result.category in INFRA_TRANSIENT_CATEGORIES:
                logger.info(
                    'run_main_tip_sweep prefilter: isolated re-run for %s hit '
                    '%s — unconfirmable, falling through to the full retry',
                    prefix, result.category,
                )
                return None
            if not result.passed:
                logger.info(
                    'run_main_tip_sweep prefilter: %s still failed in '
                    'isolation (category=%r) — deterministic reproduction',
                    group_node_ids, result.category,
                )
                return True

        return False

    except Exception:
        logger.warning(
            'run_main_tip_sweep prefilter: unexpected error — unconfirmable, '
            'falling through to the full-suite retry',
            exc_info=True,
        )
        return None


async def confirm_main_tip_failure_is_real(
    config: 'OrchestratorConfig',
    git_ops: object,
    failing_result: VerifyResult,
    *,
    main_sha: str,
) -> bool:
    """Confirm a main-tip-sweep failure is real before the harness files an alarm.

    ``run_main_tip_sweep``'s own full-suite retry runs in the SAME contended
    worktree, so a load-induced xdist flake reliably fails twice and still
    reaches the harness as "drift" — the false-positive source behind
    esc-main-sweep-ea2bd3c95e33-2 and the 2026-07-09 park_stop/symlink-loop
    incidents. This function is the harness's confirm-before-alarm gate: it
    extracts the named failing pytest node-ids from *failing_result*, and
    re-runs JUST those tests, in ISOLATION (scoped + serial in the confirm
    form, ``verify_cmd.py::serial_confirm_pytest``, plus an explicit generous
    ``--timeout``), in a FRESH probe worktree pinned at *main_sha* — never
    the sweep's own contended worktree.

    The ``--timeout`` (``_SWEEP_CONFIRM_TIMEOUT_SECS``, task 3290) is not
    cosmetic: pyproject's ``[tool.pytest.ini_options] timeout`` default is
    its own ini key, which addopts never carries, so without the
    override a still-loaded host could starve this confirmation into a
    false "still fails" verdict — which here means filing a red-main L1
    escalation for a flake, the exact false positive this gate exists to
    prevent.

    Returns:
        ``False`` (suppress the alarm) ONLY when every named failing test
        demonstrably PASSES on isolated re-run (within
        ``_SWEEP_CONFIRM_MAX_ATTEMPTS`` attempts per owning subproject). On
        suppress, logs a non-blocking INFO note and appends an entry to
        ``_suppressed_flake_records`` (``'suppressed_via': 'isolated_rerun'``)
        so the flake stays observable for de-flaking.

        ``True`` (file the alarm) for every other path — the hard "never
        mask a REAL red" constraint:
          - *failing_result* has no recoverable node-id (a non-test failure
            such as a lint/type error, or an unparseable worker-crash notice).
          - A node-id doesn't map to any subproject discovered in the probe
            worktree.
          - ``git worktree add --detach`` fails after retries.
          - Module discovery, the isolated re-run, or any other step raises,
            times out, or comes back with an infra-sentinel category
            (``pytest_internalerror``/``env_transient``) on every attempt.
          - Any unexpected exception during confirmation.

    The probe worktree is created under ``git_ops.worktree_base`` with a
    ``_mainsweepconfirm-<hex>`` prefix — distinct from ``_mainsweep-``/
    ``_mainprobe-``/``_merge-`` so the disk-pressure prune never reclaims it
    mid-run, and distinct from the sweep's own worktree so this confirmation
    is never contended by the same load that produced the original flake.
    Cleanup (scoped ``git worktree remove --force`` + ``remove_tree``)
    always runs in a ``finally`` block; no broad ``git worktree prune`` (DD5
    guarantee — mirrors ``run_main_tip_sweep``/
    ``verify_failure_is_preexisting_on_main``). Before the re-runs it is
    provisioned like the sweep's worktree (``_provision_main_tip_worktree``),
    so a failure that only an unprovisioned environment produces is never
    confirmed; it stays unseeded (cold).

    Node-id -> subproject mapping: module configs are freshly re-discovered
    on the probe worktree (never reused from *config* — that snapshot is for
    a different worktree/SHA). Each node-id's file component is checked for
    existence as ``<worktree>/<mc.prefix>/<relpath>`` (subproject-relative
    node-id, the common case for the sweep's aggregated per-subproject
    output) or ``<worktree>/<relpath>`` (already worktree-root-relative /
    prefix-qualified). Node-ids owned by the same subproject are grouped into
    one scoped+serial re-run. If a node-id's relative path happens to exist
    under more than one discovered subproject, the first (by module-config
    discovery order) is used and a WARNING is logged — this is a low-
    likelihood, non-fatal ambiguity, not a fail-safe-to-alarm path.
    """
    import uuid  # noqa: PLC0415, I001 — lazy, mirrors run_main_tip_sweep/verify_failure_is_preexisting_on_main
    from orchestrator.config import _discover_module_configs
    from orchestrator.git_ops import _run

    _sha_prefix = main_sha[:12] if main_sha else '?'

    # Cheap early-out: no recoverable node-id means nothing to confirm — pay
    # no worktree-add cost at all.
    node_ids = _extract_failing_test_ids(failing_result.test_output)
    if not node_ids:
        logger.info(
            'confirm_main_tip_failure_is_real: no recoverable node-id in '
            'failure output at %s (category=%r) — unconfirmable, filing alarm',
            _sha_prefix, failing_result.category,
        )
        return True

    tmp_path: Path | None = None
    worktree_added: bool = False
    try:
        base: Path = git_ops.worktree_base  # type: ignore[union-attr]
        base.mkdir(parents=True, exist_ok=True)
        tmp_path = base / f'_mainsweepconfirm-{uuid.uuid4().hex[:8]}'

        # Retry worktree add on transient git lock contention, mirroring
        # run_main_tip_sweep / verify_failure_is_preexisting_on_main.
        _MAX_ADD_RETRIES = 3
        rc, _, err = 1, '', 'not attempted'
        for _attempt in range(_MAX_ADD_RETRIES):
            rc, _, err = await _run(
                ['git', 'worktree', 'add', '--detach', str(tmp_path), main_sha],
                cwd=config.project_root,  # type: ignore[union-attr]
            )
            if rc == 0:
                worktree_added = True
                break
            if _attempt < _MAX_ADD_RETRIES - 1:
                await asyncio.sleep(0.5 * (_attempt + 1))
        if not worktree_added:
            logger.warning(
                'confirm_main_tip_failure_is_real: worktree add failed after '
                '%d retries (rc=%d): %s — cannot confirm, filing alarm',
                _MAX_ADD_RETRIES, rc, err,
            )
            return True

        try:
            module_configs = _discover_module_configs(tmp_path)
        except Exception:
            logger.debug(
                'confirm_main_tip_failure_is_real: module discovery raised',
                exc_info=True,
            )
            return True

        # Map each node-id to its owning subproject via the shared helper
        # (see its docstring for the probe rules). Any unmapped node-id
        # returns None and fails safe to alarm — no guessing which subproject
        # a node-id belongs to.
        groups = _group_node_ids_by_subproject(
            tmp_path, module_configs, node_ids,
            log_label='confirm_main_tip_failure_is_real',
        )
        if groups is None:
            logger.info(
                'confirm_main_tip_failure_is_real: an extracted node-id did '
                'not map to a discovered subproject at %s — unconfirmable, '
                'filing alarm',
                _sha_prefix,
            )
            return True

        await _provision_main_tip_worktree(tmp_path, config, role='task')

        # Each subproject group gets its own scoped + forced-serial isolated
        # re-run. ALL groups must confirm green to suppress.
        for prefix, group_node_ids in groups.items():
            scoped_mc = _node_id_test_config(
                module_configs[prefix], group_node_ids,
                tree=tmp_path, timeout_secs=_SWEEP_CONFIRM_TIMEOUT_SECS,
            )
            if not await _run_isolated_confirm_group(tmp_path, config, scoped_mc):
                return True

        logger.info(
            'confirm_main_tip_failure_is_real: sweep flake suppressed: %s '
            'failed under load, passed on isolated re-run at %s',
            node_ids, _sha_prefix,
        )
        _suppressed_flake_records.append({
            'sha': main_sha,
            'node_ids': node_ids,
            'first_pass_category': failing_result.category,
            'first_pass_cause_hint': failing_result.cause_hint,
            'suppressed_via': 'isolated_rerun',
        })
        return False

    except Exception:
        logger.debug('confirm_main_tip_failure_is_real: unexpected error', exc_info=True)
        return True
    finally:
        # Scoped cleanup: remove only this specific probe worktree.
        # INTENTIONALLY NO 'git worktree prune' (DD5 guarantee).
        if worktree_added and tmp_path is not None:
            try:
                await _run(
                    ['git', 'worktree', 'remove', '--force', str(tmp_path)],
                    cwd=config.project_root,  # type: ignore[union-attr]
                )
            except Exception:
                logger.debug(
                    'confirm_main_tip_failure_is_real: worktree remove failed',
                    exc_info=True,
                )
        if tmp_path is not None:
            with contextlib.suppress(Exception):
                await remove_tree(tmp_path, ignore_errors=True)


# ---------------------------------------------------------------------------
# Merge-gate single flake-retry (PRD task α, cpu-load-robust-verify-prd.md)
# ---------------------------------------------------------------------------

#: Generous per-test timeout (seconds) injected into the α confirm gate's
#: isolated re-run command via ``_with_pytest_timeout_str``. Must comfortably
#: exceed any legitimate single-test wall time: the
#: ``[tool.pytest.ini_options] timeout`` default is its own ini key, which
#: addopts never carries, so without this explicit
#: override the isolated confirm re-run could itself starve under residual load
#: into a false non-suppression. A tunable (PRD §9).
_MERGE_FLAKE_CONFIRM_TIMEOUT_SECS = 300

#: Generous per-test timeout (seconds) injected into the main-probe confirm
#: gate's isolated re-run command via ``_with_pytest_timeout_str``. A
#: SEPARATE constant from ``_SWEEP_CONFIRM_TIMEOUT_SECS`` /
#: ``_MERGE_FLAKE_CONFIRM_TIMEOUT_SECS`` so the three are retuned on their own
#: signals. Same rationale as both: the ``[tool.pytest.ini_options] timeout``
#: default is its own ini key, which addopts never carries,
#: so without this explicit override a still-loaded host can starve the
#: isolated confirm run into a false "still fails" verdict — and here that
#: false verdict would mean a false red-main verdict (BLOCKED awaiting a
#: hotfix for a main that is actually green) survives untouched.
#:
#: Lives beside the merge gate's constant (rather than in the main-probe
#: section it was written in) because both are now read by ``_CALL_SITE_POLICY``
#: below. Kept as two names, deliberately: co-locating the tuning knobs is not
#: the same as coupling them.
_MAIN_PROBE_CONFIRM_TIMEOUT_SECS: int = 300


# ---------------------------------------------------------------------------
# The ONE isolated-rerun discriminator (flake-ledger PRD task β, §8.1)
# ---------------------------------------------------------------------------


async def _merge_gate_isolated_rerun(
    worktree: Path,
    config: 'OrchestratorConfig',
    scoped_mc: ModuleConfig,
    original: Sequence[PytestFailure],
    *,
    role: CallerVerifyRole,
) -> _RerunObservation:
    """The merge gate's re-run engine: ONE shot (PRD §5.1), at *role*, which the
    merge_gate policy fixes at merge, judged against *original* by
    ``_classify_rerun_result``.

    Deliberately does NOT catch: an exception here belongs to
    ``confirm_isolated_rerun_verdict``'s outer fail-CLOSED handler (INV-1), so
    a merge stays red rather than being suppressed on an unobserved re-run.
    """
    result = await run_verification(
        worktree, config, scoped_mc,
        max_retries=0, is_merge_verify=True, role=role,
    )
    return _classify_rerun_result(result, original)


def _log_merge_gate_success(node_ids: list[str], worktree: Path) -> None:
    logger.info(
        'confirm_merge_verify_flake_suppressible: merge-verify flake '
        'confirmed suppressible: %s failed under load, passed on isolated '
        're-run in %s',
        node_ids, worktree,
    )


def _log_merge_gate_group_not_confirmed(
    prefix: str, observation: _RerunObservation,
) -> None:
    logger.info(
        'confirm_merge_verify_flake_suppressible: isolated re-run '
        'for %s did not confirm green (category=%r, passed=%s) — '
        'not suppressing',
        prefix, observation.category, observation.passed,
    )


def _log_main_probe_success(node_ids: list[str], _worktree: Path) -> None:
    # WARNING, not INFO: the merge gate's success only unblocks a merge, but
    # this one contradicts a red-main verdict that would otherwise file an L1.
    logger.warning(
        'verify_failure_is_preexisting_on_main confirm gate: %s passed on '
        'isolated re-run on the main probe — main is not red for these '
        'tests',
        node_ids,
    )


class _RerunEngine(Protocol):
    """How one call site re-runs ONE scoped subproject group, at its caller's role."""

    def __call__(
        self,
        worktree: Path,
        config: 'OrchestratorConfig',
        scoped_mc: ModuleConfig,
        original: Sequence[PytestFailure],
        /,
        *,
        role: CallerVerifyRole,
    ) -> Awaitable[_RerunObservation]: ...


@dataclass(frozen=True)
class _RerunPolicy:
    """Per-call-site knobs for the ONE discriminator.

    INV-5 (no-lockstep-duplication) is about one IMPLEMENTATION of "passes in
    isolation", NOT one set of tuning constants. The two gates differ in five
    genuine, deliberately-calibrated ways — re-run engine, timeout constant,
    log label, success log level, and the partially-measured-session refusal
    — and every one of those is pinned by an existing assertion. Capturing
    them as a ``call_site -> policy`` table gives exactly ONE body to drift
    from while keeping each site's calibration independent and visible in one
    place.

    Shape note (operator ruling 2026-08-12, task-3786 suggestion): the
    verbatim-log-preservation fields are deliberate while only two call
    sites exist; re-judge the 8-field shape when the third call site
    (task kappa's ``chronic_marker``) arrives — that consumer is the real
    test of whether the shape generalizes.
    """

    #: Caller name embedded in every log line so an operator can attribute a
    #: message to the right call site. Also passed to
    #: ``_group_node_ids_by_subproject`` as its ``log_label``.
    log_label: str
    #: Per-test timeout injected into the isolated re-run command. SEPARATE
    #: per site by design — the two are retuned on different signals.
    timeout_secs: int
    #: Whether a failing session that left tests unmeasured is
    #: ``unconfirmable`` before any re-run: a failing leg that reached no test
    #: verdict (task 6247), or an xdist worker death (task 5492). See
    #: ``_unmeasured_session_reason``; merge_gate only — the precondition block
    #: in confirm_isolated_rerun_verdict says why it must NOT apply to the
    #: main probe.
    refuses_partially_measured_sessions: bool
    #: Verdict-vocabulary tail of the "mapping yielded nothing usable" line;
    #: the caller's alone (the shared helper only knows 'unconfirmable').
    unmapped_log_tail: str
    #: Verdict-vocabulary tail of the catch-all "unexpected error" WARNING.
    #: Per-site so each gate's operator grep survives the extraction verbatim.
    error_log_tail: str
    #: How this site re-runs ONE scoped subproject group, judged against that
    #: group's original failures.
    engine: _RerunEngine
    #: Emitted once when every group confirmed green.
    log_success: Callable[[list[str], Path], None]
    #: Emitted per non-confirming group, when the site has such a line today.
    log_group_not_confirmed: Callable[[str, _RerunObservation], None] | None = None
    #: The one role this site may be asked at, or None for a site that re-runs
    #: at whichever role its caller asks.
    fixed_role: CallerVerifyRole | None = None


def _load_sample(
    *,
    read: Callable[[], 'PsiSample'] = read_psi_sample,
    loadavg: Callable[[], tuple[float, float, float]] = os.getloadavg,
) -> dict:
    """Host load at THIS instant, as one flat JSON-native record.

    Ruling D17 (task 3353) stamps this on every verify command, at its start
    and at its end, so the production corpus is itself the load-vs-duration
    measurement rather than something to be reproduced later on a quiet host.

    Four keys: the host CPU ``some`` pressure over 10 s and 60 s, the
    runqueue ratio, and the one-minute load average (task 5671), which makes
    the record comparable with the host's sar loadavg series. Flat rather
    than nested, because the value is written
    STRAIGHT into summary.json — anything needing its own serialisation step
    would be a second place for the shape to drift.

    A degraded component reads ``None``, never ``0.0`` — the convention
    ``_psi_cpu_some10_or_none`` below already establishes and the flake ledger
    already records in SQL. ``0.0`` is a real and common reading (an idle
    host), so fabricating it for a failed read would make "we could not tell"
    indistinguishable from "the host was quiet", in the one record whose
    purpose is telling those apart. The read_ok flags are therefore NOT carried
    as separate fields: ``read_ok`` is exactly ``value is not None``, and two
    spellings of one fact can disagree.

    Degradation is PER COMPONENT, because ``shared.psi`` reads the components
    independently: a host-PSI failure must not discard a runqueue reading that
    succeeded (INV-11). The load average is a separate read again, so neither
    half's failure discards the other's reading.

    Never raises into a caller (INV-1: a telemetry read may not change a
    gate's verdict). The PSI reader already fails open by value, so reaching
    its handler means the telemetry path broke in a way it does not itself
    model — WARNING, not DEBUG, since a column going quietly null is the
    silent-degradation shape the tree-wide gate exists to catch. The load
    average's only documented failure is ``OSError``, which reads ``None``.
    """
    return {**_psi_load_components(read), 'loadavg1': _loadavg1_or_none(loadavg)}


def _psi_load_components(read: Callable[[], 'PsiSample']) -> dict:
    """``_load_sample``'s three PSI keys, each ``None`` when its read degraded."""
    try:
        sample = read()
    except Exception:
        logger.warning(
            '_load_sample: PSI read failed; recording null PSI load fields '
            'for this command',
            exc_info=True,
        )
        return {'cpu_some10': None, 'cpu_some60': None, 'runqueue_ratio': None}
    return {
        'cpu_some10': sample.cpu_some10 if sample.read_ok else None,
        'cpu_some60': sample.cpu_some60 if sample.read_ok else None,
        'runqueue_ratio': (
            sample.runqueue_ratio if sample.runqueue_read_ok else None
        ),
    }


def _loadavg1_or_none(loadavg: Callable[[], tuple[float, float, float]]) -> 'float | None':
    """The one-minute load average, or ``None`` when the host cannot report it."""
    try:
        return float(loadavg()[0])
    except OSError:
        return None


def _xdist_workers(cmd: str, verify_env: 'Mapping[str, str] | None') -> dict:
    """The xdist worker facts for *cmd*, as two independently-nullable fields.

    Ruling D17 (task 3353) asks for "the worker count actually in effect".
    Measured, the dominant live case admits no single answer: the orchestrator
    ``test_command`` carries no ``-n``, so the count is decided by pyproject
    ``addopts``, which this path never reads. Reporting one resolved integer
    would therefore mean guessing (hand back the env value with nothing asking
    for it) or fabricating (hand back a default) — and a guessed worker count
    inside a measurement corpus is indistinguishable from a measured one a
    month later, which is the class of fabricated datum this stamp exists to
    remove.

    So two orthogonal facts, separately sourced:

    - ``n_flag`` — the worker count the command's argv APPLIES, AS PARSED, or
      ``None`` when it names none; which count that is, in every spelling, is
      ``verify_cmd.py::applied_worker_count``'s to decide. Read off the
      STRUCTURED ``base_flags``, never by regex over the string: a regex would
      find the ``-n`` inside a cpu-governed ``<exec> -- /bin/bash -c '...'``
      payload and report it as this command's flag. A stamp that bound
      ``-n`` alone would report ``n_flag: null`` for a module config using the
      long spelling, which the census reads as "no flag on argv, so addopts
      decided the count" — a wrong fact, silently, in the corpus this
      deliverable exists to make trustworthy.
    - ``auto_num_workers`` — ``PYTEST_XDIST_AUTO_NUM_WORKERS`` as this command's
      own subprocess will see it, or ``None`` when nothing sets it. Resolved by
      asking ``_target_subprocess_env`` — the SAME builder ``_run_cmd`` spawns
      with — and NOT by reading *verify_env*, which is only the config OVERLAY
      (``config.verify_env`` + the module's + ``DF_VERIFY_ROLE``). The child env
      is ``os.environ`` minus the venv/``ORCH_`` scrub with that overlay applied
      LAST, so an AMBIENT value is in effect for the command; reading the
      overlay alone recorded ``null`` for it — "not set" about a variable that
      was set, in the record whose whole purpose is saying what the run
      experienced. This repo pins the key in top-level ``verify_env``, so the
      live path agreed by luck; ``dark-factory-orchestrator.yaml`` sets it
      ambiently at unit level too, and a targeted project that does not pin it
      recorded a false null. Asking the builder also keeps the precedence and
      the scrub unrestated here, so the stamp cannot drift from what the spawn
      does.

      Reported independently of ``n_flag``: a reader that wants the effective
      count joins them itself, and can see when it cannot.

    ``None`` for every non-pytest tool and for a raw-retained chain — the same
    no-op guards ``apply_pytest_numprocesses`` documents, for the same reason:
    a chain has no ONE invocation's flag to report.

    Never raises (INV-1), like ``_load_sample`` above. The env is read BEFORE
    the parse so an unparseable command still reports the fact that WAS
    knowable, rather than nulling both.
    """
    n_flag: str | None = None
    auto_num_workers: str | None = None
    try:
        auto_num_workers = _target_subprocess_env(
            dict(verify_env) if verify_env else None,
        ).get('PYTEST_XDIST_AUTO_NUM_WORKERS')
        parsed = parse_config_command(cmd)
        if parsed.tool is ToolKind.PYTEST and parsed.raw is None:
            n_flag = applied_worker_count(parsed.base_flags)
    except Exception:
        logger.warning(
            '_xdist_workers: could not read the worker facts off %r; '
            'recording nulls for this command',
            cmd,
            exc_info=True,
        )
    return {'n_flag': n_flag, 'auto_num_workers': auto_num_workers}


def _psi_cpu_some10_or_none() -> float | None:
    """Host CPU pressure at observation, or ``None`` when it is not knowable.

    The sample-to-value mapping has one home, ``shared.psi.cpu_some10_or_none``.
    The ``except`` is belt to that braces: a TELEMETRY read must never change
    a gate's verdict, so it may not raise into the discriminator.
    """
    try:
        sample = read_psi_sample()
    except Exception:
        # WARN, not DEBUG: ``read_psi_sample`` already fails OPEN via
        # ``read_ok=False``, so reaching this handler at all means the
        # telemetry path broke in a way it does not itself model. Swallowing
        # that at DEBUG is the silent-degradation shape the tree-wide
        # silent-fallthrough gate exists to catch — the verdict is still
        # unaffected (INV-1: telemetry may not change a gate's answer), but
        # the psi column going quietly null must be visible to an operator.
        logger.warning(
            '_psi_cpu_some10_or_none: PSI read failed; '
            'recording psi_cpu_some10=None for this observation',
            exc_info=True,
        )
        return None
    return cpu_some10_or_none(sample)


#: The only failing-leg categories verify_classify.py::classify_failure
#: assigns after the leg's tests ran to a verdict: a FAILED line, or the
#: ladder's fall-through, where an ERROR-only session (a fixture-setup
#: timeout) lands while still naming its node-ids. Every other category means
#: the leg was stopped, or failed before any test was judged; a red lint or
#: type leg lands lint_error/type_error and a verdictless pytest exit lands
#: infra_abort, all refused. Residual: the fall-through also holds a TEST leg
#: that named no test (pytest rc=5), which the aggregated list cannot tell
#: apart. Why anything else refuses suppression:
#: test_flake_discriminator.py::TestLegWithoutVerdictIsUnconfirmable.
_VERDICT_BEARING_LEG_CATEGORIES: frozenset[FailureCategory] = frozenset({
    FailureCategory.TEST_FAILURE, FailureCategory.UNKNOWN_TEST_FAILURE,
})


def _unmeasured_session_reason(failing_result: VerifyResult) -> str | None:
    """Why the failing session left tests that no isolated re-run of its named
    failures can vouch for, or ``None`` when it did not.

    Reads EVERY failing leg's category: the aggregated list carries no leg
    identity, and a stopped lint leg that printed nothing leaves
    ``lint_output`` empty. An unrecorded list (``None`` or ``[]``) is never a
    licence (the contract on ``VerifyResult.failing_leg_categories``), and
    ranks last because it is an absence of evidence.
    """
    recorded = failing_result.failing_leg_categories
    without_verdict = next(
        (c for c in recorded or () if c not in _VERDICT_BEARING_LEG_CATEGORIES), None,
    )
    if without_verdict is not None:
        return f'leg_without_verdict:{without_verdict}'
    if _shows_xdist_worker_death(failing_result.test_output):
        return 'session_truncated'
    if not recorded:
        return 'leg_categories_unrecorded'
    return None


def _unconfirmable_rerun_reason(observation: _RerunObservation) -> str:
    """Name WHY an ``unconfirmable`` isolated re-run produced no verdict, for
    the ledger row: its :class:`_NonVerdictCause`, then its category.

    Every category that produced the existing string before still produces it
    BYTE-for-byte: θ's class-1 rate and any operator grep keyed on it are
    unaffected.
    """
    return f'{observation.non_verdict_cause}:{observation.category or "unknown"}'


def _observe(
    verdict: FlakeVerdict,
    test_ids: Iterable[str],
    *,
    call_site: FlakeCallSite | str,
    runner: str,
    reason: str | None = None,
    now: datetime | None = None,
) -> FlakeSuppression:
    """The ONLY construction site for a ``FlakeSuppression`` in this module.

    Routing every return through one builder is what makes INV-2 (the
    discriminator is TOTAL) structural rather than a reviewing burden: no
    branch can construct a verdict that forgets ``observed_at`` or the psi
    reading, and no branch can return ``None``.

    ``observed_at`` is stamped HERE, at OBSERVATION time — not at record time
    — because it is one third of §8.3's ``(test_id, observed_at, call_site)``
    idempotency key: a replayed merge-path write must land one row, not two.
    """
    return FlakeSuppression(
        verdict=verdict,
        test_ids=tuple(test_ids),
        observed_at=(now or datetime.now(UTC)).isoformat(),
        call_site=call_site,  # type: ignore[arg-type]  # see coercion in the caller
        runner=runner,
        psi_cpu_some10=_psi_cpu_some10_or_none(),
        unconfirmable_reason=reason,
    )


async def confirm_isolated_rerun_verdict(
    worktree: Path,
    config: 'OrchestratorConfig',
    module_configs: list[ModuleConfig],
    failing_result: VerifyResult,
    *,
    call_site: FlakeCallSite | str,
    role: CallerVerifyRole,
    runner: str = 'local',
    now: datetime | None = None,
) -> FlakeSuppression:
    """THE isolated-rerun discriminator: did *failing_result*'s named failures
    pass when re-run alone (PRD §8.1)?

    ONE implementation of "passes in isolation", shared by every gate that
    needs the question answered, so the gates cannot drift into different
    answers (INV-5). Per-site calibration lives in ``_CALL_SITE_POLICY``; the
    body is common.

    Returns a ``FlakeSuppression`` ALWAYS — never ``None``, never a bare list
    (INV-2). Both existing gates map every non-``passes_in_isolation`` verdict
    back to ``None`` at their wrapper, so no gate's behaviour changes today;
    what changes is that the reason is now stated instead of dropped.

    NEVER RAISES (INV-1), and an unexpected exception deliberately maps to
    ``fails_in_isolation`` rather than ``unconfirmable``: the merge path
    (merge_queue.py) has no ``VerifyInfraError`` handler, so the only safe
    default is "merge stays red". That is a different judgement from the
    named-``unconfirmable`` paths, which are cases we UNDERSTAND well enough
    to say we could not tell — an unhandled exception is not.

    The one raise is a caller defect, not an outcome: a site whose policy
    fixes its role (``fixed_role``; the merge gate re-runs at ``merge``) asked
    at another *role* raises ``ValueError`` before anything runs.

    PURE (INV-5). It OBSERVES; it does not act. Deliberately absent, and
    fenced by ``TestConfirmIsolatedRerunVerdictIsPure``: no event emit, no
    ledger write, no escalation, no task filing, no suppression-streak bump,
    and no worktree churn. Those side-effects belong to the RECORDER (task ε),
    and keeping them out is what lets this run wherever the worktree is —
    local or remote — with the dispatcher doing the recording afterwards from
    the returned ``FlakeSuppression``. This is why the module imports only the
    three vocabulary types from ``flake_ledger`` and never its writers: the
    import surface makes the purity structural rather than a reviewing burden.
    ``read_psi_sample`` is the one read added, and it is wrapped so it can
    never raise — a telemetry read must never change a gate's verdict.

    SAME-TREE (INV-3): every re-run targets the GIVEN *worktree*. No
    ``git worktree add``/``remove``, no cleanup ``finally``.

    SERIAL + ISOLATED + GENEROUS TIMEOUT (INV-4): each subproject group is
    re-run through ``_node_id_test_config`` with ``policy.timeout_secs``, so
    only the named tests run, serially, under the governing pyproject
    ``addopts`` minus xdist and an explicit ``--timeout`` in place of its ini
    per-test default.

    At the merge gate (``policy.refuses_partially_measured_sessions``) no
    re-run is attempted when the failing session left tests unmeasured: a
    failing leg that reached no test verdict is
    ``unconfirmable('leg_without_verdict:<category>')`` (task 6247), and an
    xdist worker death is ``unconfirmable('session_truncated')`` (task 5492),
    because no re-run of the named tests can vouch for the ones never judged.

    That command is one WE BUILD, which is why pytest REJECTING it
    (``FailureCategory.PYTEST_USAGE_ERROR``) is ``unconfirmable`` rather than
    a red: no test ran, so nothing in the result is evidence about the code,
    and reporting it as ``fails_in_isolation`` would launder a defect in this
    module into a verdict about the branch. See
    ``_RERUN_NON_VERDICT_CATEGORIES``. So is a re-run whose failures are all
    ERRORs reproducing none of its group's originals (``_classify_rerun_result``).

    Node-id -> subproject mapping DELEGATES to
    ``_group_node_ids_by_subproject`` over ``{mc.prefix: mc for mc in
    module_configs}`` — the same shared helper ``confirm_main_tip_failure_is_real``
    and the sweep pre-filter use. The list -> dict conversion is
    order-preserving on a prefix-deduped list, so candidate iteration and
    first-wins ambiguity resolution are unchanged. The mapping runs over the
    GIVEN *module_configs* + *worktree*, never re-discovered. With no
    *module_configs*, the root test_command is the one ``__fallback__``
    subproject when it is one structured pytest run from the root
    (``_root_fallback_rerun_module``) and every failing file is at the root.
    Otherwise nothing maps, and files-not-on-disk map nothing either: an
    honest ``unconfirmable`` rather than a guess.

    ``test_ids`` carries the extracted node-ids (xdist group suffix already
    stripped at extraction), never the prefix-qualified group ids — the
    qualified id is a re-run implementation detail (which subproject to invoke
    pytest from), whereas the raw node-id is the test's IDENTITY and is what
    α's ``flake_debt.test_id`` primary key and §8.3's idempotency key are built
    on. Recording a prefix-qualified variant would split one test's debt across
    two rows.

    Args:
        worktree: The tree to re-run in. Judged as given (INV-3).
        config: Orchestrator config, passed through to ``run_verification``.
        module_configs: Subprojects to map node-ids against, as given by the
            caller.
        failing_result: The failing result whose named tests are re-examined.
        call_site: Which gate is asking. Selects the ``_CALL_SITE_POLICY``
            entry; a valid member with no entry answers ``unconfirmable``.
        role: The verify role every isolated re-run is admitted under: the
            role of the caller asking. Must be the site's ``fixed_role`` when
            its policy has one.
        runner: WHERE the re-run ran. ``'local'`` is correct for both of this
            task's in-process call sites; it exists so the dispatcher can
            supply the true origin at the remote boundary (task ε).
        now: Observation timestamp, for deterministic tests. Defaults to
            ``datetime.now(UTC)``.
    """
    # Bound BEFORE the try so the except handler can never hit an unbound
    # local and re-raise a NameError out of a public entry point (α's
    # record_flake_occurrence sets this precedent for the same reason).
    node_ids: list[str] = []
    try:
        coerced_site: FlakeCallSite | str = FlakeCallSite(call_site)
    except ValueError:
        # Keep the raw string on the returned FlakeSuppression: the dataclass
        # has no runtime validation, and α's record_flake_occurrence already
        # coerces + degrades loudly through B12 rather than persisting a
        # guess. Fall through to the catch-all so this fails CLOSED.
        coerced_site = call_site

    try:
        policy = _CALL_SITE_POLICY[coerced_site]  # type: ignore[index]
    except (KeyError, TypeError):
        if isinstance(coerced_site, FlakeCallSite):
            # A VALID member with no β policy — a known-unknown (chronic_marker
            # is task κ's), not a defect. Answering honestly keeps it countable
            # in θ's class-1 rate instead of hiding it in the exception path.
            logger.info(
                'confirm_isolated_rerun_verdict: no policy registered for '
                'call_site %r — unconfirmable', str(coerced_site),
            )
            return _observe(
                FlakeVerdict.unconfirmable, (),
                call_site=coerced_site, runner=runner,
                reason=f'unsupported_call_site:{coerced_site}', now=now,
            )
        logger.warning(
            'confirm_isolated_rerun_verdict: uncoercible call_site %r — '
            'failing closed to red', call_site,
        )
        return _observe(
            FlakeVerdict.fails_in_isolation, (),
            call_site=coerced_site, runner=runner, now=now,
        )
    if policy.fixed_role is not None and role != policy.fixed_role:
        raise ValueError(
            f'confirm_isolated_rerun_verdict: call_site={coerced_site} re-runs only '
            f'at role={policy.fixed_role!r}, asked at role={role!r}'
        )

    try:
        # INV-1 (task 2883): a merge gate that resolved to "nothing to run"
        # judged nothing. Named for itself, because its summary rides in
        # type_output and the next check would misreport a failed type leg.
        if failing_result.category == _MERGE_NO_EVIDENCE_CATEGORY:
            return _observe(
                FlakeVerdict.unconfirmable, (),
                call_site=coerced_site, runner=runner,
                reason=_MERGE_NO_EVIDENCE_CATEGORY, now=now,
            )

        # PRECONDITION, both gates: bail before ANY work when another leg is
        # known non-clean, because re-running the named TEST node-ids is no
        # evidence about it. At the main probe, ``_summarize_checks``/
        # ``_worst_category`` picks ONE category across the legs, so a
        # co-occurring lint/type break can hide behind the test leg's category
        # and a pass would wrongly downgrade a genuinely red main. At the merge
        # gate a pass replaces the WHOLE result and lands the tree, and the
        # post-suppression unscoped gate re-checks types but not lint. See
        # test_flake_discriminator.py::TestFailingLintOrTypeLegIsUnconfirmableAtBothGates.
        # ``lint_output``/``type_output`` are populated ONLY when that leg's
        # return code was non-zero, so a non-empty value is a precise, free
        # signal; a leg that failed while printing nothing is caught only if
        # its category is not verdict-bearing (see
        # ``_VERDICT_BEARING_LEG_CATEGORIES``).
        if failing_result.lint_output or failing_result.type_output:
            return _observe(
                FlakeVerdict.unconfirmable, (),
                call_site=coerced_site, runner=runner,
                reason='other_leg_failed', now=now,
            )

        node_ids = _extract_failing_test_ids(failing_result.test_output)
        original_failures = parse_pytest_failures(failing_result.test_output)
        # PRECONDITION, merge_gate only: a leg that reached no test verdict, or
        # a worker death, means the named failures are not the only unmeasured
        # tests. At the merge gate a passes_in_isolation LANDS the tree, and no
        # re-run of the named ids can speak for the tests left without a
        # verdict (INV-1). At the
        # main probe the same verdict only downgrades "main is broken" to
        # "task-own red", so nothing lands; refusing there would declare main
        # broken on no evidence, and task 3597's ground truth (esc-3514-2) is
        # an aborted xdist run. The ids are still named so the ledger counts
        # them.
        unmeasured_reason = (
            _unmeasured_session_reason(failing_result)
            if policy.refuses_partially_measured_sessions else None
        )
        if unmeasured_reason is not None:
            logger.info(
                '%s: failing session left tests unmeasured (%s) — '
                'unconfirmable, not re-running %s',
                policy.log_label, unmeasured_reason, node_ids[:10],
            )
            return _observe(
                FlakeVerdict.unconfirmable, node_ids,
                call_site=coerced_site, runner=runner,
                reason=unmeasured_reason, now=now,
            )
        if not node_ids:
            # We examined NOTHING — an opaque/lint/type-only failure names no
            # test. test_ids is empty, which §8 permits only on `unconfirmable`.
            return _observe(
                FlakeVerdict.unconfirmable, (),
                call_site=coerced_site, runner=runner,
                reason='no_recoverable_node_ids', now=now,
            )

        mc_by_prefix, groups = _rerun_groups(
            worktree, config, module_configs, node_ids, log_label=policy.log_label,
        )
        # `not groups`, NOT `is None`: BOTH sentinels must fail closed. Falling
        # into the groups.items() loop with an empty dict would exit having run
        # ZERO isolated re-runs and then report `passes_in_isolation` — a full
        # suppression verdict on zero evidence, letting a genuinely red merge
        # land.
        if not groups:
            # Name the offending node-ids HERE so this ONE line answers both
            # "which tests failed to map?" and "what did the gate decide?"
            # without correlating a second line: the shared helper's own INFO
            # names the first unmappable node-id but only knows the neutral
            # 'unconfirmable', while the verdict vocabulary is the CALLER's
            # alone (hence policy.unmapped_log_tail). Rendering `groups` also
            # separates the reachable None case from the defensive-only {}.
            # The preview is bounded — a mass failure can extract hundreds of
            # node-ids, and a log line is not a report.
            shown = node_ids[:10]
            extra = len(node_ids) - len(shown)
            logger.info(
                '%s: node-id -> subproject mapping yielded nothing usable (%r) '
                'for %s%s in %s — unconfirmable, %s',
                policy.log_label, groups, shown,
                f' (+{extra} more)' if extra else '', worktree,
                policy.unmapped_log_tail,
            )
            # We DID examine these specific tests, so they are named (PRD B6)
            # — unlike the "nothing to examine" branch above.
            return _observe(
                FlakeVerdict.unconfirmable, node_ids,
                call_site=coerced_site, runner=runner,
                reason='node_ids_unmapped_to_subproject', now=now,
            )

        # Each subproject group gets its own scoped + forced-serial +
        # generous-timeout isolated re-run in the SAME worktree (INV-3 — the
        # discriminator judges the tree it was handed and never mints another).
        # ALL groups must confirm green.
        #
        # CROSS-GROUP PRECEDENCE extends _RerunOutcome's within-group rule: a
        # genuine red observed in ANY group is real evidence and outranks "we
        # could not re-run" observed in another, so an `unconfirmable` group is
        # REMEMBERED and the remaining groups are still re-run rather than
        # short-circuiting. Short-circuiting on it would make the recorded
        # verdict depend on `groups` iteration order — i.e. on which subproject
        # prefix happens to come first — so the same failing result could be
        # labelled `unconfirmable` or `fails_in_isolation` run to run, and a
        # run where one group hit an infra sentinel while another was genuinely
        # red would report the "some groups were uninformative" case the
        # doctrine forbids. Both verdicts still map to None at today's
        # wrappers; what this buys is an HONEST verdict for ε's ledger row and
        # θ's class-1 unconfirmable rate. A `failed` group still returns at
        # once: no later group can outrank it, so there is nothing to gain by
        # continuing and a full re-run's cost to lose.
        unconfirmable_observation: _RerunObservation | None = None
        for prefix, group_node_ids in groups.items():
            scoped_mc = _node_id_test_config(
                mc_by_prefix[prefix], group_node_ids,
                tree=worktree, timeout_secs=policy.timeout_secs,
            )
            observation = await policy.engine(
                worktree, config, scoped_mc,
                _group_originals(original_failures, prefix, group_node_ids),
                role=role,
            )
            if observation.outcome is _RerunOutcome.passed:
                continue
            if policy.log_group_not_confirmed is not None:
                policy.log_group_not_confirmed(prefix, observation)
            if observation.outcome is not _RerunOutcome.unconfirmable:
                # A genuine red anywhere is decisive — return at once,
                # preserving today's early `return None`.
                return _observe(
                    FlakeVerdict.fails_in_isolation, node_ids,
                    call_site=coerced_site, runner=runner, now=now,
                )
            # We could not RE-RUN this group, which is not evidence the test is
            # red. Reporting it as `fails_in_isolation` would launder an
            # infrastructure failure into a verdict about the code — so hold it
            # and let the remaining groups speak first (see the precedence note
            # above). FIRST unconfirmable group wins the named category: only
            # reached when NO group was genuinely red, and one host-level
            # sentinel is as good an explanation as the next.
            if unconfirmable_observation is None:
                unconfirmable_observation = observation

        if unconfirmable_observation is not None:
            return _observe(
                FlakeVerdict.unconfirmable, node_ids,
                call_site=coerced_site, runner=runner,
                reason=_unconfirmable_rerun_reason(unconfirmable_observation),
                now=now,
            )

        policy.log_success(node_ids, worktree)
        return _observe(
            FlakeVerdict.passes_in_isolation, node_ids,
            call_site=coerced_site, runner=runner, now=now,
        )

    except Exception:
        logger.warning(
            '%s: unexpected error — %s',
            policy.log_label, policy.error_log_tail, exc_info=True,
        )
        return _observe(
            FlakeVerdict.fails_in_isolation, tuple(node_ids),
            call_site=coerced_site, runner=runner, now=now,
        )


#: call_site -> per-site calibration for the ONE discriminator. See
#: :class:`_RerunPolicy` for why these differences are kept rather than
#: flattened. ``chronic_marker`` is deliberately absent — task κ owns it, and
#: the discriminator answers `unconfirmable` for it honestly rather than
#: guessing.
_CALL_SITE_POLICY: dict[FlakeCallSite, _RerunPolicy] = {
    FlakeCallSite.merge_gate: _RerunPolicy(
        log_label='confirm_merge_verify_flake_suppressible',
        timeout_secs=_MERGE_FLAKE_CONFIRM_TIMEOUT_SECS,
        refuses_partially_measured_sessions=True,
        unmapped_log_tail='not suppressing',
        error_log_tail='failing closed to red',
        engine=_merge_gate_isolated_rerun,
        log_success=_log_merge_gate_success,
        log_group_not_confirmed=_log_merge_gate_group_not_confirmed,
        fixed_role='merge',
    ),
    FlakeCallSite.main_probe: _RerunPolicy(
        log_label='verify_failure_is_preexisting_on_main confirm gate',
        timeout_secs=_MAIN_PROBE_CONFIRM_TIMEOUT_SECS,
        # See the partially-measured-session precondition block for why this
        # is False here.
        refuses_partially_measured_sessions=False,
        unmapped_log_tail='keeping the preexisting verdict',
        error_log_tail='keeping the preexisting verdict',
        # The BOUNDED _SWEEP_CONFIRM_MAX_ATTEMPTS loop, at max_retries=0 and the
        # probe caller's role; no is_merge_verify.
        engine=_run_isolated_confirm_group_observation,
        log_success=_log_main_probe_success,
        # No per-group line today; the main probe reports only its verdict.
        log_group_not_confirmed=None,
    ),
}


async def confirm_merge_verify_flake_suppressible(
    config: 'OrchestratorConfig',
    failing_result: VerifyResult,
    *,
    worktree: Path,
    module_configs: list[ModuleConfig],
) -> FlakeSuppression:
    """THIN WRAPPER: is *failing_result* a suppressible CPU-starvation flake?

    Holds NO re-run logic of its own. It asks THE discriminator —
    :func:`confirm_isolated_rerun_verdict` with ``call_site='merge_gate'`` —
    and returns its observation UNCHANGED. Everything substantive (the node-id
    -> subproject mapping rules and their ambiguity handling, *module_configs*
    provenance, the SAME-TREE / forced-serial / generous-timeout re-run
    composition, and this site's calibration in ``_CALL_SITE_POLICY``) is
    documented THERE, so it is stated once: two gates asking the same question
    through one implementation cannot drift into two different notions of
    "passes in isolation" (PRD §8.1, INV-5).

    It survives as a function, rather than being inlined into its one caller,
    because it is the merge gate's NAMED entry point — the exact role
    :func:`_main_probe_failure_is_isolated_flake` plays for the probe — and it
    is where ``call_site=FlakeCallSite.merge_gate`` and ``role='merge'`` are
    bound, once.

    ``passes_in_isolation`` means every named failing test demonstrably PASSED
    on a scoped + forced-serial + generous-timeout isolated re-run in the GIVEN
    merge *worktree* at the merge SHA (INV-3: the exact tree being gated; no
    ``git worktree add``/``remove``, no cleanup ``finally``). Single-shot per
    node-id group (PRD §5.1), not the sweep's 2-attempt loop — the merge_gate
    policy's engine.

    The verdict is returned WHOLE (task ε). β mapped every non-suppressing
    verdict onto a shared ``None``, which made the extraction provably
    behaviour-preserving but discarded the observation at exactly the point it
    became knowable: ``fails_in_isolation`` (a REAL red) and ``unconfirmable``
    (we could not tell — a merge gate that ran nothing, ``merge_no_evidence``;
    a co-occurring lint/type failure,
    ``other_leg_failed``; no recoverable node-id from an opaque
    failure; a node-id mapping to no given subproject; an infra-sentinel re-run
    category, which is never trusted as confirmation; a session an xdist worker
    death truncated, ``session_truncated``; a session with a failing leg that
    reached no test verdict, ``leg_without_verdict:<category>``; a
    failing result whose per-leg categories were never recorded,
    ``leg_categories_unrecorded``) are different facts, and
    θ's class-1 health check is an unconfirmable RATE that cannot be computed
    from a ``None``. The caller — ``apply_merge_flake_suppression`` — still
    suppresses on ``passes_in_isolation`` alone, so the GATE's behaviour is
    unchanged; what changes is that the reason now reaches the dispatcher's
    recorder instead of being dropped here.

    Fail CLOSED — never mask a REAL red — and NEVER raise, because the merge
    path (merge_queue.py) has no ``VerifyInfraError`` handler and an uncaught
    raise there stalls the merge queue; the discriminator's INV-1 owns that
    guarantee (an unexpected exception becomes ``fails_in_isolation``, which is
    "merge stays red" rather than "we could not tell").

    Files-not-on-disk (unit-test fakes), and empty *module_configs* under a root
    test_command that is not one pytest run from the root, map nothing ->
    ``unconfirmable``, which suppresses nothing and so keeps existing
    ``LocalRunner.run_merge_verify`` tests byte-identical in outcome.
    """
    return await confirm_isolated_rerun_verdict(
        worktree, config, module_configs, failing_result,
        call_site=FlakeCallSite.merge_gate, role='merge',
    )


# ---------------------------------------------------------------------------
# Main-probe isolated-flake confirm gate (task 3597)
# ---------------------------------------------------------------------------

#: Per-signature repeat counter for the main-probe isolated-flake downgrade
#: (reviewer_comprehensive finding 4, task 3597 amendment pass). The
#: downgraded verdict is deliberately NOT written to ``_PROBE_CACHE`` (a
#: load-flake verdict is a statement about transient host state, not a fact
#: about the main tip — see the call site), so a sustained CPU-starvation
#: storm makes every sibling task that hits the same (main_sha, category,
#: hint) signature repeat the full probe + isolated-rerun cost. Caching the
#: downgrade instead would reintroduce exactly the false-negative risk the
#: no-cache decision exists to avoid, so this dict only makes the repetition
#: OBSERVABLE (loud-over-silent-degradation norm) without changing the
#: caching decision. Grows one entry per distinct downgraded signature for
#: the life of the process — unpruned, mirroring ``_PROBE_CACHE``'s own
#: unbounded-growth precedent (neither is actively pruned; both are small,
#: bounded by the number of distinct signatures ever seen).
_MAIN_PROBE_DOWNGRADE_REPEAT_COUNTS: dict[tuple[str, str, str], int] = {}


async def _main_probe_failure_is_isolated_flake(
    probe_worktree: Path,
    config: 'OrchestratorConfig',
    module_configs: 'list[ModuleConfig]',
    main_result: VerifyResult,
    *,
    role: CallerVerifyRole,
) -> list[str] | None:
    """THIN WRAPPER (confirm gate): did *main_result*'s named failures pass on
    isolated re-run?

    Called by ``verify_failure_is_preexisting_on_main`` immediately before it
    would return ``(True, main_sha)`` — i.e. after the main probe's
    (category, normalised cause_hint) signature has already matched the
    branch's. A CPU-starvation load flake can starve the SAME
    timing-sensitive test on both the task branch and the main probe,
    matching signatures on a main that is actually green (ground truth:
    esc-3514-2 / task 3514 — 12 named failures on an aborted xdist run, all
    passing in isolation, main was not broken).

    Holds NO re-run logic of its own. It asks THE discriminator —
    :func:`confirm_isolated_rerun_verdict` with ``call_site='main_probe'`` —
    inside the ALREADY-OPEN *probe_worktree* pinned at main (INV-3, SAME-TREE:
    no second ``git worktree add``; the caller owns the worktree's lifecycle),
    and maps the returned verdict onto this gate's ``list[str] | None``
    contract. The main_probe entry in ``_CALL_SITE_POLICY`` carries this site's
    calibration — the bounded ``_SWEEP_CONFIRM_MAX_ATTEMPTS`` re-run engine,
    ``_MAIN_PROBE_CONFIRM_TIMEOUT_SECS`` (a constant SEPARATE from the merge
    gate's by design; the two are retuned on different signals), and no
    partially-measured-session refusal. The "another leg is not clean"
    precondition's rationale, the node-id -> subproject
    mapping rules, and the *module_configs* provenance are all documented on
    the discriminator so they are stated ONCE (PRD §8.1, INV-5) — the merge
    gate and this gate can no longer drift into different notions of "passes
    in isolation", because there is one implementation left to drift from.

    Returns:
        ``list[str]`` — on ``passes_in_isolation`` ONLY: every named failing
        test on THIS main tip demonstrably PASSED on isolated re-run. The
        caller MAY downgrade its verdict to ``(False, '')``, which is
        ``verify_failure_is_preexisting_on_main``'s own documented fail-safe
        return.

        ``None`` — EVERY other verdict, i.e. every fail-safe path; the caller
        keeps today's ``(True, main_sha)`` verdict unchanged. Covers
        ``fails_in_isolation`` (the re-run still failed or timed out) and every
        flavour of ``unconfirmable``: a co-occurring lint/type break on main
        (``other_leg_failed``), no recoverable node-id in
        ``main_result.test_output`` (an opaque/lint/type-only failure), a
        node-id that maps to no discovered subproject (nor, with *module_configs*
        empty, to the root fallback), and an infra-sentinel re-run category
        (``INFRA_TRANSIENT_CATEGORIES`` — never trusted as confirmation) after
        ``_SWEEP_CONFIRM_MAX_ATTEMPTS`` attempts. Any unexpected exception
        becomes ``fails_in_isolation`` inside the discriminator (INV-1: it
        never raises) and lands here as ``None`` too.

    ONE-WAY RATCHET: this gate can only downgrade a verdict that an isolated
    re-run has POSITIVELY shown green. Every degraded path preserves today's
    verdict, so nothing about a genuinely red main changes. The finer
    ``unconfirmable`` distinction the discriminator now returns is deliberately
    NOT surfaced here — widening this return type is task δ's work.

    *module_configs* SOURCE (reviewer_comprehensive finding 5): this is the
    CALLER's snapshot — discovered on the task branch's worktree by
    ``verify_failure_is_preexisting_on_main``'s own caller — reused as-is
    rather than re-discovered on *probe_worktree*, unlike
    ``confirm_main_tip_failure_is_real`` (which re-runs
    ``_discover_module_configs`` against its own fresh probe tree). This is
    consistent with, not a new departure from,
    ``verify_failure_is_preexisting_on_main``'s own PRE-EXISTING behaviour:
    it already runs ``run_scoped_verification(tmp_path, config,
    module_configs, ...)`` — the same branch-side *module_configs* — against
    this same main-pinned *probe_worktree* to produce *main_result* in the
    first place, so reusing it again here for node-id mapping introduces no
    tree/config mismatch beyond what that earlier call already accepts. A
    task that renames/adds a subproject or changes a ``test_command``
    between branch and main degrades fail-safe, not silently wrong: a stale
    prefix yields either ``unconfirmable`` (no recoverable node-id, or an
    unmapped one) or a scoped command that errors / still-fails on the probe
    tree — every one of those keeps today's verdict rather than producing a
    wrong downgrade.
    """
    suppression = await confirm_isolated_rerun_verdict(
        probe_worktree, config, module_configs, main_result,
        call_site=FlakeCallSite.main_probe, role=role,
    )
    if suppression.verdict is FlakeVerdict.passes_in_isolation:
        return list(suppression.test_ids)
    return None


def _merge_flake_suppressed_pass(
    failing_result: VerifyResult, node_ids: list[str],
) -> VerifyResult:
    """Turn a confirmed-flake *failing_result* into a PASSED VerifyResult.

    Reuses ``dataclasses.replace`` so the original log paths / plan / duration
    are preserved (the durable evidence of the suppressed red survives),
    flipping only ``passed``/``timed_out``/``category``/``summary``. The
    ``merge_flake_suppressed`` category lets the merge proceed into the unscoped
    typecheck gate (``LocalRunner.run_merge_verify`` falls through on a passed
    scoped result) while staying greppable in logs/archives.
    """
    joined = ', '.join(node_ids)
    return replace(
        failing_result,
        passed=True,
        timed_out=False,
        category='merge_flake_suppressed',
        summary=f'merge-verify flake suppressed (isolated re-run passed): {joined}',
    )


def _emit_trivial_pass_escalated(
    event_store: 'EventStore | None',
    task_id: str | None,
    *,
    reason: str,
    resolution: str,
) -> None:
    """Emit the INV-1 structured escalation fact (task 2883). None-safe.

    Emitted by :func:`run_scoped_verification` when the merge gate (role='merge'
    AND is_merge_verify) escalates a would-be trivial pass to the full gate
    (``resolution='full_gate'``) or FAILs loud (``resolution='loud_fail'``).
    ``reason`` ∈ {no_source_files, empty_existing_files, empty_command_set}.

    ``EventType`` is imported lazily to avoid any import-order coupling on this
    central module (mirrors ``flake_recorder._emit_merge_flake_suppressed``,
    which task ε moved out of this module onto the dispatcher).  The remote
    in-worktree LocalRunner leaves *event_store* None (it cannot reach the
    dispatching store), so only the dispatch-side event is local — the
    correctness fix still applies remotely.
    """
    if event_store is None:
        return
    from orchestrator.event_store import EventType  # lazy, avoid cycle

    event_store.emit(
        EventType.trivial_pass_escalated,
        task_id=task_id,
        role='merge',
        data={
            'reason': reason,
            'resolution': resolution,
            'measured_at': datetime.now(UTC).isoformat(),
        },
    )


async def apply_merge_flake_suppression(
    failing_result: VerifyResult,
    *,
    worktree: Path,
    config: 'OrchestratorConfig',
    module_configs: list[ModuleConfig],
    _confirm=confirm_merge_verify_flake_suppressible,
) -> VerifyResult:
    """Merge-verify result handler: OBSERVE a red, ATTACH the observation.

    THE hook ``LocalRunner.run_merge_verify`` calls on its ``not scoped.passed``
    branch (PRD task α). Runs the pure gate *_confirm* and returns a
    ``VerifyResult`` carrying its ``FlakeSuppression`` on BOTH branches: a
    PASSED result (category ``merge_flake_suppressed``) on
    ``passes_in_isolation``, so the merge proceeds into the unscoped typecheck
    gate; otherwise *failing_result* with the observation attached (merge stays
    red).

    IT PERFORMS NO SIDE-EFFECT (task ε). The ``merge_flake_suppressed`` emit and
    the INV-4 storm-streak bump used to happen HERE, inline, and that was the
    defect: this function runs wherever the WORKTREE is, and on the remote path
    that host has no event store and its own module-global streak counter — so
    the fact was dropped and the storm detector silently disarmed exactly where
    load is highest. Both now happen on the DISPATCHER, in
    ``flake_recorder.record_merge_flake_suppression``, driven off the attached
    observation. Keeping ``event_store``/``escalation_queue``/``merge_sha``/
    ``task_id`` OUT of this signature is what makes that structural.

    §5.5 — record the OBSERVATION, not the remedy: the observation is attached
    on the non-suppressed branch too, so a ``fails_in_isolation`` or
    ``unconfirmable`` verdict still reaches the ledger. Only
    ``passes_in_isolation`` changes the VERDICT.

    Shaping the suppressed pass stays here rather than moving to the recorder:
    that is the GATE's judgement about the merge, not a record of anything.

    Never raises: the pure gate is itself fail-closed and non-raising, and the
    ``_is_attachable`` guard below covers BOTH branches' ``replace`` calls — an
    uncaught raise here would stall the merge queue (merge_queue.py has no
    VerifyInfraError handler). *_confirm* is injectable for testing.
    """
    suppression = await _confirm(
        config, failing_result, worktree=worktree, module_configs=module_configs,
    )
    # ONE guard, checked before either branch, because BOTH of them reach
    # `dataclasses.replace` — the suppressed branch via `_merge_flake_suppressed_pass`
    # and the non-suppressed branch directly.  Guarding only the second (as this
    # originally did) left the never-raise claim above half-true: the exact
    # non-dataclass input it defended against still raised `TypeError` one branch over.
    if not _is_attachable(failing_result):
        logger.warning(
            'apply_merge_flake_suppression: cannot attach a %s observation to a '
            '%s (not a VerifyResult dataclass); returning the verdict unchanged',
            getattr(suppression.verdict, 'value', suppression.verdict),
            type(failing_result).__name__,
        )
        return failing_result
    if suppression.verdict is FlakeVerdict.passes_in_isolation:
        return replace(
            _merge_flake_suppressed_pass(failing_result, list(suppression.test_ids)),
            flake_suppression=suppression,
        )
    return replace(failing_result, flake_suppression=suppression)


def _is_attachable(result: object) -> bool:
    """True iff *result* is a dataclass INSTANCE, so ``dataclasses.replace`` is safe.

    ``replace`` raises ``TypeError`` on anything else (including a dataclass CLASS,
    hence the ``isinstance(..., type)`` arm).  Degrading instead of raising is the
    point: the caller is holding a real verdict, and the only thing being added is a
    record of WHY.  Raising would convert a legible 'Verification failed' outcome into
    an opaque 'Merge worker error: replace() should be called on dataclass instances'
    — trading the caller's verdict for a bookkeeping crash, and violating
    ``apply_merge_flake_suppression``'s never-raise contract (merge_queue.py has no
    VerifyInfraError handler).

    Same discipline as ``VerifyRunnerPool.dispatch``'s guard on the runner re-stamp:
    an observation is evidence ABOUT a verdict and must never be able to destroy the
    verdict it describes.
    """
    return is_dataclass(result) and not isinstance(result, type)
