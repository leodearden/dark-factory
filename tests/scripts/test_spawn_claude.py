"""Tests for skills/spawn/spawn-claude.sh exit-code contract.

Headless: no real display needed.  A fake ``claude`` binary on PATH provides
parametrisable exit codes, and fake terminal binaries route to specific dispatch
branches by name (the script dispatches on the first word of $CLAUDE_TERMINAL_CMD).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

# orchestrator/src goes FIRST, ahead of any editable install pointing at a
# different checkout, so `orchestrator.session_registry` is the module
# spawn-claude.sh itself invokes by absolute path (task 2285). The repo root
# and orchestrator/tests/cross_suite_helpers (the t3-lane section's fake T3
# server) are APPENDED, never inserted: see the root conftest.py. Bare
# module-level calls, because ruff exempts exactly that shape from E402.
sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "orchestrator" / "src"))
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "orchestrator" / "tests" / "cross_suite_helpers"))

from _fake_t3_server import (
    DEAD_ORIGIN,
    ENVIRONMENT_ID,
    FakeT3Server,
    RecordedRequest,
    ToolFailure,
    ToolSuccess,
    replies_in_turn,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

# `_load_scaled_grace` lives in df_pytest_isolation (task 4890 promoted it out
# of this file so scripts/tests/ could reach it); aliased back to the local
# name every call site below already uses. See the task-2733 section comment
# further down for the history and the reason it is load-scaled at all.
from df_pytest_isolation import (
    load_scaled_grace as _load_scaled_grace,
)
from orchestrator import (
    session_hooks,  # pyright: ignore[reportAttributeAccessIssue]
    session_reaper,
    session_records,
    session_registry,  # pyright: ignore[reportAttributeAccessIssue]
    spawn_effort,
)

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

REPO_ROOT = pathlib.Path(__file__).parents[2]
SPAWN_SCRIPT = REPO_ROOT / "skills" / "spawn" / "spawn-claude.sh"
_ORCH_SRC = REPO_ROOT / "orchestrator" / "src"

# Branch routing: the script dispatches on the first word of $CLAUDE_TERMINAL_CMD.
FOREGROUND_NAMES = ["gnome-terminal", "xterm", "kitty"]
DETACHING_NAMES = ["konsole", "custom-term"]  # konsole branch + custom *) branch
ALL_NAMES = FOREGROUND_NAMES + DETACHING_NAMES

# ---------------------------------------------------------------------------
# Fake terminal scripts
# ---------------------------------------------------------------------------

# Universal FOREGROUND fake terminal: finds the first 'bash' token in argv and
# exec's from there.  Works for every emulator branch's argv shape:
#   gnome-terminal --wait [--title=T] -- bash -c "$inner"
#   xterm [-T title]  -e bash -c "$inner"
#   kitty [--title T] bash -c "$inner"
#   konsole [-p ...]  -e bash -c "$inner"
#   custom-term       -- bash -c "$inner"   (via eval in the *) branch)
_FOREGROUND_TERM_SCRIPT = textwrap.dedent("""\
    #!/usr/bin/env bash
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "bash" ]]; then
        exec "$@"
      fi
      shift
    done
    exit 1
""")

# Detaching fake terminal: runs the payload in a new session (setsid), records
# the session-leader pid to a file, then exits 0 (konsole-like).  The test
# sends SIGHUP to the leader's pgid to simulate window-close.
#
# Real terminal emulators (konsole, gnome-terminal, xterm, kitty, macOS
# Terminal) reset child signal dispositions to SIG_DFL before launching the
# child shell.  This fake terminal must do the same: `env --default-signal=HUP,TERM`
# un-ignores HUP and TERM across the exec boundary so the payload bash's
# `trap 'exit 129' HUP` (and `trap 'exit 143' TERM`) can actually install and
# fire.  Without this reset, an inherited SIGHUP=SIG_IGN (from a detached CI
# harness or a preexec_fn in tests) silently makes the trap a POSIX no-op —
# a non-interactive bash cannot trap a signal that was SIG_IGN on entry.
_DETACHING_TERM_TEMPLATE = textwrap.dedent("""\
    #!/usr/bin/env bash
    # Find 'bash' in argv, then run that payload as a detached session leader.
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "bash" ]]; then
        break
      fi
      shift
    done
    # $@ is now: bash -c "$inner"
    # Run it in a new session so it gets its own pgid.
    # env --default-signal=HUP,TERM resets those dispositions to SIG_DFL,
    # mirroring what a real terminal emulator does for its child shell.
    setsid env --default-signal=HUP,TERM "$@" &
    leader_pid=$!
    # Publish the leader pid IMMEDIATELY — the readiness marker written by the
    # fake claude binary (which spawn-claude.sh invokes only AFTER arming the
    # EXIT/HUP/TERM traps) is the synchronization gate for SIGHUP delivery.
    # A blind pre-publish sleep is a timing-fragile substitute and is
    # load-sensitive under full-suite xdist contention (task-1925).
    echo "$leader_pid" > {pidfile}
    exit 0
""")

# Stress-variant detaching terminal: injects a trap-install delay INSIDE the
# payload (before $inner runs) to expose timing-fragile synchronization.
# Publishes the leader pid IMMEDIATELY — no blind sleep — so the readiness
# marker (written by the fake claude once spawn-claude.sh's traps are armed)
# is the only valid synchronization gate for SIGHUP delivery.
#
# {delay}   — float seconds injected before $inner (e.g. 1.0)
# {pidfile} — path where the leader pid is written
_STRESS_DETACHING_TERM_TEMPLATE = textwrap.dedent("""\
    #!/usr/bin/env bash
    # Stress variant: inject a trap-install delay before the payload runs.
    # Simulates slow bash startup to expose timing-fragile synchronization.
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "bash" ]]; then
        break
      fi
      shift
    done
    # $1=bash  $2=-c  $3=<inner script>
    inner="$3"
    # Prepend delay BEFORE inner runs (before traps are armed in the payload).
    setsid env --default-signal=HUP,TERM bash -c "sleep {delay}; $inner" &
    leader_pid=$!
    # Publish pid IMMEDIATELY — the readiness marker (written by the fake
    # claude binary once spawn-claude.sh has armed the EXIT/HUP/TERM traps)
    # is the synchronization gate, not a blind sleep.
    echo "$leader_pid" > {pidfile}
    exit 0
""")

# Sentinel-planting DETACHING terminal (task 5137, esc-4389-4).
#
# WHY THIS EXISTS. spawn-claude.sh's payload publishes claude's exit code by
# writing it into a `$TMPDIR/spawn-claude-XXXXXX.done` sentinel, and finish()
# reads that file to decide both the script's own exit status and the
# `--code` it hands session_registry. Every readiness gate around it,
# however, tests only `[ -f "$sentinel" ]`. Existence is the WRONG readiness
# signal for a file whose CONTENT is about to be parsed: `>` creates and
# truncates before the write lands, so a reader can observe the sentinel
# existing and ZERO-LENGTH and read back the empty string. This is the exact
# create-then-write defect class already fixed on the Python side of this
# very file -- see _wait_for_path(require_nonempty=...) below (task 4776),
# whose docstring states the general principle; task 5137 applies it to the
# shell side. It is a DIFFERENT defect from task 1643 (sentinel never
# written at all), where the file's absence is unambiguous.
#
# Racing a real payload to catch that window would produce a test that is
# itself flaky and can never go reliably RED. This terminal instead makes
# the state under test a PRECONDITION: it plants the zero-length sentinel
# itself and exits 0 WITHOUT ever running the payload, so "sentinel exists,
# content not yet settled" is deterministic in both directions. The
# exit-0-without-payload idiom is lifted from
# test_failed_to_start_detected_on_detached_exit0, which uses it to drive
# the same resolve_detached launch_rc==0 branch.
#
# The sentinel path is recovered from the payload text rather than guessed,
# because spawn-claude.sh picks it with `mktemp -u` and never tells the
# caller. MEASURED: the regex below yields the same path against BOTH the
# pre-fix payload (`> /tmp/x.done`) and the post-fix atomic-publish payload
# (`> /tmp/x.done.tmp && mv -f ...`), because the match stops at `.done` --
# so this helper is stable across the writer change and needs no rework.
#
# {delayed_write} -- one of three: a no-op (the sentinel never settles), a
#                    SYNCHRONOUS write before the launcher exits (delay=0 --
#                    used to plant non-numeric content deterministically),
#                    or a backgrounded `( sleep N; printf C > "$s" )` that
#                    publishes a real code late, the faithful reproduction of
#                    the production race.
_SENTINEL_PLANTING_TERM_TEMPLATE = textwrap.dedent("""\
    #!/usr/bin/env bash
    # Find 'bash' in argv so $3 is the payload, whatever the branch's argv shape.
    while [[ $# -gt 0 ]]; do
      if [[ "$1" == "bash" ]]; then
        break
      fi
      shift
    done
    # $1=bash  $2=-c  $3=<inner payload>
    s=$(grep -oE '[^ ]*spawn-claude-[A-Za-z0-9]+\\.done' <<<"$3" | head -1)
    if [[ -z "$s" ]]; then
      echo "sentinel-planting terminal: no sentinel path in payload" >&2
      exit 1
    fi
    # Create it ZERO-LENGTH: exactly what `>` leaves behind between the
    # open()-truncate and the write that has not landed yet.
    : > "$s"
    {delayed_write}
    # Exit 0 WITHOUT running the payload: the launcher reports success, so
    # resolve_detached takes its launch_rc==0 branch -> await_sentinel
    # returns immediately (the file exists) -> finish().
    exit 0
""")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bin_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    return d


def _write_fake_claude(bin_dir: pathlib.Path, exit_code: int) -> None:
    p = bin_dir / "claude"
    p.write_text(f"#!/usr/bin/env bash\nexit {exit_code}\n")
    p.chmod(0o755)


def _write_fake_claude_with_readiness(
    bin_dir: pathlib.Path, readyfile: pathlib.Path
) -> None:
    """Write a fake ``claude`` that signals readiness then sleeps indefinitely.

    spawn-claude.sh's $inner arms EXIT, HUP, and TERM traps BEFORE invoking
    ``claude``, so the moment this binary writes *readyfile* the HUP trap is
    guaranteed to be installed in the enclosing bash process.  This makes
    SIGHUP-after-readiness-gate deterministic regardless of load.
    """
    p = bin_dir / "claude"
    p.write_text(
        f"#!/usr/bin/env bash\n"
        f"echo ready > {readyfile!s}\n"
        f"exec sleep 300\n"
    )
    p.chmod(0o755)


def _write_fake_claude_writing_result(bin_dir: pathlib.Path) -> None:
    """Write a fake ``claude`` that writes an outcome-header result file to
    ``$CLAUDE_SPAWN_RESULT_FILE`` (falling back to /dev/null when unset —
    the pre-T5 / fail-soft shape), then exits 0.
    """
    p = bin_dir / "claude"
    p.write_text(
        "#!/usr/bin/env bash\n"
        "cat > \"${CLAUDE_SPAWN_RESULT_FILE:-/dev/null}\" <<'EOF'\n"
        "---\n"
        "outcome: done\n"
        "changed: none\n"
        "action_needed: none\n"
        "---\n"
        "Test prose.\n"
        "EOF\n"
        "exit 0\n"
    )
    p.chmod(0o755)


def _write_fake_claude_capturing_prompt(
    bin_dir: pathlib.Path, capture_file: pathlib.Path
) -> None:
    """Write a fake ``claude`` that captures its prompt argument (``$1``) to
    *capture_file*, then exits 0.

    With ``skip_perms="false"`` (the default baked into ``_run_spawn``),
    ``$flags`` is empty, so ``$1`` is exactly the prompt string
    spawn-claude.sh assembled into ``$inner`` -- letting a test inspect
    whatever transformation (e.g. a result-handback trailer) the script
    applied before invoking claude.
    """
    p = bin_dir / "claude"
    p.write_text(
        f"#!/usr/bin/env bash\n"
        f'printf %s "$1" > {capture_file!s}\n'
        f"exit 0\n"
    )
    p.chmod(0o755)


def _write_fake_claude_capturing_prompt_and_writing_result(
    bin_dir: pathlib.Path, capture_file: pathlib.Path
) -> None:
    """Write a fake ``claude`` that captures its prompt argument (``$1``) to
    *capture_file* AND writes an outcome-header result file to
    ``$CLAUDE_SPAWN_RESULT_FILE`` (falling back to /dev/null when unset),
    then exits 0.

    Combines ``_write_fake_claude_capturing_prompt`` and
    ``_write_fake_claude_writing_result`` so a single spawn can lock BOTH
    halves of the result-handback protocol at once: whether a trailer was
    appended to the prompt, and whether anything landed in a result.md.
    """
    p = bin_dir / "claude"
    p.write_text(
        f"#!/usr/bin/env bash\n"
        f'printf %s "$1" > {capture_file!s}\n'
        "cat > \"${CLAUDE_SPAWN_RESULT_FILE:-/dev/null}\" <<'EOF'\n"
        "---\n"
        "outcome: done\n"
        "changed: none\n"
        "action_needed: none\n"
        "---\n"
        "Test prose.\n"
        "EOF\n"
        "exit 0\n"
    )
    p.chmod(0o755)


def _wait_for_path(
    path: pathlib.Path, timeout: float, *, require_nonempty: bool = False
) -> None:
    """Poll until *path* exists, raising ``AssertionError`` on timeout.

    Low-level primitive only -- direct callers should prefer
    _wait_for_path_scaled (below) for a load-adaptive budget instead of a
    fixed timeout; this function remains only as its poll implementation.

    require_nonempty=True additionally waits for the file's size to be
    nonzero before returning (task 4776). Existence alone is the wrong
    readiness signal for a file whose CONTENT the caller is about to parse:
    a writer that creates-then-writes (e.g. a terminal publishing a pidfile
    via separate open() and write() calls) can be observed by the poll loop
    in the gap between the two, and `while not path.exists()` returns right
    then -- handing the caller an existing-but-empty file. Default False
    preserves exists-only semantics for marker files whose content is never
    parsed (e.g. a readyfile checked only for presence).
    """
    deadline = time.monotonic() + timeout

    def _ready() -> bool:
        if not path.exists():
            return False
        if require_nonempty:
            try:
                return path.stat().st_size > 0
            except OSError:
                # Vanished between exists() and stat() (e.g. a concurrent
                # rewrite) -- not ready yet, keep polling.
                return False
        return True

    while not _ready():
        if time.monotonic() >= deadline:
            what = "become non-empty" if require_nonempty else "appear"
            raise AssertionError(
                f"Timed out after {timeout}s waiting for {path} to {what}"
            )
        time.sleep(0.05)


# _READINESS_WAIT_CAP_SECS: measured, not guessed -- on this host (nproc 32,
# /proc/loadavg 100.32 => load-per-core 3.14), whole-test wall for every
# _wait_for_path-gated test was <= 3.15s (konsole 2.46s, custom-term 1.72s,
# sibling lanes 0.94-1.16s), and whole-test wall upper-bounds any single gate
# inside it -- so a 30s ceiling is ~12x the worst observed gate.
#
# Deliberately NOT raised to 60 the way _NOT_FLAGGED_GRACE_BASE_SECS (below)
# uses cap_secs=60: a started-grace is an upper bound the watchdog polls to
# and the happy path never pays (see the comment above
# _NOT_FLAGGED_GRACE_BASE_SECS), whereas a readiness-wait cap IS paid in full
# on the failure path, so it stays tight rather than inheriting that raise.
#
# Headroom against the real per-test ceiling: `pytest --collect-only` reports
# configfile: pyproject.toml (the repo root, which sets no `timeout`); the
# value that actually governs this file is the --timeout=300 passed by
# scripts/orchestrator.yaml:17. Worst case in the busiest rewired test
# (test_window_close_129_robust_to_delayed_trap_install, whose readyfile
# gate overrides cap_secs to 60 -- see _wait_for_path_scaled) is
# 30 (pidfile) + 60 + 1.0 DELAY (readyfile) + 30 (proc.wait) = 121s,
# comfortably inside 300s.
_READINESS_WAIT_CAP_SECS = 30


def _wait_for_path_scaled(
    path: pathlib.Path,
    base_secs: int,
    *,
    extra_secs: float = 0.0,
    cap_secs: int = _READINESS_WAIT_CAP_SECS,
    require_nonempty: bool = False,
) -> float:
    """Wait for *path* with a load-scaled budget, and return the budget used.

    A fixed _wait_for_path timeout races a host-load-dependent subprocess
    startup chain -- observed once as
    test_window_close_yields_129_not_hang[konsole] failing at
    _wait_for_path(pidfile, timeout=5.0) during task 3451's step-7
    full-suite verify, passing in isolation and on immediate rerun.

    Returning the budget makes the policy assertable on an already-existing
    path with zero sleeping -- the direct analogue of _set_started_grace
    returning the int it wrote into env (see below), and the reason no
    forbidden source-grepping meta-test is needed to pin the fix.

    Floored at base_secs: an idle host (load-per-core <= 1) returns
    base_secs unchanged, so every rewired call site stays byte-identical to
    its old fixed pin on an unloaded host.

    extra_secs exists for gates that sit behind a DELIBERATELY INJECTED,
    wall-clock-fixed sleep (today only
    test_window_close_129_robust_to_delayed_trap_install's DELAY = 1.0,
    injected by _STRESS_DETACHING_TERM_TEMPLATE before $inner runs). Such a
    sleep does not stretch with host load, so it is added UNSCALED and is
    NOT subject to cap_secs -- only the load-dependent startup chain around
    it is scaled.

    cap_secs overrides _READINESS_WAIT_CAP_SECS for a call site whose
    pre-existing budget already exceeded it -- mirroring
    _NOT_FLAGGED_GRACE_BASE_SECS's own cap raise (30 -> 60) below. Today
    only test_window_close_129_robust_to_delayed_trap_install's readyfile
    gate needs this: its old inline form summed two INDEPENDENTLY-capped
    _load_scaled_grace(5) halves (up to 2*30=60s under load), so collapsing
    it onto the default single 30s cap would nearly halve its loaded-host
    protection.

    require_nonempty is forwarded to _wait_for_path unchanged (task 4776):
    it does not affect the computed budget, only the readiness predicate
    used while spending it. See _wait_for_path's docstring.
    """
    budget = _load_scaled_grace(base_secs, cap_secs=cap_secs) + extra_secs
    _wait_for_path(path, timeout=budget, require_nonempty=require_nonempty)
    return budget


def _write_foreground_terminal(bin_dir: pathlib.Path, name: str) -> None:
    p = bin_dir / name
    p.write_text(_FOREGROUND_TERM_SCRIPT)
    p.chmod(0o755)


def _write_detaching_terminal(
    bin_dir: pathlib.Path, name: str, pidfile: pathlib.Path
) -> None:
    script = _DETACHING_TERM_TEMPLATE.format(pidfile=str(pidfile))
    p = bin_dir / name
    p.write_text(script)
    p.chmod(0o755)


def _write_sentinel_planting_terminal(
    bin_dir: pathlib.Path,
    name: str,
    *,
    delay: float | None = None,
    code: int | str | None = None,
) -> None:
    """Write a fake detaching terminal that plants a ZERO-LENGTH sentinel.

    Same shape as _write_detaching_terminal: format the module-level
    template, write it into *bin_dir*, chmod it executable.

    delay=None (the default) -- the sentinel is created empty and NEVER
    settles, so finish() must fall back to its documented "no usable exit
    code recovered" verdict rather than propagating the empty string.

    delay>0 with *code* -- create the sentinel empty, then publish *code*
    into it *delay* seconds later from a backgrounded subshell. This is the
    faithful reproduction of the production race (esc-4389-4): the real
    session's exit code IS on its way, and a reader that gives up on the
    first empty read destroys it.

    delay=0 with *code* -- publish *code* SYNCHRONOUSLY, before the launcher
    returns, so the content is already in place the first time finish() reads
    it. That is what makes a NON-NUMERIC *code* (which `_sentinel_settled`
    must reject through its `*[!0-9]*` arm, not its `''` arm) deterministic:
    a backgrounded writer would race finish()'s first poll and the test could
    pass by reading the file while still empty, leaving the arm it exists to
    cover untested. *code* is typed `int | str` for exactly that case and is
    shell-quoted, so a garbage payload cannot inject shell syntax.

    All three modes exist because existence is the wrong readiness gate for a
    parsed file -- the same reasoning _wait_for_path(require_nonempty=...)
    records for the Python side of this suite (task 4776).
    """
    if (delay is None) != (code is None):
        raise AssertionError("delay and code must be given together, or neither")
    if delay is None:
        delayed_write = ": # no delayed write -- the sentinel never settles"
    elif delay == 0:
        delayed_write = f"printf '%s\\n' {shlex.quote(str(code))} > \"$s\""
    else:
        # Fully detached from this shell's stdio so the launcher can exit 0
        # immediately; spawn-claude.sh's own `wait $!` must not block on it.
        delayed_write = (
            f"( sleep {delay}; printf '%s\\n' {shlex.quote(str(code))} > \"$s\" ) "
            "</dev/null >/dev/null 2>&1 &"
        )
    script = _SENTINEL_PLANTING_TERM_TEMPLATE.format(delayed_write=delayed_write)
    p = bin_dir / name
    p.write_text(script)
    p.chmod(0o755)


def _hermetic_environ() -> dict[str, str]:
    """Return a copy of the process environment with every known ambient
    leak scrubbed -- the shared base for every env-construction site in
    this file.
    """
    env = dict(os.environ)
    env.pop("ESCALATION_TERMINAL_CMD", None)
    # The host's ~/.claude/settings.json env block (belt-and-braces layer of
    # the transcript-persistence fix) injects this into every Bash subprocess
    # -- including this pytest run. Drop it so the persistence-export tests
    # assert spawn-claude.sh's OWN unconditional export, not an ambient leak.
    env.pop("CLAUDE_CODE_FORCE_SESSION_PERSISTENCE", None)
    # skills/spawn/spawn-claude.sh exports CLAUDE_SPAWN_SESSION_ID/PARENT_ID/
    # WM_TITLE/RESULT_FILE into every session it launches (orchestrator adds
    # ROLE/PROJECT/TASK_ID on top), so a suite run from INSIDE a spawned
    # session -- e.g. an L2 escalation-watcher /unblock session running this
    # suite before submitting a merge -- inherits them, while the merge
    # worker's clean systemd unit never does, hiding the leak from CI.
    # Prefix-generic by design (3rd point-fix of this class; the set keeps
    # growing) -- sibling mechanism for the orchestrator suite:
    # orchestrator/tests/_session_hook_fixtures.py::isolate_hook_env
    # (task 2643).
    for key in [k for k in env if k.startswith("CLAUDE_SPAWN_")]:
        env.pop(key, None)
    # A runner inside a T3 Code thread would otherwise auto-select the t3
    # lane for every spawn whose CLAUDE_SPAWN_BACKEND is unset.
    env["T3CODE_HOME"] = "/nonexistent/t3code-home"
    return env


def _base_env(bin_dir: pathlib.Path, terminal_name: str) -> dict[str, str]:
    env = _hermetic_environ()
    env["PATH"] = str(bin_dir) + ":" + env.get("PATH", "")
    env["CLAUDE_TERMINAL_CMD"] = terminal_name
    # Keep the genuine-launcher-failure grace short so tests don't hang.
    env["SPAWN_LAUNCH_GRACE_SECS"] = "2"
    # Isolate the session-registry writes spawn-claude.sh now performs
    # (task 2285) to a tmp dir sibling of bin_dir, so this suite never reads
    # or writes the real ~/.claude/fleet tree.
    env["CLAUDE_FLEET_ROOT"] = str(bin_dir.parent / "fleet")
    # Isolate the started-watchdog's transcript-appearance probe (task 2286,
    # Attention Rail T4) to a fresh, empty tmp dir sibling of bin_dir, so the
    # watchdog never scans (or finds stray evidence in) the real
    # ~/.claude/projects tree.
    env["CLAUDE_PROJECTS_DIR"] = str(bin_dir.parent / "projects")
    return env


def _sentinel_test_env(
    bin_dir: pathlib.Path, terminal_name: str, tmp_path: pathlib.Path
) -> dict[str, str]:
    """_base_env plus a test-owned TMPDIR, for the sentinel-content tests.

    spawn-claude.sh picks its sentinel with `mktemp -u -t
    spawn-claude-XXXXXX.done`, which honours $TMPDIR. Overriding it keeps
    every sentinel (and the spawn_ref / fts_marker written beside it) inside
    the test's own tree instead of the host's real /tmp, which matters twice
    here: these tests deliberately drive paths that leave a sentinel behind,
    and the atomic-publish test asserts that no `*.done.tmp` REMAINS
    afterwards -- an assertion that would be meaningless, and could be
    poisoned by an unrelated concurrent spawn, against a shared /tmp.

    The directory is a plain lowercase-and-hyphen name under *tmp_path* so
    the resulting sentinel path contains nothing `printf %q` would quote --
    the payload string is what the planting terminal greps for the path.
    """
    env = _base_env(bin_dir, terminal_name)
    spawn_tmp = tmp_path / "spawntmp"
    spawn_tmp.mkdir(exist_ok=True)
    env["TMPDIR"] = str(spawn_tmp)
    return env


# _SPAWN_RUN_CAP_SECS: derived, not tuned. Worst-case single-test
# composition on this channel is one _run_spawn/proc.wait budget plus at
# most one _wait_for_path_scaled readiness gate (verified across every
# _run_spawn call site that is followed by a _wait_for_path_scaled call:
# _run_sibling_capture_spawn, test_sibling_mode_is_fire_and_forget, and
# test_sibling_mode_foreground_emulator_is_fire_and_forget -- named by
# function rather than line number, since line numbers rot as the file
# shifts), so 120 + _READINESS_WAIT_CAP_SECS (30) = 150s, 2x headroom
# inside the governing --timeout=300 (scripts/orchestrator.yaml's
# test_command key -- the repo-root pyproject.toml sets no timeout and
# shared/pyproject.toml's timeout=60 does not govern this file). Measured
# happy path for the flaking test: 1.36-2.19s per param (n=6) at
# load-per-core 2.2, so 120 is ~55x.
#
# Deliberately LARGER than _READINESS_WAIT_CAP_SECS (30): a readiness-wait
# cap is paid in full on the failure path, whereas a subprocess wall-clock
# bound is paid only when the child genuinely hangs -- the happy path
# returns the instant the child exits. At the load-per-core 6.6 task 3451
# documented for this host, base 30 scales to ceil(30*6.6)=198, so a cap of
# 30 or 60 would discard most of the headroom this change exists to buy.
_SPAWN_RUN_CAP_SECS = 120


def _spawn_run_budget(base_secs: int) -> int:
    """Load-scale a whole-invocation must-not-hang bound, floored and capped.

    This is a must-not-hang guard, NOT a latency SLA -- every _run_spawn
    caller's real contract is an exit code, not a wall-clock duration.

    Returns the budget so the policy is assertable with zero sleeping,
    which is why no source-grepping meta-test is needed to pin the fix
    (same rationale as _wait_for_path_scaled above and _set_started_grace
    below).

    Delegates entirely to _load_scaled_grace, which floors at base_secs: an
    idle host is byte-identical to the pre-existing fixed pins at every
    _run_spawn call site, so this change can only lengthen a budget under
    contention, never shorten one.
    """
    return _load_scaled_grace(base_secs, cap_secs=_SPAWN_RUN_CAP_SECS)


def _run_spawn(
    env: dict[str, str],
    cwd: pathlib.Path,
    *,
    timeout: int = 30,
    title: str = "",
    scale_timeout: bool = True,
    prompt_args: tuple[str, ...] = ("test prompt",),
) -> subprocess.CompletedProcess[bytes]:
    """Invoke spawn-claude.sh and return its completed process.

    `timeout` is a load-scaled BASE, not a fixed ceiling: it is a
    must-not-hang guard, not a latency SLA -- every caller's real contract
    is an exit code, not a wall-clock duration. Routed through
    _spawn_run_budget by default, whose _load_scaled_grace floor makes an
    idle host byte-identical to today's fixed pins at all ~25 call sites,
    so this can only lengthen the bound under contention, never shorten
    one.

    `timeout` must be passed as an UNSCALED base. scale_timeout=False is
    the opt-out for a caller that already computed a load-adaptive value
    (e.g. via _set_started_grace or _load_scaled_grace) and adds fixed
    margin on top -- as the "must-not-be-flagged" family below does
    (grace + sleep + margin). Without it _spawn_run_budget scales an
    already-scaled number a second time, discarding that site's own
    derivation under load instead of honoring it.
    """
    budget = _spawn_run_budget(timeout) if scale_timeout else timeout
    return subprocess.run(
        [str(SPAWN_SCRIPT), str(cwd), "false", title, *prompt_args],
        env=env,
        capture_output=True,
        timeout=budget,
    )


def _run_spawn_without_emulator(
    tmp_path: pathlib.Path, extra_env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[bytes]:
    """Invoke spawn-claude.sh on a PATH holding a fake `claude` plus only
    bash, mktemp, sleep, cat, rm and uname: no terminal emulator, no tmux,
    so every backend fails its availability guard with exit 126.

    python3 is deliberately absent too, which makes the session-registry
    `launching` write no-op, so no CLAUDE_FLEET_ROOT isolation is needed.

    The env is built from _hermetic_environ() at call time, so a test's
    monkeypatched os.environ is honoured -- and scrubbed -- here.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)

    sys_bin = tmp_path / "sys_bin"
    sys_bin.mkdir()
    for util in ["bash", "mktemp", "sleep", "cat", "rm", "uname"]:
        src = shutil.which(util)
        if src:
            (sys_bin / util).symlink_to(src)

    env = _hermetic_environ()
    env["PATH"] = f"{bin_dir}:{sys_bin}"
    env.pop("CLAUDE_TERMINAL_CMD", None)
    env.update(extra_env or {})
    return _run_spawn(env, tmp_path)


# ===========================================================================
# task-3062: hermetic environment scrub for CLAUDE_SPAWN_* ambient leakage
# ===========================================================================
# Every test in this file that builds a child env from `dict(os.environ)`
# inherits whatever CLAUDE_SPAWN_* vars happen to be set in the *runner's*
# own environment -- real inside any spawned session (every L2
# escalation-watcher /unblock session runs this suite before submitting a
# merge) but invisible on the merge worker's systemd unit, which starts
# clean. That asymmetry already produced two point-fixes in `_base_env`
# (ESCALATION_TERMINAL_CMD, CLAUDE_CODE_FORCE_SESSION_PERSISTENCE) plus a
# latent, still-passing false-negative below (test_no_emulator_found_yields_126
# silently takes the tmux branch under an ambient CLAUDE_SPAWN_BACKEND=tmux).
# The tests here pin the fix deterministically, by setting the leaking
# variable themselves rather than depending on the runner's ambient state.


def test_base_env_scrubs_every_claude_spawn_var(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_base_env` must drop every CLAUDE_SPAWN_*-prefixed var from the
    inherited environment -- not just the vars this file happens to name
    today.

    Sets the four vars spawn-claude.sh itself splices into a spawned
    session (SESSION_ID, PARENT_ID, WM_TITLE, RESULT_FILE), the three the
    orchestrator adds on top (ROLE, PROJECT, TASK_ID -- see task 2940; the
    orchestrator side now scrubs by prefix too, in
    orchestrator/tests/_session_hook_fixtures.py::isolate_hook_env), and
    a synthetic CLAUDE_SPAWN_FUTURE_KNOB that exists nowhere in the
    codebase. The synthetic one is the whole point: it is the only
    assertion that can distinguish a prefix-generic scrub from a fourth
    named enumeration.
    """
    for var in (
        "CLAUDE_SPAWN_SESSION_ID",
        "CLAUDE_SPAWN_PARENT_ID",
        "CLAUDE_SPAWN_WM_TITLE",
        "CLAUDE_SPAWN_RESULT_FILE",
        "CLAUDE_SPAWN_ROLE",
        "CLAUDE_SPAWN_PROJECT",
        "CLAUDE_SPAWN_TASK_ID",
        "CLAUDE_SPAWN_FUTURE_KNOB",
    ):
        monkeypatch.setenv(var, "leak")
    monkeypatch.setenv("ESCALATION_TERMINAL_CMD", "leak")
    monkeypatch.setenv("CLAUDE_CODE_FORCE_SESSION_PERSISTENCE", "leak")

    bin_dir = _make_bin_dir(tmp_path)
    env = _base_env(bin_dir, "xterm")

    leaked = [k for k in env if k.startswith("CLAUDE_SPAWN_")]
    assert leaked == [], f"expected no CLAUDE_SPAWN_* vars to survive, found {leaked}"
    assert "ESCALATION_TERMINAL_CMD" not in env
    assert "CLAUDE_CODE_FORCE_SESSION_PERSISTENCE" not in env

    # The scrub must not be over-broad: the positive setup still survives.
    assert env["CLAUDE_TERMINAL_CMD"] == "xterm"
    assert env["SPAWN_LAUNCH_GRACE_SECS"] == "2"
    assert "CLAUDE_FLEET_ROOT" in env
    assert "CLAUDE_PROJECTS_DIR" in env
    assert env["PATH"].startswith(str(bin_dir) + ":")


def test_spawn_omits_wm_title_export_when_ambient_wm_title_leaks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end reproduction of the reported false-red, made deterministic.

    The sibling test below (test_spawn_omits_wm_title_export_when_title_empty)
    only fails when the *runner's* own environment happens to carry
    CLAUDE_SPAWN_WM_TITLE -- true inside a spawned session but never true on
    the merge worker's clean systemd unit. This test sets the leak itself
    via monkeypatch, so it fails on the merge worker too.
    """
    monkeypatch.setenv("CLAUDE_SPAWN_WM_TITLE", "ambient-leak-sentinel")

    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path, title="")
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    captured = _parse_captured_env(capture_file)
    assert captured.get("CLAUDE_SPAWN_WM_TITLE", "") == "", (
        f"expected no wm-title export for an empty title, got {captured!r}"
    )


@pytest.mark.skipif(
    __import__("platform").system() == "Darwin",
    reason="exit-126 path requires non-Darwin host",
)
def test_no_emulator_found_yields_126_ignores_ambient_spawn_backend(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves _run_spawn_without_emulator's env construction is hermetic, not
    just _base_env's: an ambient CLAUDE_SPAWN_BACKEND=tmux must not reroute
    this no-emulator scenario down the tmux lane.

    Both leak paths exit 126 (spawn-claude.sh's "tmux not found" branch vs.
    its "no terminal emulator found" branch), so an exit-code-only assertion
    can't discriminate between them -- before the hermetic fix,
    `CLAUDE_SPAWN_BACKEND=tmux pytest ...::test_no_emulator_found_yields_126`
    was confirmed to pass despite taking the wrong branch. This test asserts
    on stderr content instead.

    RED before this file's own _hermetic_environ() fix: a raw
    `dict(os.environ)` passes the ambient CLAUDE_SPAWN_BACKEND straight
    through, so the run takes the tmux branch and stderr says "tmux not
    found" instead of "no terminal emulator found". The env under test is
    _run_spawn_without_emulator's, the one construction all three 126 sites
    share, so this proves every one of them hermetic.
    """
    monkeypatch.setenv("CLAUDE_SPAWN_BACKEND", "tmux")

    result = _run_spawn_without_emulator(tmp_path)
    stderr = result.stderr.decode()
    assert result.returncode == 126, (
        f"expected 126, got {result.returncode}\nstderr: {stderr}"
    )
    assert "no terminal emulator found" in stderr, (
        f"expected the no-emulator branch (ambient CLAUDE_SPAWN_BACKEND must "
        f"not leak through), got:\n{stderr}"
    )
    assert "tmux" not in stderr.lower(), (
        f"expected the tmux branch NOT to run, got:\n{stderr}"
    )


# ===========================================================================
# Step-1 tests: exit-code propagation
# ===========================================================================
# RED today for exit-3: gnome-terminal/xterm/kitty use ``|| exit 127``;
# konsole/custom use ``wait $! || { rm sentinel; exit 127; }`` — both conflate
# a non-zero session exit (propagated through the emulator) with launcher
# failure.  GREEN after step-2.


@pytest.mark.parametrize("terminal_name", ALL_NAMES)
def test_session_exit_0_propagates(tmp_path: pathlib.Path, terminal_name: str) -> None:
    """A spawned session that exits 0 must yield exit 0 from spawn-claude.sh."""
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    _write_foreground_terminal(bin_dir, terminal_name)
    env = _base_env(bin_dir, terminal_name)

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, (
        f"[{terminal_name}] Expected exit 0 (session success), "
        f"got {result.returncode}\nstderr: {result.stderr.decode()}"
    )


@pytest.mark.parametrize("terminal_name", ALL_NAMES)
def test_session_nonzero_exit_propagates_not_127(
    tmp_path: pathlib.Path, terminal_name: str
) -> None:
    """A non-zero session exit (3) must propagate; must NOT be conflated with 127.

    RED today for all branches: the ``|| exit 127`` (foreground) and
    ``wait $! || { rm sentinel; exit 127; }`` (detaching) patterns both
    interpret the emulator's non-zero exit as a launcher failure and discard
    the sentinel.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=3)
    _write_foreground_terminal(bin_dir, terminal_name)
    env = _base_env(bin_dir, terminal_name)

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 3, (
        f"[{terminal_name}] Expected exit 3 (session exit code), "
        f"got {result.returncode}\nstderr: {result.stderr.decode()}"
    )


# ===========================================================================
# Step-3 tests: window-close sentinel contract
# ===========================================================================
# RED today: inner payload has no trap, so a SIGHUP to the foreground group
# kills the inner bash before `echo $ec > sentinel` runs; await_sentinel hangs.
# GREEN after step-4.


@pytest.mark.parametrize("terminal_name", DETACHING_NAMES)
def test_window_close_yields_129_not_hang(
    tmp_path: pathlib.Path, terminal_name: str
) -> None:
    """Closing the terminal window while the session is alive must yield 129, not hang.

    Hardened (task-1925) to use an explicit readiness handshake instead of a
    blind pre-signal sleep, making SIGHUP-after-trap-install deterministic
    under full-suite xdist load.

    Synchronization contract -- the ORDERING below is load-independent:
      1. _DETACHING_TERM_TEMPLATE publishes the leader pid IMMEDIATELY after
         setsid (no blind sleep).
      2. The fake claude writes a readiness marker file before exec sleep 300.
      3. spawn-claude.sh's $inner arms EXIT/HUP/TERM traps BEFORE invoking
         claude, so the readiness marker is a sound proof that the HUP trap
         is installed.
      4. The test waits for BOTH the pidfile AND the readiness marker before
         sending SIGHUP — SIGHUP is always delivered after trap installation.

    The WAIT BUDGETS around that ordering are a separate matter and are NOT
    load-independent -- they are load-scaled via _wait_for_path_scaled (task
    3486), after a burst-load excursion past a fixed 5.0s pidfile timeout was
    observed here in test_window_close_yields_129_not_hang[konsole].
    """
    bin_dir = _make_bin_dir(tmp_path)

    pidfile = tmp_path / "leader.pid"
    readyfile = tmp_path / "claude.ready"

    # Fake claude that writes a readiness marker then sleeps indefinitely.
    # The marker is written only after spawn-claude.sh's $inner has armed the
    # EXIT/HUP/TERM traps, so it is a deterministic proof the HUP trap is live.
    _write_fake_claude_with_readiness(bin_dir, readyfile)

    _write_detaching_terminal(bin_dir, terminal_name, pidfile)
    env = _base_env(bin_dir, terminal_name)

    # Launch spawn-claude.sh in its OWN session so signaling the payload group
    # can't reach the pytest process.
    #
    # preexec_fn forces SIGHUP=SIG_IGN on the spawned process (and its whole
    # descendant chain) BEFORE exec.  This reproduces the detached-harness
    # condition deterministically: SIG_IGN is inherited across fork+exec, and
    # a non-interactive bash cannot trap a signal that was SIG_IGN on entry
    # (POSIX), so the payload's `trap 'exit 129' HUP` becomes a silent no-op
    # unless the fake terminal resets the disposition — exactly what a real
    # terminal emulator does for its child shell.
    proc = subprocess.Popen(
        [str(SPAWN_SCRIPT), str(tmp_path), "false", "", "test prompt"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),
    )

    # Wait for BOTH the leader pid AND the readiness marker.
    # The pidfile appears first (published immediately by the terminal);
    # the readyfile appears only after spawn-claude.sh has armed its traps and
    # invoked the fake claude — proof that SIGHUP will land on a live HUP trap.
    # Budgets are load-scaled (task 3486's _wait_for_path_scaled) rather than
    # fixed, since a burst-load excursion past a fixed 5.0s pidfile timeout is
    # exactly the flake that was observed here (this test, konsole lane).
    #
    # require_nonempty=True on the pidfile (task 4776): the terminal
    # publishes it via a separate create-then-write, and the line below
    # immediately parses its content -- exists-only would let a
    # still-empty read through as ValueError instead of the intended
    # timeout/AssertionError. readyfile does NOT need it: its content
    # (`echo ready > ...`) is never parsed, only its existence is checked,
    # so exists-only is the correct (and cheaper) predicate there.
    _wait_for_path_scaled(pidfile, 5, require_nonempty=True)
    _wait_for_path_scaled(readyfile, 10)

    leader_pid = int(pidfile.read_text().strip())
    # Send SIGHUP to the entire process group of the session leader.
    # HUP trap is now guaranteed to be installed → exit 129.
    os.killpg(leader_pid, signal.SIGHUP)

    # Must-not-hang guard — NOT a latency SLA.
    # The success path takes ~2-4s (await_sentinel 2s poll + pidfile handshake).
    # A genuine hang is infinite (no sentinel ever written), so a load-scaled
    # budget (base 15s, capped at _READINESS_WAIT_CAP_SECS -- named
    # explicitly rather than relying on _load_scaled_grace's own matching
    # default) cleanly separates pass from hang while staying well under the
    # governing 300s pytest-timeout: this file's rootdir/configfile is the
    # repo-root pyproject.toml (verified via `pytest --collect-only`), whose
    # [tool.pytest.ini_options] sets no `timeout` of its own -- so
    # shared/pyproject.toml's timeout=60 does NOT govern this file, and the
    # real ceiling is the --timeout=300 scripts/orchestrator.yaml:17 passes.
    # This descriptive pytest.fail still fires well before that blunt kill.
    #
    # Deliberately NOT routed through _spawn_run_budget/_SPAWN_RUN_CAP_SECS
    # (task 3599): this readiness-adjacent policy (cap 30) is a separate
    # policy owner from that whole-invocation channel (cap 120) -- see the
    # explicit divergence note in
    # test_failed_to_start_detected_on_detached_exit0, the one Popen+wait
    # site in this file that DOES use _spawn_run_budget.
    try:
        rc = proc.wait(timeout=_load_scaled_grace(15, cap_secs=_READINESS_WAIT_CAP_SECS))
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail(
            f"[{terminal_name}] spawn-claude.sh hung after window-close "
            f"(await_sentinel never unblocked — SIGHUP sentinel gap not fixed)"
        )
    else:
        assert rc == 129, (
            f"[{terminal_name}] Expected exit 129 (window closed while alive), "
            f"got {rc}\nstderr: {proc.stderr.read().decode()}"  # type: ignore[union-attr]
        )


# ===========================================================================
# Step-5 tests: contract-guard tests for 127, 126, 2
# ===========================================================================
# These exercise paths that should already be correct; they lock the contract
# before step-6 touches every branch.


@pytest.mark.parametrize("terminal_name", ["xterm", "custom-term"])
def test_genuine_launcher_failure_yields_127(
    tmp_path: pathlib.Path, terminal_name: str
) -> None:
    """A terminal that exits non-zero WITHOUT writing the sentinel → exit 127.

    The launcher genuinely failed to start the payload (e.g. the emulator
    binary crashed before opening a window).  This is the true launcher-
    failure case and must yield 127.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)

    # Fake terminal that exits immediately with rc=1, never running the payload
    # (so no sentinel is ever written).
    fail_term = bin_dir / terminal_name
    fail_term.write_text("#!/usr/bin/env bash\nexit 1\n")
    fail_term.chmod(0o755)

    env = _base_env(bin_dir, terminal_name)
    # Task 3599: dropped the fixed timeout=15 pin -- measured happy path
    # 1.36-2.19s per param (n=6) at load-per-core 2.2 in this worktree, yet
    # the old 15s bound was exceeded under merge-verify contention
    # (escalation esc-3495-1, log
    # data/verify-logs/3495/attempt-1.scripts.test-20260803T151949_260976Z.log).
    # This was the only _run_spawn call in the file that LOWERED the bound
    # below the default for a load-SENSITIVE assertion, and gained nothing
    # by doing so: the contract is returncode == 127, not a latency SLA.
    # Now inherits _run_spawn's load-scaled 30s default.
    result = _run_spawn(env, tmp_path)
    assert result.returncode == 127, (
        f"[{terminal_name}] Genuine launcher failure must yield 127, "
        f"got {result.returncode}\nstderr: {result.stderr.decode()}"
    )


@pytest.mark.skipif(
    __import__("platform").system() == "Darwin",
    reason="exit-126 path requires non-Darwin host",
)
def test_no_emulator_found_yields_126(tmp_path: pathlib.Path) -> None:
    """When no emulator is found, spawn-claude.sh must exit 126."""
    result = _run_spawn_without_emulator(tmp_path)
    assert result.returncode == 126, (
        f"No emulator must yield 126, got {result.returncode}\n"
        f"stderr: {result.stderr.decode()}"
    )


@pytest.mark.parametrize("tail", [
    ["only-one-arg"],
    ["{cwd}", "false", "t", "--prompt-file"],
    ["{cwd}", "false", "t", "--prompt-file", "{brief}", "extra"],
    ["{cwd}", "false", "t", "--not-the-flag", "{brief}"],
])
def test_bad_usage_yields_2(tmp_path: pathlib.Path, tail: list[str]) -> None:
    """A wrong argument count, or a fifth argument without --prompt-file before it, must exit 2."""
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    _write_foreground_terminal(bin_dir, "xterm")
    brief = tmp_path / "brief.md"
    brief.write_text("a brief\n")
    argv = [arg.format(cwd=tmp_path, brief=brief) for arg in tail]

    result = subprocess.run(
        [str(SPAWN_SCRIPT), *argv],
        env=_base_env(bin_dir, "xterm"),
        capture_output=True,
        timeout=_spawn_run_budget(5),
    )
    assert result.returncode == 2, (
        f"Bad usage must yield 2, got {result.returncode}"
    )


# ===========================================================================
# --prompt-file: a pointer prompt names the brief instead of carrying it
# ===========================================================================
# tmux refuses a command longer than this many bytes (measured); a brief of
# any size must stay under it because only its path reaches the launcher.
_TMUX_COMMAND_LIMIT = 16_240


def _assert_refused_before_launch(
    result: subprocess.CompletedProcess[bytes], env: dict[str, str], capture_file: pathlib.Path,
) -> str:
    assert result.returncode == 2, f"stderr: {result.stderr.decode()}"
    assert not capture_file.exists(), "claude must never run on a refused --prompt-file"
    assert not list(pathlib.Path(env["CLAUDE_FLEET_ROOT"]).glob("sessions/*/record.json")), (
        "a refused --prompt-file must write no session record"
    )
    return result.stderr.decode()


def test_prompt_file_launches_a_pointer_prompt_recorded_as_the_prompt(
    tmp_path: pathlib.Path,
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_prompt.txt"
    _write_fake_claude_capturing_prompt(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    brief = tmp_path / "briefs" / "S1.author.md"
    brief.parent.mkdir()
    marker = "UNIQUE-BRIEF-MARKER-7179"
    brief.write_text(f"# S1 author brief\n{marker}\n")

    result = _run_spawn(env, tmp_path, prompt_args=("--prompt-file", str(brief)))

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    record = session_records.SessionRecord.from_json(
        _find_one_record(pathlib.Path(env["CLAUDE_FLEET_ROOT"])).read_text()
    )
    captured = capture_file.read_text()
    assert str(brief) in record.prompt
    assert marker not in record.prompt
    assert marker not in captured
    assert captured.startswith(record.prompt)
    assert record.result_file and record.result_file in captured


def test_prompt_file_launcher_command_does_not_grow_with_the_brief(
    tmp_path: pathlib.Path,
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    command_log = tmp_path / "tmux_command_lengths.log"
    _write_fake_tmux(bin_dir, tmp_path / "tmux_used", command_log=command_log)
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"
    brief = tmp_path / "briefs" / "S1.author.md"
    brief.parent.mkdir()
    big_brief = "b" * 65_536

    for content in ("s" * 1024, big_brief):
        brief.write_text(content)
        result = _run_spawn(env, tmp_path, prompt_args=("--prompt-file", str(brief)))
        assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    result = _run_spawn(env, tmp_path, prompt_args=(big_brief,))
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    small, large, inline = (int(line) for line in command_log.read_text().split())
    assert small < _TMUX_COMMAND_LIMIT
    assert large < _TMUX_COMMAND_LIMIT
    assert abs(large - small) < 64, "only pid digits in the slug may differ between the two pointer launches"
    assert inline > len(big_brief), "the measurement must see an inlined prompt's size"


def test_prompt_file_relative_path_is_refused(tmp_path: pathlib.Path) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_prompt.txt"
    _write_fake_claude_capturing_prompt(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    (tmp_path / "briefs").mkdir()
    (tmp_path / "briefs" / "S1.author.md").write_text("a brief\n")

    result = _run_spawn(env, tmp_path, prompt_args=("--prompt-file", "briefs/S1.author.md"))

    stderr = _assert_refused_before_launch(result, env, capture_file)
    assert "absolute" in stderr and "briefs/S1.author.md" in stderr


def test_prompt_file_missing_file_is_refused(tmp_path: pathlib.Path) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_prompt.txt"
    _write_fake_claude_capturing_prompt(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    missing = tmp_path / "briefs" / "absent.md"

    result = _run_spawn(env, tmp_path, prompt_args=("--prompt-file", str(missing)))

    stderr = _assert_refused_before_launch(result, env, capture_file)
    assert str(missing) in stderr


# ===========================================================================
# task-1925 step-4: readiness-handshake stress test
# ===========================================================================
# Guards that a >=1s trap-install delay does NOT cause a hang when SIGHUP is
# gated on the post-trap readiness marker rather than a blind pre-signal sleep.
#
# Design rationale: spawn-claude.sh's $inner arms EXIT/HUP/TERM traps BEFORE
# calling `claude`, so the fake `claude` writing a readiness file is a sound
# proof that the HUP trap is already armed.  The stress terminal template
# injects a {delay}s sleep BEFORE $inner runs, ensuring that a blind 0.2s
# sleep would deliver SIGHUP before the HUP trap is installed → default
# SIGHUP terminates the payload → no sentinel → hang.  With the readiness
# gate, SIGHUP is deferred until after the trap is in place → exit 129.


def test_window_close_129_robust_to_delayed_trap_install(
    tmp_path: pathlib.Path,
) -> None:
    """SIGHUP after readiness gate yields 129 even with a >=1s trap-install delay.

    Stress test for the readiness-handshake synchronization mechanism
    (task-1925 step-4).

    The stress terminal template injects a {DELAY}s sleep BEFORE $inner runs,
    so the HUP trap cannot be installed within DELAY seconds of the leader pid
    being published.  A blind 0.2s pre-signal sleep would deliver SIGHUP
    before the trap is armed → payload terminated by SIG_DFL → no sentinel →
    hang.  With the readiness gate (waiting for the fake claude's marker file,
    which is written only after spawn-claude.sh has armed the traps), SIGHUP
    is always delivered after trap installation → exit 129.
    """
    DELAY = 1.0  # exceeds the legacy 200ms blind-sleep margin
    terminal_name = "custom-term"
    bin_dir = _make_bin_dir(tmp_path)

    pidfile = tmp_path / "leader.pid"
    readyfile = tmp_path / "claude.ready"

    # Fake claude that signals readiness BEFORE sleeping (proves traps are armed,
    # since spawn-claude.sh installs traps before invoking claude).
    _write_fake_claude_with_readiness(bin_dir, readyfile)

    # Stress terminal: injects DELAY before $inner, publishes pid immediately.
    script = _STRESS_DETACHING_TERM_TEMPLATE.format(
        delay=DELAY, pidfile=str(pidfile)
    )
    term = bin_dir / terminal_name
    term.write_text(script)
    term.chmod(0o755)

    env = _base_env(bin_dir, terminal_name)

    proc = subprocess.Popen(
        [str(SPAWN_SCRIPT), str(tmp_path), "false", "", "test prompt"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN),
    )

    # Gate on BOTH the leader pid AND the readiness marker (post-trap proof).
    # The pid is published immediately; the readiness file appears only after
    # the DELAY + $inner trap-install sequence completes. Both gates route
    # through _wait_for_path_scaled (task 3486) -- the single policy owner
    # for every readiness gate in this file, rather than hand-rolling the
    # load scaling inline -- so a load-slowed-but-correct run doesn't
    # spuriously time out. DELAY is a wall-clock-fixed injected sleep, not
    # load-dependent, so it is passed as extra_secs and added unscaled on
    # top of the scaled base.
    #
    # readyfile passes cap_secs=60 (not the default 30): the old inline form
    # summed two INDEPENDENTLY-capped _load_scaled_grace(5) halves, up to
    # 2*30=60s under load. A bare _wait_for_path_scaled(readyfile, 10) --
    # single 30s cap -- would nearly halve that loaded-host budget (e.g.
    # 61s -> 31s at the load-per-core 6.6 recorded near
    # _NOT_FLAGGED_GRACE_BASE_SECS below); cap_secs=60 mirrors that same
    # constant's own cap raise and keeps this gate's loaded-host protection
    # >= what it replaces. The idle-host floor is unaffected by the cap
    # either way: 5 + DELAY + 5 == _load_scaled_grace(10) + DELAY == 11.0s.
    #
    # require_nonempty=True on the pidfile (task 4776): same create-then-write
    # race as test_window_close_yields_129_not_hang above -- this test parses
    # the pidfile's content immediately below. readyfile stays exists-only:
    # its content is never parsed here either.
    _wait_for_path_scaled(pidfile, 5, require_nonempty=True)
    _wait_for_path_scaled(readyfile, 10, extra_secs=DELAY, cap_secs=60)

    leader_pid = int(pidfile.read_text().strip())
    # SIGHUP arrives after the HUP trap is armed — must yield exit 129.
    os.killpg(leader_pid, signal.SIGHUP)

    # Deliberately NOT routed through _spawn_run_budget/_SPAWN_RUN_CAP_SECS
    # (task 3599) -- same readiness-adjacent policy (cap 30), left untouched
    # for the same reason as test_window_close_yields_129_not_hang above.
    try:
        rc = proc.wait(timeout=_load_scaled_grace(15, cap_secs=_READINESS_WAIT_CAP_SECS))
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail(
            f"[{terminal_name}] spawn-claude.sh hung after window-close with "
            f"{DELAY}s trap-install delay — readiness gate not effective"
        )
    else:
        assert rc == 129, (
            f"[{terminal_name}] Expected exit 129 (window closed while alive "
            f"with {DELAY}s trap-install delay), got {rc}\n"
            f"stderr: {proc.stderr.read().decode()}"  # type: ignore[union-attr]
        )


# ===========================================================================
# task-2285 step-11: session-registry record lifecycle
# ===========================================================================
# Real spawn-claude.sh run, CLAUDE_FLEET_ROOT isolated to a tmp dir (via
# _base_env). The registry write must be purely additive: the pre-existing
# exit-code contract (result.returncode == the fake claude's own code) holds
# unchanged alongside the new launching -> exited record.json lifecycle.


def _find_one_record(fleet_root: pathlib.Path) -> pathlib.Path:
    """Return the single record.json under *fleet_root*/sessions/, or fail loudly."""
    records = list((fleet_root / "sessions").glob("*/record.json"))
    assert len(records) == 1, f"expected exactly one record.json, found {records}"
    return records[0]


@pytest.mark.parametrize("exit_code", [0, 3])
def test_spawn_writes_session_record_lifecycle(
    tmp_path: pathlib.Path, exit_code: int,
) -> None:
    """A real spawn writes launching -> exited with the session's own exit code."""
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=exit_code)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path)

    assert result.returncode == exit_code, (
        f"registry wiring must be additive to the exit-code contract: "
        f"expected {exit_code}, got {result.returncode}\n"
        f"stderr: {result.stderr.decode()}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.EXITED
    assert record.exit_code == exit_code


# ===========================================================================
# task-2285 step-13: session-registry fail-soft on forced registry failure
# ===========================================================================
# CLAUDE_FLEET_ROOT is pointed at a subpath UNDER a pre-created regular file,
# so any mkdir the registry attempts raises NotADirectoryError deterministically
# (not reliant on filesystem permission semantics, which vary across CI users/
# containers). This pins the hard requirement (design decision 3): a registry
# fault must be loud (caller-visible stderr) but must NEVER change
# spawn-claude.sh's own exit code, and must leave no record dir behind.


@pytest.mark.parametrize("exit_code", [0, 3])
def test_spawn_fail_soft_on_unwritable_fleet_root(
    tmp_path: pathlib.Path, exit_code: int,
) -> None:
    """A forced registry-write failure must not affect the exit-code contract."""
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=exit_code)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    # Shadow _base_env's CLAUDE_FLEET_ROOT with one that can never be created:
    # a path nested UNDER a pre-existing regular file.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("i am a regular file, not a directory\n")
    env["CLAUDE_FLEET_ROOT"] = str(blocker / "fleet")

    result = _run_spawn(env, tmp_path)

    assert result.returncode == exit_code, (
        f"a registry fault must never change the exit-code contract: "
        f"expected {exit_code}, got {result.returncode}\n"
        f"stderr: {result.stderr.decode()}"
    )

    stderr = result.stderr.decode()
    assert "session_registry" in stderr and "failed" in stderr, (
        f"expected a loud registry-fault line on the spawn's stderr, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    assert not fleet_root.exists(), (
        f"no record dir should have been created under an unwritable fleet root, "
        f"but {fleet_root} exists"
    )


# ===========================================================================
# task-2285 step-15: G5 two-way boundary test (write -> refresh -> reap)
# ===========================================================================
# The shared session-registry contract (PRD G5): a record written by one
# process (spawn-claude.sh, a real bash subprocess) must be findable and
# refreshable under the SAME slug key by a wholly separate write (the future
# T6 SessionStart hook, simulated here via the `refresh` CLI), and the result
# must still reap correctly afterward. This is the seam every downstream
# Attention Rail task (T4/T5/T6/T7) builds on.

# Matches the guaranteed-dead-pid convention established in
# orchestrator/tests/test_session_registry.py (_DEAD_PID = 2**31 - 1).
_DEAD_PID = 2**31 - 1


def test_registry_write_refresh_reap_two_way_boundary(tmp_path: pathlib.Path) -> None:
    """write (real spawn) -> refresh (simulated hook, same key) -> reap."""
    # --- Producer: a REAL spawn-claude.sh run writes launching -> exited --
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    slug_dir = record_path.parent
    written = session_records.SessionRecord.from_json(record_path.read_text())
    assert written.status == session_records.Status.EXITED

    # The real spawn started a detached `reap`; holding its lock waits that
    # out and keeps any other out, so the reap below is the only one.
    with session_reaper.reap_lock(fleet_root):
        # Backdate the mtime so the refresh's heartbeat bump is unambiguous even
        # on filesystems with coarse mtime resolution.
        backdated_ts = record_path.stat().st_mtime - 100
        os.utime(record_path, (backdated_ts, backdated_ts))

        # --- Consumer: a simulated hook write refreshes under the SAME key ----
        # The exact CLI invocation the T6 SessionStart hook will make.
        rc = session_registry.main(
            ["refresh", "--record", str(slug_dir), "--status", "running"]
        )
        assert rc == 0

        refreshed_paths = list((fleet_root / "sessions").glob("*/record.json"))
        assert refreshed_paths == [record_path], (
            f"refresh must update the SAME record.json path (same key), "
            f"found: {refreshed_paths}"
        )
        refreshed = session_records.SessionRecord.from_json(record_path.read_text())
        assert refreshed.session_slug == written.session_slug
        assert refreshed.status == session_records.Status.RUNNING
        assert record_path.stat().st_mtime > backdated_ts, (
            "refresh must bump the record's mtime heartbeat"
        )

        # --- Upsert-on-absent: a hand-launched session with no prior write ----
        # (the T6 hand-launched-capture path -- no spawn-claude.sh write exists
        # for this slug at all).
        absent_slug = "unblock-df-999-424242"
        assert not session_records.record_path_for_slug(absent_slug, root=fleet_root).is_file()

        upserted = session_records.refresh_record(
            absent_slug, root=fleet_root, status=session_records.Status.AWAITING_INPUT,
        )
        assert upserted.session_slug == absent_slug
        assert upserted.status == session_records.Status.AWAITING_INPUT
        assert upserted.schema_version == session_records.SCHEMA_VERSION
        assert upserted.start_ts, "an upserted record must still get a populated start_ts"
        upserted_path = session_records.record_path_for_slug(absent_slug, root=fleet_root)
        assert upserted_path.is_file()
        assert session_records.read_record(absent_slug, root=fleet_root) == upserted

        # --- The hook-refreshed record still reaps correctly -------------------
        # Force a guaranteed-dead launcher_pid (the real spawn's own $$ has
        # already exited by now, but relying on incidental PID death would be
        # racy under PID reuse) and age it past the non-terminal heartbeat TTL,
        # so it reaps via the stale_pid rule now that its status is RUNNING
        # (non-terminal) after the hook's refresh.
        dead_record = session_records.SessionRecord.from_json(record_path.read_text())
        dead_record.launcher_pid = _DEAD_PID
        record_path.write_text(dead_record.to_json())
        now = datetime.now(UTC)
        stale_ts = (
            now - session_reaper.NON_TERMINAL_HEARTBEAT_TTL - timedelta(hours=1)
        ).timestamp()
        os.utime(record_path, (stale_ts, stale_ts))

        reaped = session_reaper.reap_stale_records(root=fleet_root, now=now)
        reaped_by_slug = {r.session_slug: r.reason for r in reaped}
        assert reaped_by_slug.get(dead_record.session_slug) == "stale_pid"
        assert not slug_dir.exists()
        assert absent_slug not in reaped_by_slug, (
            "the freshly-upserted record must not be reaped -- its heartbeat is new"
        )


# ===========================================================================
# task-2286 (Attention Rail T4): failed-to-start detection
# ===========================================================================
# The 2026-07-06 incident: a detaching launcher reports success (exit 0) but
# never actually starts claude -- no sentinel, no transcript, ever.
# resolve_detached's launch_rc==0 branch then calls the UNBOUNDED
# await_sentinel and hangs forever. A backgrounded started-watchdog must
# detect this within a bounded grace (SPAWN_STARTED_GRACE_SECS) and surface a
# distinct exit code + a loud stderr line + a failed-to-start session-registry
# record, instead of hanging.


def test_failed_to_start_detected_on_detached_exit0(tmp_path: pathlib.Path) -> None:
    """A detaching launcher that exits 0 WITHOUT starting claude must be
    flagged failed-to-start within SPAWN_STARTED_GRACE_SECS, not hang forever.

    This is the exact incident shape: the launcher (routed to the `*)`
    dispatch branch as "custom-term") exits 0 immediately without ever
    exec'ing the `bash -c "$inner"` payload -- so no claude process ever
    runs, no sentinel is ever written, and no transcript ever appears under
    $CLAUDE_PROJECTS_DIR.

    RED today: resolve_detached's launch_rc==0 (no sentinel) branch calls the
    unbounded await_sentinel, which loops forever since the sentinel is never
    written -> proc.wait(timeout=_spawn_run_budget(20)) raises
    TimeoutExpired -> pytest.fail.
    """
    bin_dir = _make_bin_dir(tmp_path)

    # Fake DETACHING terminal that never runs the payload at all: no claude,
    # no sentinel, no transcript. Adapts the exit-0-without-payload idiom of
    # test_genuine_launcher_failure_yields_127 (which uses exit 1 for a
    # genuine launcher crash) to exit 0 -- the incident is a launcher that
    # reports SUCCESS while silently never starting claude.
    term = bin_dir / "custom-term"
    term.write_text("#!/usr/bin/env bash\nexit 0\n")
    term.chmod(0o755)

    env = _base_env(bin_dir, "custom-term")
    # Task 3451 audit: deliberately NOT routed through _set_started_grace.
    # This test asserts the flag MUST fire, and its launcher exits 0
    # without ever running the payload, so no evidence (sentinel,
    # transcript, or claude descendant) can EVER appear -- the watchdog
    # fires regardless of grace, and the verdict is load-insensitive. The
    # short pin only bounds how long the test waits for that inevitable
    # flag; _set_started_grace would merely make it slower.
    env["SPAWN_STARTED_GRACE_SECS"] = "2"

    proc = subprocess.Popen(
        [str(SPAWN_SCRIPT), str(tmp_path), "false", "", "test prompt"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    # Must-not-hang guard, not a latency SLA. Pre-impl this hangs forever
    # (unbounded await_sentinel), so a bounded wait cleanly separates
    # pass/fail from an infinite hang. Task 3599: the bound is now
    # load-scaled via _spawn_run_budget -- the same whole-invocation
    # wall-clock policy _run_spawn itself uses, reached here via Popen+wait
    # instead of subprocess.run. The rc==144 verdict IS load-sensitive (it
    # needs the watchdog to flag AND the parent to exit), unlike the
    # SPAWN_STARTED_GRACE_SECS pin above, which stays fixed on its own,
    # different channel.
    #
    # Deliberate divergence, stated explicitly rather than left implicit:
    # this file has two OTHER Popen+wait must-not-hang sites
    # (test_window_close_yields_129_not_hang and
    # test_window_close_129_robust_to_delayed_trap_install), both of which
    # stay on _load_scaled_grace(15, cap_secs=_READINESS_WAIT_CAP_SECS)
    # (cap 30) -- task 3486's readiness-gate policy, which this task's plan
    # explicitly left untouched as outside its defect. This site does NOT
    # mirror that pattern; it shares _spawn_run_budget's larger cap (120)
    # instead, because it is the same whole-invocation wall-clock channel
    # _run_spawn covers, just reached via Popen+wait rather than
    # subprocess.run.
    try:
        rc = proc.wait(timeout=_spawn_run_budget(20))
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail(
            "spawn-claude.sh hung after a detached launcher exited 0 without "
            "starting claude (no started-watchdog / unbounded await_sentinel "
            "not broken)"
        )
    else:
        stderr = proc.stderr.read().decode()  # type: ignore[union-attr]
        assert rc == 144, (
            f"Expected exit 144 (EXIT_FAILED_TO_START), got {rc}\nstderr: {stderr}"
        )
        assert "failed-to-start" in stderr.lower(), (
            f"expected a loud failed-to-start line on stderr, got:\n{stderr}"
        )

        fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
        record_path = _find_one_record(fleet_root)
        record = session_records.SessionRecord.from_json(record_path.read_text())
        assert record.status == session_records.Status.FAILED_TO_START, (
            f"expected registry status failed-to-start, got {record.status}"
        )


def _write_mktemp_recorder(bin_dir: pathlib.Path, log: pathlib.Path) -> None:
    """Shadow `mktemp`, appending each name it prints to *log* unchanged.

    As in _write_mv_recorder, the real binary is resolved once and invoked by
    absolute path, so the shim cannot recurse into itself. Its output is
    captured, logged, then re-printed; a failure's status is forwarded.
    """
    real_mktemp = shutil.which("mktemp")
    assert real_mktemp is not None, "no real `mktemp` on PATH to delegate to"
    assert not real_mktemp.startswith(str(bin_dir)), (
        f"the recorder must delegate to the real mktemp, not itself: {real_mktemp!r}"
    )
    p = bin_dir / "mktemp"
    p.write_text(
        "#!/usr/bin/env bash\n"
        f"name=$({shlex.quote(real_mktemp)} \"$@\") || exit $?\n"
        f"printf '%s\\n' \"$name\" >> {shlex.quote(str(log))}\n"
        "printf '%s\\n' \"$name\"\n"
    )
    p.chmod(0o755)


def _write_fts_marker_planting_terminal(
    bin_dir: pathlib.Path, name: str, mktemp_log: pathlib.Path
) -> None:
    """A detaching launcher that creates the reserved `.fts` marker
    ZERO-LENGTH -- the state the watchdog's `>` leaves between open() and
    write() -- then exits 0 without running the payload.
    """
    p = bin_dir / name
    p.write_text(
        "#!/usr/bin/env bash\n"
        f"m=$(grep -m1 -E '\\.fts$' {shlex.quote(str(mktemp_log))})\n"
        "if [[ -z \"$m\" ]]; then\n"
        "  echo 'fts-planting terminal: no .fts reservation recorded' >&2\n"
        "  exit 1\n"
        "fi\n"
        ": > \"$m\"\n"
        "exit 0\n"
    )
    p.chmod(0o755)


def test_empty_failed_to_start_marker_yields_144_not_bash_usage_2(
    tmp_path: pathlib.Path,
) -> None:
    """An empty failed-to-start marker must still exit EXIT_FAILED_TO_START.

    The marker is gated on existence but was read for content, so a read
    landing before the watchdog's write gave `exit ""` -> bash's 2 (offline-lane
    pass 20261125T230534-1e3e47: "line 1048: exit: : numeric argument
    required"). Sibling of the task-5137 sentinel-content tests.
    """
    bin_dir = _make_bin_dir(tmp_path)
    mktemp_log = tmp_path / "mktemp_names"
    _write_mktemp_recorder(bin_dir, mktemp_log)
    _write_fts_marker_planting_terminal(bin_dir, "custom-term", mktemp_log)
    env = _sentinel_test_env(bin_dir, "custom-term", tmp_path)
    # Far above the run: the real watchdog never writes the marker, so the
    # planted empty file is the only one. _cleanup kills the watchdog on exit.
    env["SPAWN_STARTED_GRACE_SECS"] = "600"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 144, (
        "an empty failed-to-start marker must still yield EXIT_FAILED_TO_START "
        f"(144), never bash's usage code 2: got {result.returncode}\n"
        f"stderr: {result.stderr.decode()}"
    )


# ===========================================================================
# Task 2733 step-3/4: _load_scaled_grace -- load-adaptive SPAWN_STARTED_GRACE_SECS
# ===========================================================================
# Second recurrence of a started-grace flake in this file (task 2367 already
# bumped the fixed 1s/2s -> 3s/8s six days ago). A fixed bump chases a moving
# target as host load climbs; _load_scaled_grace instead scales the grace by
# load-per-core -- floored at base_secs (an idle host is byte-identical to
# today) and capped at cap_secs (a pathological host stays bounded).
#
# Task 4890 PROMOTED the definition to `df_pytest_isolation::load_scaled_grace`
# so `scripts/tests/` could reach it too -- the two test roots cannot import
# each other's test modules. It is imported at the top of this file and bound
# back under the SAME module-local name `_load_scaled_grace`, so every call
# site below keeps working unchanged. The behaviour is identical -- the
# promoted body is this one, character for character.
#
# The four `test_load_scaled_grace_*` cases that used to sit here MOVED with
# the definition, to `tests/scripts/test_drain_process_leak_isolation.py::TestLoadScaledGrace`
# (task 4890 amendment). They were not a cross-root mirror -- that module is
# in THIS root, so the import barrier that justifies duplicating a test never
# applied, and after the promotion both copies exercised the same shared
# function. What stays here is only what is WRAPPER-specific: `_spawn_run_budget`,
# `_wait_for_path_scaled` and `_set_started_grace`, each of which uses the
# scaler as an ORACLE rather than re-deriving its floor/scale/clamp arithmetic.


# _NOT_FLAGGED_GRACE_BASE_SECS: raised from 2 to 8 (task 3451). Derived, not
# tuned -- on this host (nproc 32, /proc/loadavg 212 => load-per-core 6.6),
# n=3 runs of the normal fast spawn shape (delay=0, grace=2, foreground
# xterm, fake claude exiting 0) took 2.13s / 3.10s / 4.71s wall. The old 2s
# pin sat BELOW that entire observed range -- the complete explanation of
# the flake. 8 > 4.71 gives 1.7x margin from the floor alone, before load
# scaling multiplies on top: at that same load the full policy yields
# min(60, ceil(8 * 6.6)) = 53s, ~11x the worst measured happy path.
#
# The larger grace is free: measured wall-clock is NOT proportional to
# grace (grace=2 -> 2.13-4.71s vs grace=90 (unpinned) -> 2.54-7.28s,
# overlapping ranges) because _cleanup (skills/spawn/spawn-claude.sh:107)
# kills the backgrounded watchdog at parent exit, so the grace is only an
# upper bound the watchdog polls to, never a wait the happy path pays.
#
# cap_secs=60 (below) is RAISED by this change from _load_scaled_grace's
# own default cap of 30 -- not unchanged. The raise is load-bearing, not
# cosmetic: at load-per-core 6.6, ceil(8*6.6)=53 would otherwise be
# clamped down to 30, discarding most of the load headroom the base bump
# from 2 to 8 was meant to buy. 60 stays strictly below the 90s production
# default (skills/spawn/spawn-claude.sh:89), so this pin never tests an
# unreachable configuration.
_NOT_FLAGGED_GRACE_BASE_SECS = 8


def _set_started_grace(env: dict[str, str]) -> int:
    """Compute and write the load-adaptive started-grace for tests that
    assert the failed-to-start flag must NOT fire.

    Delegates entirely to _load_scaled_grace so such tests inherit the
    load-adaptive policy by default instead of each hand-picking a fixed
    number (the third recurrence of a started-grace flake in this file:
    task 2367 bumped 1s/2s -> 3s/8s, task 2733 added _load_scaled_grace, and
    2733 missed this site). Writing the env var is part of the contract, not
    a side effect a caller must remember to do -- it is what makes the
    policy deterministically unit-testable (assert the returned int and the
    string that landed in env) without a source-grepping meta-test to prove
    call sites were rewired.
    """
    grace = _load_scaled_grace(_NOT_FLAGGED_GRACE_BASE_SECS, cap_secs=60)
    env["SPAWN_STARTED_GRACE_SECS"] = str(grace)
    return grace


# ===========================================================================
# Task 3486: _wait_for_path_scaled -- load-scaled readiness-gate policy
# ===========================================================================
# FOURTH recurrence of the fixed-timeout-vs-load-dependent-startup flake
# class in this file: task 2367 bumped a fixed started-grace 1s/2s -> 3s/8s;
# task 2733 added _load_scaled_grace above; task 3451 added _set_started_grace
# for the started-grace family; task 3486 (here) covers the _wait_for_path
# readiness-gate family. Observed instance:
# test_window_close_yields_129_not_hang[konsole] timing out at
# _wait_for_path(pidfile, timeout=5.0) during task 3451's step-7 full-suite
# verify -- passing in isolation and on immediate rerun (a burst-load
# excursion past a fixed pin, not a genuine hang).


def test_wait_for_path_scaled_returns_load_scaled_budget_on_loaded_host(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a loaded host, the returned budget matches _load_scaled_grace's own
    output -- used as the oracle for arg-forwarding (cap_secs in
    particular), so a change to how arguments reach _load_scaled_grace is
    pinned here without duplicating its floor/scale/clamp/error-safe
    arithmetic, already pinned once by
    tests/scripts/test_drain_process_leak_isolation.py::TestLoadScaledGrace.
    That oracle alone can't catch a bug shared by both functions, so
    a literal expected value is also pinned below (96.0 loadavg / 32 cores
    => load-per-core 3.0, base 5 => ceil(5 * 3.0) = 15).

    The path already exists, so the call returns immediately: this is what
    makes the policy assertable without ever sleeping.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (96.0, 96.0, 96.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    existing = tmp_path / "already-there"
    existing.touch()

    budget = _wait_for_path_scaled(existing, 5)
    assert budget == 15
    assert budget == _load_scaled_grace(5, cap_secs=_READINESS_WAIT_CAP_SECS)


def test_wait_for_path_scaled_idle_host_floors_at_base(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An idle host (load-per-core < 1) floors at base_secs unchanged --
    pinning the no-regression property that every rewired call site stays
    byte-identical to the fixed pin it replaces on an unloaded host.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (10.0, 10.0, 10.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    existing = tmp_path / "already-there"
    existing.touch()

    assert _wait_for_path_scaled(existing, 5) == 5


def test_wait_for_path_scaled_enforces_the_scaled_budget_not_the_base(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagation test -- the one property the return value alone cannot
    prove: a buggy implementation could return the scaled number but still
    pass the raw, unscaled base (or, for the second case below, a budget
    without extra_secs) through to _wait_for_path. Points at a path that
    never appears so the real enforced timeout is observable both via the
    raised message and via measured wall-clock.

    Deliberately sized at ~2s/~3s of real wall-clock (base_secs=1 x
    load-per-core 2.0 => scaled budget 2; plus extra_secs=1.0 => 3); a
    larger base would only make the suite slower without pinning anything
    further.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (64.0, 64.0, 64.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    missing = tmp_path / "never-appears"

    start = time.monotonic()
    with pytest.raises(AssertionError, match=r"Timed out after 2"):
        _wait_for_path_scaled(missing, 1)
    elapsed = time.monotonic() - start

    assert elapsed >= 2.0, (
        f"expected the SCALED budget (2s), not the 1s base, to be enforced; "
        f"only waited {elapsed:.2f}s"
    )

    # extra_secs must reach _wait_for_path too, not just the return value --
    # a buggy impl could compute `scaled + extra_secs` for the return but
    # pass only `scaled` through to _wait_for_path, which the assertion
    # above alone (extra_secs defaults to 0.0 there) would not catch.
    start = time.monotonic()
    with pytest.raises(AssertionError, match=r"Timed out after 3"):
        _wait_for_path_scaled(missing, 1, extra_secs=1.0)
    elapsed = time.monotonic() - start

    assert elapsed >= 3.0, (
        f"expected the SCALED budget + extra_secs (3s) to be enforced; "
        f"only waited {elapsed:.2f}s"
    )


def test_wait_for_path_scaled_adds_extra_secs_unscaled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """extra_secs is added ON TOP of the scaled base, unscaled by load and
    exempt from the cap -- the one gate shape a bare (path, base_secs)
    signature cannot express:
    test_window_close_129_robust_to_delayed_trap_install's readyfile gate,
    which waits out a deliberately injected, wall-clock-fixed sleep (DELAY)
    on top of the load-dependent subprocess-startup chain. A `sleep 1.0` in
    a shell script takes 1.0s regardless of host load, so scaling it would
    inflate the budget for a component that provably does not stretch; and
    clamping it would silently eat a delay the test deliberately injected.

    Both cases use an already-existing path so the call returns instantly.
    """
    existing = tmp_path / "already-there"
    existing.touch()

    # Loaded host (load-per-core 2.0): extra_secs is added on top of the
    # scaled base, not folded into the scaling itself.
    monkeypatch.setattr(os, "getloadavg", lambda: (64.0, 64.0, 64.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    assert _wait_for_path_scaled(
        existing, 10, extra_secs=1.0
    ) == _load_scaled_grace(10, cap_secs=_READINESS_WAIT_CAP_SECS) + 1.0

    # Pathological host: the cap clamps only the scaled part; extra_secs
    # survives the clamp untouched. Mirrors
    # tests/scripts/test_drain_process_leak_isolation.py::TestLoadScaledGrace
    # ::test_it_clamps_to_the_cap one layer up.
    monkeypatch.setattr(os, "getloadavg", lambda: (3200.0, 3200.0, 3200.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    assert (
        _wait_for_path_scaled(existing, 10, extra_secs=1.0)
        == _READINESS_WAIT_CAP_SECS + 1.0
    )


def test_wait_for_path_scaled_cap_secs_override_widens_the_clamp(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cap_secs overrides _READINESS_WAIT_CAP_SECS per call site -- the knob
    test_window_close_129_robust_to_delayed_trap_install's readyfile gate
    relies on (cap_secs=60) to keep its loaded-host budget >= the two
    independently-capped _load_scaled_grace(5) halves it replaced. Pinned
    here at the policy layer so the override itself is tested once, rather
    than only implicitly through that call site. Mirrors
    tests/scripts/test_drain_process_leak_isolation.py::TestLoadScaledGrace
    ::test_it_clamps_to_the_cap one layer up.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (3200.0, 3200.0, 3200.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    existing = tmp_path / "already-there"
    existing.touch()

    # Default cap_secs still clamps at _READINESS_WAIT_CAP_SECS...
    assert _wait_for_path_scaled(existing, 10) == _READINESS_WAIT_CAP_SECS
    # ...but an explicit wider cap_secs clamps there instead.
    assert _wait_for_path_scaled(existing, 10, cap_secs=60) == 60


# ===========================================================================
# Task 4776: require_nonempty -- readiness gate must wait for CONTENT, not
# just the inode
# ===========================================================================
# DISTINCT failure mode from every _wait_for_path_scaled flake above: those
# all widened the TIMEOUT BUDGET (a bigger number). This one is a wrong
# PREDICATE -- `while not path.exists()` returns the instant the inode
# appears, but the two pidfile gates (test_window_close_yields_129_not_hang
# and test_window_close_129_robust_to_delayed_trap_install) immediately
# parse the file's content with `int(pidfile.read_text().strip())`. The
# terminal publishes the pidfile via a separate create-then-write, so under
# host contention the test can win the race against the write half and read
# an existing-but-empty file, crashing with ValueError instead of the
# intended AssertionError/timeout. Observed 2026-08-27 during task 4124's
# post-merge verify: `int('')` at test_spawn_claude.py:751.


def test_wait_for_path_require_nonempty_times_out_on_empty_file(
    tmp_path: pathlib.Path,
) -> None:
    """A file that exists but never gains content must still time out when
    require_nonempty=True -- proving the exists-only predicate (which would
    return instantly here) is not what's being exercised.
    """
    empty = tmp_path / "stays-empty"
    empty.touch()
    assert empty.exists() and empty.stat().st_size == 0

    start = time.monotonic()
    with pytest.raises(AssertionError, match=r"Timed out after 0\.3s"):
        _wait_for_path(empty, timeout=0.3, require_nonempty=True)
    elapsed = time.monotonic() - start

    assert elapsed >= 0.3, (
        f"expected the full 0.3s budget to be spent waiting for content, "
        f"only waited {elapsed:.2f}s"
    )


def test_wait_for_path_require_nonempty_waits_for_content_to_land(
    tmp_path: pathlib.Path,
) -> None:
    """The gate must not return the instant the (empty) inode appears --
    it must block until a subsequent write lands content, exactly like the
    real terminal's create-then-write pidfile publication.

    Reproduces the task-4776 race directly: the file is pre-created empty
    (winning the exists() race), and a background writer fills it in after
    a short, deterministic delay. require_nonempty=True must not return
    before that write happens.
    """
    pidfile = tmp_path / "leader.pid"
    pidfile.touch()  # pre-created empty, exactly like the losing race window

    WRITE_DELAY = 0.2

    writer = threading.Timer(WRITE_DELAY, lambda: pidfile.write_text("12345\n"))
    # Sampled BEFORE writer.start(), not after: Timer.start() blocks until
    # the child thread has begun bootstrapping, so sampling afterward lets
    # the timer's delay clock start ticking before ours does -- shrinking
    # the observed elapsed below WRITE_DELAY under scheduler contention and
    # self-inflicting exactly the kind of flake this file exists to
    # eliminate. Starting our clock first only ever makes elapsed LARGER,
    # which keeps the `elapsed >= WRITE_DELAY` assertion below sound instead
    # of racy.
    start = time.monotonic()
    writer.start()
    try:
        _wait_for_path(pidfile, timeout=5.0, require_nonempty=True)
        elapsed = time.monotonic() - start
    finally:
        writer.join()

    assert elapsed >= WRITE_DELAY, (
        f"returned after {elapsed:.2f}s, before the {WRITE_DELAY}s write "
        f"landed -- require_nonempty must wait for CONTENT, not just the "
        f"inode"
    )
    assert int(pidfile.read_text().strip()) == 12345


def test_wait_for_path_scaled_forwards_require_nonempty(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both production pidfile gates
    (test_window_close_yields_129_not_hang and
    test_window_close_129_robust_to_delayed_trap_install) reach
    require_nonempty=True through _wait_for_path_scaled, never through
    _wait_for_path directly -- so the two tests above, which call
    _wait_for_path directly, cannot catch a dropped forwarding (or a
    default of False re-hardcoded at the call site inside
    _wait_for_path_scaled). Mirrors the extra_secs-forwarding precedent in
    test_wait_for_path_scaled_enforces_the_scaled_budget_not_the_base:
    an argument must be proven to reach _wait_for_path itself, not just the
    return value.

    Idle-host load settings (mirroring
    test_wait_for_path_scaled_idle_host_floors_at_base) keep the budget
    floored at base_secs, so this stays fast and host-load-independent
    instead of scaling unpredictably. An exists-only predicate would return
    instantly on this existing-but-empty file; forwarding must make it
    time out instead.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (10.0, 10.0, 10.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    existing_empty = tmp_path / "empty"
    existing_empty.touch()

    start = time.monotonic()
    with pytest.raises(AssertionError, match="become non-empty"):
        _wait_for_path_scaled(existing_empty, 1, require_nonempty=True)
    elapsed = time.monotonic() - start

    assert elapsed >= 1.0, (
        f"expected the base_secs=1 budget to be spent waiting for content "
        f"(exists-only would have returned instantly); only waited "
        f"{elapsed:.2f}s"
    )


# ===========================================================================
# Task 3599: _spawn_run_budget -- load-scaled must-not-hang guard for _run_spawn
# ===========================================================================
# FIFTH recurrence of the fixed-timeout-vs-load-dependent-startup flake class
# in this file: task 2367 fixed-bumped a started-grace 1s/2s -> 3s/8s; task
# 2733 added _load_scaled_grace; task 3451 added _set_started_grace; task 3486
# added _wait_for_path_scaled for the readiness-gate family; task 3599 (here)
# covers the whole-invocation wall-clock channel -- the `timeout` _run_spawn
# hands to subprocess.run. Observed instance:
# test_genuine_launcher_failure_yields_127[xterm] raising
# subprocess.TimeoutExpired after a fixed 15s in merge worktree
# _merge-dd5a8aa6 (escalation esc-3495-1, archived log
# data/verify-logs/3495/attempt-1.scripts.test-20260803T151949_260976Z.log)
# while passing in isolation.


def test_spawn_run_cap_leaves_headroom_inside_governing_timeout() -> None:
    """_SPAWN_RUN_CAP_SECS must leave headroom inside the governing
    --timeout=300 (scripts/orchestrator.yaml's test_command key) even
    stacked with one _wait_for_path_scaled readiness gate -- the worst-case
    single-test composition _run_sibling_capture_spawn,
    test_sibling_mode_is_fire_and_forget, and
    test_sibling_mode_foreground_emulator_is_fire_and_forget each exercise
    (a _run_spawn call followed by a _wait_for_path_scaled call).

    Deliberately just this one static invariant between the two module-
    level constants, no monkeypatching: the scale/floor/clamp arithmetic
    _spawn_run_budget delegates to is already pinned by
    tests/scripts/test_drain_process_leak_isolation.py::TestLoadScaledGrace,
    and _spawn_run_budget's own
    forwarding of it is pinned against real subprocess.run calls by the
    test_run_spawn_* family below -- re-deriving that arithmetic a third
    time here would be pure duplication (task 3599 amendment; a prior
    revision of this test file had three test_spawn_run_budget_* tests
    doing exactly that).
    """
    assert _SPAWN_RUN_CAP_SECS + _READINESS_WAIT_CAP_SECS < 300


def _capture_run_timeout(
    monkeypatch: pytest.MonkeyPatch, invoke: Callable[[], object]
) -> float:
    """Call *invoke* with subprocess.run monkeypatched to a no-op stub that
    records the `timeout` kwarg it was handed, so the load-scaling policy
    is pinned as runtime behaviour (the actual argument subprocess.run
    receives) without ever launching a real subprocess or sleeping.
    """
    captured: dict[str, float] = {}

    def _fake_run(argv, **kw):
        captured["timeout"] = kw["timeout"]
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    invoke()
    assert "timeout" in captured, (
        f"{invoke!r} never called subprocess.run, so there is no bound to capture"
    )
    return captured["timeout"]


def _capture_spawn_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, **kwargs
) -> float:
    """The `timeout` a bare _run_spawn call with *kwargs* hands subprocess.run."""
    return _capture_run_timeout(monkeypatch, lambda: _run_spawn({}, tmp_path, **kwargs))


def test_run_spawn_scales_its_timeout_under_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A fixed wall-clock bound races a host-load-dependent startup chain --
    observed as test_genuine_launcher_failure_yields_127[xterm] timing out
    at a fixed 15s under merge-verify contention. The default `timeout=30`
    _run_spawn hands to subprocess.run must itself be load-adaptive, not a
    fixed 30, so every one of the ~20 call sites on the bare default is
    covered by a single fix.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (96.0, 96.0, 96.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    timeout = _capture_spawn_timeout(monkeypatch, tmp_path)
    assert timeout == _spawn_run_budget(30) == 90


def test_run_spawn_explicit_timeout_is_a_scaled_base_not_a_fixed_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """An explicit `timeout=` argument is treated as a BASE routed through
    _spawn_run_budget, not a ceiling -- so a caller that dialed down its
    bound (e.g. the old timeout=15 at the reported flake site) still gets
    load protection instead of racing the same fixed pin under contention.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (96.0, 96.0, 96.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    timeout = _capture_spawn_timeout(monkeypatch, tmp_path, timeout=20)
    assert timeout == _spawn_run_budget(20) == 60


def test_run_spawn_idle_host_timeout_is_byte_identical(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The no-regression guarantee for every existing call site: on an idle
    host (load-per-core < 1), both the default and an explicit timeout
    reach subprocess.run completely unchanged. Passes both before and
    after step-4 -- intentionally; this is the no-regression guard, not a
    RED test.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (10.0, 10.0, 10.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    assert _capture_spawn_timeout(monkeypatch, tmp_path) == 30
    assert _capture_spawn_timeout(monkeypatch, tmp_path, timeout=10) == 10


def test_run_spawn_scale_timeout_false_forwards_base_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """scale_timeout=False forwards `timeout` unscaled: the opt-out the
    grace + sleep + margin sites rely on, whose budget is already
    load-scaled and must not be scaled a second time. Pinned as a contract
    here rather than left as an undocumented convention, so a future edit
    to _run_spawn cannot silently drop it.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (96.0, 96.0, 96.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    timeout = _capture_spawn_timeout(
        monkeypatch, tmp_path, scale_timeout=False, timeout=10
    )
    assert timeout == 10


def test_no_emulator_spawn_bound_is_load_scaled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """rc==126 is load-insensitive, but reaching it under contention is not:
    esc-7143-3 saw this 0.05s-idle path cross a fixed 10s bound at 10.6s
    and 10.7s. So the 126 sites take the same load-scaled must-not-hang
    bound as every other _run_spawn site.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (96.0, 96.0, 96.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    bound = _capture_run_timeout(
        monkeypatch, lambda: _run_spawn_without_emulator(tmp_path)
    )
    assert bound == _capture_spawn_timeout(monkeypatch, tmp_path)


# ===========================================================================
# Task 3451: _set_started_grace -- shared started-grace policy for the
# "must NOT be flagged failed-to-start" test family
# ===========================================================================
# Third recurrence of a started-grace flake in this file (task 2367 bumped a
# fixed 1s/2s -> 3s/8s; task 2733 added _load_scaled_grace above but missed
# wiring test_normal_spawn_exit0_not_flagged to it, leaving it pinned at a
# fixed "2" against a 90s production default -- skills/spawn/spawn-claude.sh:89).
# _set_started_grace both computes the load-scaled grace via
# _load_scaled_grace AND writes it into env["SPAWN_STARTED_GRACE_SECS"], so
# the fix is deterministically unit-testable here -- assert the returned int
# and the string that landed in env -- instead of requiring a forbidden
# source-grepping meta-test to prove call sites were rewired.


def test_set_started_grace_writes_env_matching_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_set_started_grace delegates to _load_scaled_grace and writes the
    identical value into env["SPAWN_STARTED_GRACE_SECS"] as a string.

    The floor/scale/cap arithmetic itself is already pinned four ways by
    tests/scripts/test_drain_process_leak_isolation.py::TestLoadScaledGrace
    (idle/scale/clamp/error-safe);
    re-deriving that same arithmetic here through _set_started_grace would
    just be duplicate coverage of task 2733's tests. The only contract that
    is genuinely new at this layer is that _set_started_grace's return
    value and the string it writes into env agree -- so this test uses
    _load_scaled_grace itself as the oracle rather than hardcoding an
    expected number, on an IDLE host (load-per-core < 1) where
    _load_scaled_grace floors at the bare base unchanged.

    That idle-host floor is also where _NOT_FLAGGED_GRACE_BASE_SECS's own
    value must clear the parent script's measured happy-path startup
    latency -- not just be a low fixed number. MEASURED, not guessed: on
    this host (nproc 32, /proc/loadavg 212 => load-per-core 6.6) three runs
    of the normal fast spawn shape (delay=0, grace=2, foreground xterm,
    fake claude exiting 0) took 2.13s / 3.10s / 4.71s wall -- the whole
    observed range sits ABOVE the old 2s pin, which is the complete
    explanation of the reported flake in test_normal_spawn_exit0_not_flagged
    (registry status intermittently failed-to-start instead of exited). A
    floor of 8s clears the 4.71s worst case with a 1.7x margin, before any
    load scaling multiplies on top of it.
    """
    monkeypatch.setattr(os, "getloadavg", lambda: (10.0, 10.0, 10.0))
    monkeypatch.setattr(os, "cpu_count", lambda: 32)

    env: dict[str, str] = {}
    grace = _set_started_grace(env)

    assert grace == _load_scaled_grace(_NOT_FLAGGED_GRACE_BASE_SECS, cap_secs=60)
    assert env["SPAWN_STARTED_GRACE_SECS"] == str(grace)
    assert _NOT_FLAGGED_GRACE_BASE_SECS >= 8, (
        "must-not-be-flagged started-grace floor must clear the measured "
        f"worst-case happy-path spawn latency (4.71s at load-per-core 6.6); "
        f"got {_NOT_FLAGGED_GRACE_BASE_SECS}"
    )


def test_transcript_appearance_suppresses_flag(tmp_path: pathlib.Path) -> None:
    """A fresh transcript file must suppress the failed-to-start flag.

    Proves the transcript detector is load-bearing. Uses a DETACHING launcher
    (custom-term, routing through resolve_detached's launch_rc==0 branch --
    the incident path) whose fake claude writes a transcript file under
    $CLAUDE_PROJECTS_DIR/<enc>/ the moment it starts, then sleeps a fixed 8s
    before exiting and letting $inner write the sentinel -- so the
    transcript evidence is available from t~0, long before the sentinel can
    possibly exist, and _started_watchdog (which polls continuously and
    returns on first evidence) observes only the transcript. <enc> is COMPUTED
    by session_records.encode_cwd (the canonical: every '/', '.' and '_' maps
    to '-', case preserved) rather than restated in prose or hand-copied here
    -- see the comment at the assignment below for why.

    Grace is load-adaptive via _set_started_grace (task 3451), which shares
    one policy across all three must-not-be-flagged sites in this file.
    Originally task 2733's bare _load_scaled_grace(3) -- but a base of 3s
    was ALSO below the measured 4.71s worst-case happy-path chain latency
    (load-per-core 6.6), leaving residual exposure at low-but-nonzero load.
    Under merge-verify xdist contention the fake launcher->claude->transcript
    startup chain can take longer than any fixed margin -- this is the THIRD
    recurrence of this exact flake (task 2367 already bumped the fixed value
    1s/2s -> 3s/8s six days before task 2733's fix, which task 3451 now
    supersedes here).

    The fake-claude sleep stays FIXED at 8s, decoupled from the now-larger
    grace: the only validity requirement is that the exit sentinel lands
    AFTER the transcript evidence appears, and since the transcript file
    persists once written (and the watchdog polls continuously within the
    grace window), a fixed modest sleep keeps the sentinel strictly after
    evidence while keeping the happy path fast (runs ~startup+sleep, not
    ~startup+grace). The outer _run_spawn timeout is grace-relative
    (grace + sleep + margin) so the same load that enlarges grace cannot
    convert a 144-flake into a subprocess-TimeoutExpired flake.
    """
    bin_dir = _make_bin_dir(tmp_path)

    # THE canonical encoder, not a hand-copied expression. A local
    # str.replace chain here is a mirror of the code under test, so it moves in
    # lockstep with a bug in that code and can never detect one -- exactly how
    # the missing '_' -> '-' rule survived a fully green suite (task 3272).
    # encode_cwd is itself pinned to hard-coded real on-disk dir names by
    # test_legibility_inventory.py's TestEncoderLockstep, so calling it gives
    # this fixture a real oracle transitively. (A hard-coded literal, the
    # strongest option, is not available: tmp_path is generated per run.)
    enc = session_records.encode_cwd(str(tmp_path))

    # Fake claude: write the transcript file immediately (mirroring a real
    # Claude Code session creating ~/.claude/projects/<enc>/*.jsonl the moment
    # it starts), then sleep a fixed 8s before exiting -- the transcript
    # lands at t~0, long before the sentinel can exist, so only the
    # transcript probe (not the sentinel) can suppress the flag.
    claude = bin_dir / "claude"
    claude.write_text(
        "#!/usr/bin/env bash\n"
        f'mkdir -p "$CLAUDE_PROJECTS_DIR/{enc}"\n'
        f'touch "$CLAUDE_PROJECTS_DIR/{enc}/session.jsonl"\n'
        "sleep 8\n"
        "exit 0\n"
    )
    claude.chmod(0o755)

    pidfile = tmp_path / "leader.pid"
    _write_detaching_terminal(bin_dir, "custom-term", pidfile)

    env = _base_env(bin_dir, "custom-term")
    grace = _set_started_grace(env)

    # scale_timeout=False (task 3599 amendment): `grace` is already
    # load-scaled (_set_started_grace delegates to _load_scaled_grace), so
    # routing grace + 8 + 6 through _spawn_run_budget would scale an
    # already-scaled number a second time -- e.g. at load-per-core 3.0,
    # grace=24 and the sum 38 would become ceil(38*3)=114, discarding this
    # margin's own derivation instead of honoring it.
    result = _run_spawn(env, tmp_path, timeout=grace + 8 + 6, scale_timeout=False)

    stderr = result.stderr.decode()
    assert result.returncode == 0, (
        f"Expected exit 0 (transcript evidence must suppress the flag), "
        f"got {result.returncode}\nstderr: {stderr}"
    )
    assert result.returncode != 144, (
        f"transcript evidence must suppress EXIT_FAILED_TO_START, got 144\n"
        f"stderr: {stderr}"
    )
    assert "failed-to-start" not in stderr.lower(), (
        f"transcript evidence must suppress the loud failed-to-start line, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.EXITED, (
        f"expected registry status exited, got {record.status}"
    )


def test_foreground_claude_descendant_suppresses_flag_without_transcript(
    tmp_path: pathlib.Path,
) -> None:
    """A live foreground `claude` descendant with NO transcript must suppress
    the flag -- exercises _payload_claude_alive as the LOAD-BEARING
    evidence (the only positive signal available on this path).

    Uses a FOREGROUND launcher (xterm) whose fake claude writes no transcript
    at all under $CLAUDE_PROJECTS_DIR, but stays alive (sleeping) for a fixed
    6s before exiting -- so the watchdog observes it as a live child of the
    payload shell long before it exits, regardless of grace. The
    non-descendant lanes are covered by
    test_live_claude_without_transcript_is_not_flagged_when_payload_is_not_the_launchers_descendant.

    Grace is load-adaptive via _set_started_grace (task 3451), the same
    policy as test_transcript_appearance_suppresses_flag. Originally task
    2733's bare _load_scaled_grace(2) -- but a base of 2s was ALSO below
    the measured 4.71s worst-case happy-path chain latency (load-per-core
    6.6), leaving residual exposure at low-but-nonzero load. All three
    must-not-be-flagged sites in this file now share one policy.

    The fake-claude sleep stays FIXED at 6s, decoupled from the now-larger
    grace: the only validity requirement is that the exit sentinel lands
    AFTER _payload_claude_alive observes the live claude, and since
    the 6s live window hugely exceeds the watchdog's 0.25s poll interval (and
    the watchdog polls continuously within the grace window), a fixed modest
    sleep keeps the sentinel strictly after evidence while keeping the happy
    path fast. The outer _run_spawn timeout is grace-relative
    (grace + sleep + margin) so the same load that enlarges grace cannot
    convert a 144-flake into a subprocess-TimeoutExpired flake.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_foreground_terminal(bin_dir, "xterm")

    # Fake claude: writes NO transcript anywhere, just stays alive (sleeping)
    # for a fixed 6s before exiting -- so only _payload_claude_alive (not
    # the transcript probe) can suppress the flag.
    claude = bin_dir / "claude"
    claude.write_text("#!/usr/bin/env bash\nsleep 6\nexit 0\n")
    claude.chmod(0o755)

    env = _base_env(bin_dir, "xterm")
    grace = _set_started_grace(env)

    # scale_timeout=False (task 3599 amendment): `grace` is already
    # load-scaled (_set_started_grace delegates to _load_scaled_grace), so
    # a second pass through _spawn_run_budget would double-count contention
    # -- see the identical rationale on the transcript-evidence test above.
    result = _run_spawn(env, tmp_path, timeout=grace + 6 + 6, scale_timeout=False)

    stderr = result.stderr.decode()
    assert result.returncode == 0, (
        f"Expected exit 0 (live claude descendant must suppress the flag), "
        f"got {result.returncode}\nstderr: {stderr}"
    )
    assert result.returncode != 144, (
        f"a live claude descendant (no transcript yet) must suppress "
        f"EXIT_FAILED_TO_START, got 144\nstderr: {stderr}"
    )
    assert "failed-to-start" not in stderr.lower(), (
        f"live claude descendant must suppress the loud failed-to-start "
        f"line, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.EXITED, (
        f"expected registry status exited, got {record.status}"
    )


def _write_server_owned_waiting_terminal(
    bin_dir: pathlib.Path, name: str, pidfile: pathlib.Path
) -> None:
    """Write a fake ``gnome-terminal --wait`` whose payload a server owns.

    The payload is double-forked and orphaned under setsid, so it is never a
    descendant of spawn-claude.sh (gnome-terminal-server owns it in real
    life), while this client blocks until the payload exits and then exits 0.
    """
    script = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        while [[ $# -gt 0 ]]; do
          if [[ "$1" == "bash" ]]; then
            break
          fi
          shift
        done
        ( setsid env --default-signal=HUP,TERM "$@" >/dev/null 2>&1 & echo $! > {pidfile!s} )
        while kill -0 "$(cat {pidfile!s})" 2>/dev/null; do sleep 0.1; done
        exit 0
    """)
    p = bin_dir / name
    p.write_text(script)
    p.chmod(0o755)


@pytest.mark.parametrize(
    "lane", ["tmux", "konsole", "custom-term", "gnome-terminal", "mac-terminal"]
)
def test_live_claude_without_transcript_is_not_flagged_when_payload_is_not_the_launchers_descendant(
    tmp_path: pathlib.Path, lane: str,
) -> None:
    """A live claude with no transcript yet (e.g. held at the workspace-trust
    dialog) must not be flagged failed-to-start on a lane whose payload is
    owned by a server or orphaned rather than descended from the launcher.

    Task 7943 measured the defect: the process probe anchored on the
    launcher's own $$, so tmux, konsole and a custom launcher exited a false
    144, and gnome-terminal printed a false FAILED-TO-START line.
    mac-terminal is the one lane that runs the payload from a tmpscript
    rather than ``bash -c``.
    """
    bin_dir = _make_bin_dir(tmp_path)
    if lane == "tmux":
        _write_fake_tmux(bin_dir, tmp_path / "tmux_used")
        terminal_name = "xterm"
    elif lane == "gnome-terminal":
        _write_server_owned_waiting_terminal(bin_dir, lane, tmp_path / "payload.pid")
        terminal_name = lane
    elif lane == "mac-terminal":
        _write_fake_open(bin_dir, tmp_path / "open_argv")
        terminal_name = lane
    else:
        _write_detaching_terminal(bin_dir, lane, tmp_path / "leader.pid")
        terminal_name = lane

    env = _sentinel_test_env(bin_dir, terminal_name, tmp_path)
    if lane == "tmux":
        env["CLAUDE_SPAWN_BACKEND"] = "tmux"
        env["CLAUDE_SPAWN_PROJECT"] = "proj"
    grace = _set_started_grace(env)

    # No transcript, and no `exec`, so the process keeps its claude argv and
    # stays alive past the started-grace deadline.
    claude = bin_dir / "claude"
    claude.write_text(f"#!/usr/bin/env bash\nsleep {grace + 4}\nexit 0\n")
    claude.chmod(0o755)

    # scale_timeout=False: `grace` is already load-scaled (task 3599).
    result = _run_spawn(
        env, tmp_path, timeout=2 * grace + 4 + 10, scale_timeout=False
    )

    stderr = result.stderr.decode()
    assert result.returncode == 0, (
        f"expected claude's own exit 0 on the {lane} lane, got "
        f"{result.returncode}\nstderr: {stderr}"
    )
    assert "failed-to-start" not in stderr.lower(), (
        f"a live claude on the {lane} lane must not be flagged, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record = session_records.SessionRecord.from_json(
        _find_one_record(fleet_root).read_text()
    )
    assert record.status == session_records.Status.EXITED, (
        f"expected registry status exited, got {record.status}"
    )
    assert record.exit_code == 0

    leftover = list((tmp_path / "spawntmp").glob("spawn-claude-*.pid"))
    assert not leftover, f"the launcher must remove its payload pidfile: {leftover}"


def test_tmux_lane_payload_that_never_runs_is_still_flagged(
    tmp_path: pathlib.Path,
) -> None:
    """A tmux window whose payload never runs must still be flagged
    failed-to-start: a genuinely absent claude leaves no evidence at all.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, 0)
    _write_fake_tmux(bin_dir, tmp_path / "tmux_used", run_payload=False)

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"
    # Load-insensitive, as in test_failed_to_start_detected_on_detached_exit0:
    # no evidence can ever appear, so the pin only bounds the wait.
    env["SPAWN_STARTED_GRACE_SECS"] = "2"

    result = _run_spawn(env, tmp_path, timeout=20)

    stderr = result.stderr.decode()
    assert result.returncode == 144, (
        f"expected exit 144 (EXIT_FAILED_TO_START), got {result.returncode}\n"
        f"stderr: {stderr}"
    )
    assert "failed-to-start" in stderr.lower(), (
        f"expected a loud failed-to-start line on stderr, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record = session_records.SessionRecord.from_json(
        _find_one_record(fleet_root).read_text()
    )
    assert record.status == session_records.Status.FAILED_TO_START, (
        f"expected registry status failed-to-start, got {record.status}"
    )


def test_foreground_launcher_failure_prefers_127_over_started_grace_race(
    tmp_path: pathlib.Path,
) -> None:
    """A foreground genuine launcher failure must yield 127 even when the
    caller has set SPAWN_STARTED_GRACE_SECS well below SPAWN_LAUNCH_GRACE_SECS.

    Regression guard for the review finding on resolve_foreground: the
    started-watchdog runs concurrently with _wait_sentinel_grace, and with a
    started-grace shorter than the launch-grace it reliably flags
    failed-to-start (writes fts_marker) well before _wait_sentinel_grace's
    own deadline elapses -- both timers are driven by the exact same root
    cause (the payload never ran), so this is deterministic, not a coin
    flip. resolve_foreground must still report the pre-existing, more
    specific 127 launcher-failure verdict in that case, not let a
    same-cause 144 win a race it happens to reach first.

    Uses a large gap (1s started-grace vs 5s launch-grace) so the watchdog's
    worst-case flag time (just under 2s, per the whole-second `date +%s`
    truncation noise documented elsewhere in this file) lands comfortably
    before _wait_sentinel_grace's ~4-5s deadline -- eliminating scheduling
    jitter as a source of flakiness.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)

    # Fake FOREGROUND terminal that exits immediately with rc=1, never running
    # the payload (so no sentinel is ever written) -- the same
    # genuine-launcher-failure shape as test_genuine_launcher_failure_yields_127,
    # now deliberately racing a misconfigured started-grace.
    fail_term = bin_dir / "xterm"
    fail_term.write_text("#!/usr/bin/env bash\nexit 1\n")
    fail_term.chmod(0o755)

    env = _base_env(bin_dir, "xterm")
    env["SPAWN_LAUNCH_GRACE_SECS"] = "5"
    # Task 3451 audit: deliberately NOT routed through _set_started_grace.
    # Here the SHORT grace IS the premise -- it must stay well below the
    # SPAWN_LAUNCH_GRACE_SECS="5" set on the line above, and load-scaling a
    # base of 1 (via _set_started_grace or _load_scaled_grace) could exceed
    # 5 under contention, inverting the exact 127-vs-144 ordering this test
    # exists to pin. This is the opposite family from _set_started_grace's
    # must-not-fire tests: here the flag firing fast is fine, so long as
    # resolve_foreground's 127 verdict still wins the race.
    env["SPAWN_STARTED_GRACE_SECS"] = "1"

    result = _run_spawn(env, tmp_path, timeout=20)
    assert result.returncode == 127, (
        f"Foreground launcher failure must yield 127 even when "
        f"SPAWN_STARTED_GRACE_SECS <= SPAWN_LAUNCH_GRACE_SECS, "
        f"got {result.returncode}\nstderr: {result.stderr.decode()}"
    )


def test_normal_spawn_exit0_not_flagged(tmp_path: pathlib.Path) -> None:
    """A normal, fast-exiting spawn must never be flagged failed-to-start.

    Regression guard (task's "a normal spawn is NOT flagged" requirement):
    locks that the started-watchdog's sentinel short-circuit means an
    ordinary fast session is never flagged, even while the started-grace
    watchdog is running concurrently in the background. Already green after
    step-2 (the sentinel check alone satisfies it) -- this pins the contract
    before step-4 adds more evidence probes.

    Task 3451: fixes a load-sensitive flake from pinning
    SPAWN_STARTED_GRACE_SECS to a fixed "2" against a 90s production
    default. Under merge-verify contention the parent's own
    launcher->claude->sentinel chain outran the fixed 2s window while all
    three watchdog probes (sentinel, transcript, live claude descendant)
    were still empty, so the watchdog overwrote the registry record with
    failed-to-start AFTER the parent had already written exited, and
    _cleanup (skills/spawn/spawn-claude.sh:107) then killed the watchdog
    before its stderr echo -- which is exactly why the reported failure
    showed registry=failed-to-start with a CLEAN stderr: it passed the
    "failed-to-start" not in stderr assertion below and failed only the
    final registry-status assertion. Now uses _set_started_grace, the same
    load-adaptive policy as the sibling must-not-be-flagged tests, with a
    grace-relative _run_spawn timeout so the same load that enlarges the
    grace cannot convert this into a subprocess.TimeoutExpired flake
    instead.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    grace = _set_started_grace(env)

    # scale_timeout=False (task 3599 amendment): `grace` is already
    # load-scaled (_set_started_grace delegates to _load_scaled_grace) --
    # see the identical double-scaling rationale on the two must-not-be-
    # flagged tests above.
    result = _run_spawn(env, tmp_path, timeout=grace + 20, scale_timeout=False)

    stderr = result.stderr.decode()
    assert result.returncode == 0, (
        f"Expected exit 0 (normal spawn), got {result.returncode}\nstderr: {stderr}"
    )
    assert "failed-to-start" not in stderr.lower(), (
        f"a normal spawn must never be flagged failed-to-start, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.EXITED, (
        f"expected registry status exited, got {record.status}"
    )


# ===========================================================================
# task-2287 (Attention Rail T5): spawn result-handback protocol
# ===========================================================================
# Exit codes are demoted to liveness-only; the semantic outcome channel is an
# explicit result.md written by the spawned session into its own session-
# registry record dir. spawn-claude.sh exports CLAUDE_SPAWN_RESULT_FILE
# (derived from SESSION_RECORD_DIR, byte-identical to the record's own
# result_file) and appends a prompt trailer pointing the session at it.


def test_spawn_exports_result_file_and_session_writes_it(
    tmp_path: pathlib.Path,
) -> None:
    """The spawned session must be able to write its outcome to
    $CLAUDE_SPAWN_RESULT_FILE, landing exactly at the session record's own
    result_file path.

    RED today: CLAUDE_SPAWN_RESULT_FILE is not exported into $inner, so the
    fake claude's write falls through to /dev/null and no file lands at the
    record's result_file path.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude_writing_result(bin_dir)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())

    expected_result_file = str(record_path.parent / "result.md")
    assert record.result_file == expected_result_file, (
        f"expected record.result_file == {expected_result_file}, "
        f"got {record.result_file}"
    )
    assert record.result_file is not None  # narrows str | None for the type checker

    result_file = pathlib.Path(record.result_file)
    assert result_file.is_file(), (
        f"expected a result.md written to {result_file} by the session"
    )
    assert "outcome: done" in result_file.read_text()


def test_spawn_appends_result_handback_trailer_to_prompt(
    tmp_path: pathlib.Path,
) -> None:
    """spawn-claude.sh must append a result-handback trailer to the prompt,
    pointing the spawned session at its own session record's result_file.

    Uses skip_perms="false" (the default baked into _run_spawn) so $flags is
    empty and $1 is exactly the prompt string spawn-claude.sh assembled --
    letting this test inspect the literal string claude received.

    RED today: no trailer is appended, so the captured prompt equals the
    bare original ("test prompt") with no result_file path anywhere in it.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_prompt.txt"
    _write_fake_claude_capturing_prompt(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.result_file, "expected a populated result_file on the record"

    captured_prompt = capture_file.read_text()
    assert "test prompt" in captured_prompt, (
        f"expected the original prompt to survive in the captured prompt, "
        f"got:\n{captured_prompt}"
    )
    assert record.result_file in captured_prompt, (
        f"expected a result-handback trailer referencing "
        f"{record.result_file!r} to be appended to the prompt, "
        f"got:\n{captured_prompt}"
    )


def test_spawn_fail_soft_skips_result_handback_when_registry_faults(
    tmp_path: pathlib.Path,
) -> None:
    """A forced registry-write failure must cleanly skip the ENTIRE
    result-handback protocol -- no env export, no prompt trailer, no bogus
    result.md anywhere -- while leaving the pre-existing exit-code contract
    and the loud registry-fault stderr line untouched.

    Green-on-arrival guard (matches test_spawn_fail_soft_on_unwritable_fleet_root's
    precedent): steps 2/4/6 already gate the result_file, the env export, and
    the prompt trailer on a non-empty CLAUDE_SPAWN_RESULT_FILE, and
    SESSION_RECORD_DIR is empty whenever the registry `launching` write
    faults, so this should already pass without further implementation
    changes. Locks the fail-soft contract before any future change to the
    result-handback wiring.

    Also captures the literal prompt claude received (via
    _write_fake_claude_capturing_prompt_and_writing_result) and asserts it
    is byte-identical to the bare original -- directly locking the "no
    prompt trailer" half of the contract instead of leaving it implied by
    the gating logic alone.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_prompt.txt"
    _write_fake_claude_capturing_prompt_and_writing_result(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_SELF_EXIT"] = "1"

    # Shadow _base_env's CLAUDE_FLEET_ROOT with one that can never be created:
    # a path nested UNDER a pre-existing regular file (same trick as
    # test_spawn_fail_soft_on_unwritable_fleet_root).
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("i am a regular file, not a directory\n")
    env["CLAUDE_FLEET_ROOT"] = str(blocker / "fleet")

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, (
        f"a result-file allocation failure must never change the exit-code "
        f"contract: expected 0 (the session's own code), got "
        f"{result.returncode}\nstderr: {result.stderr.decode()}"
    )

    stderr = result.stderr.decode()
    assert "session_registry" in stderr and "failed" in stderr, (
        f"expected a loud registry-fault line on the spawn's stderr, got:\n{stderr}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    assert not fleet_root.exists(), (
        f"no record dir should have been created under an unwritable fleet "
        f"root, but {fleet_root} exists"
    )
    assert not list(tmp_path.rglob("result.md")), (
        "no result.md should be created anywhere when the registry write faults"
    )

    captured_prompt = capture_file.read_text()
    assert captured_prompt == "test prompt", (
        "expected NO result-handback trailer to be appended when the "
        "registry write faults -- the captured prompt must equal the bare "
        f"original with nothing appended, got:\n{captured_prompt!r}"
    )
    assert "result.md" not in captured_prompt, (
        f"expected no 'result.md' substring anywhere in the prompt claude "
        f"received, got:\n{captured_prompt!r}"
    )


# ===========================================================================
# trailer: outcome vocabulary, checkpoint, /reflect, self-exit
# ===========================================================================
_FAKE_SESSION_ID = "fake-session-7179"


def _spawn_capturing_prompt(tmp_path: pathlib.Path) -> str:
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_prompt.txt"
    _write_fake_claude_capturing_prompt(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    result = _run_spawn(_base_env(bin_dir, "xterm"), tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    return capture_file.read_text()


def _write_fake_claude_obeying_exit_marker(
    bin_dir: pathlib.Path, prompt_file: pathlib.Path, env_file: pathlib.Path,
) -> None:
    """A fake ``claude`` that captures its prompt and environment, then runs
    any prompt line ending in ``/exit-requested"`` the way the session's Bash
    tool would: as written, with its own ``CLAUDE_CODE_SESSION_ID`` set.
    """
    p = bin_dir / "claude"
    p.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        printf %s "$1" > {prompt_file!s}
        env -0 > {env_file!s}
        while IFS= read -r line; do
          case "$line" in
            *'/exit-requested"') CLAUDE_CODE_SESSION_ID={_FAKE_SESSION_ID} bash -c "$line" ;;
          esac
        done <<< "$1"
        exit 0
    """))
    p.chmod(0o755)


def _trailer_header_fields(prompt: str) -> dict[str, str]:
    fenced_blocks = re.split(r"^---$", prompt, flags=re.MULTILINE)
    headers = [block.strip() for block in fenced_blocks if block.lstrip("\n").startswith("outcome: ")]
    assert len(headers) == 1, fenced_blocks
    return dict(line.split(": ", 1) for line in headers[0].splitlines())


def test_trailer_outcome_line_mirrors_result_outcomes(tmp_path: pathlib.Path) -> None:
    captured = _spawn_capturing_prompt(tmp_path)

    spelled = tuple(_trailer_header_fields(captured)["outcome"].split("|"))
    assert spelled == session_records.RESULT_OUTCOMES


def test_trailer_asks_for_a_checkpoint_outcome_and_reflect(tmp_path: pathlib.Path) -> None:
    captured = _spawn_capturing_prompt(tmp_path)

    after_exit_clause = " ".join(captured[captured.index("must never block your normal exit"):].split())
    assert "outcome: in-progress" in after_exit_clause
    assert "/reflect" in after_exit_clause


@pytest.mark.parametrize("backend", ["wm", "tmux"])
@pytest.mark.parametrize(("self_exit", "expected"), [
    (None, True), ("", True), ("true", True), ("1", True), ("0", False),
])
def test_self_exit_input_stamps_the_record_and_gates_the_marker_instruction(
    tmp_path: pathlib.Path, backend: str, self_exit: str | None, expected: bool,
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    prompt_file = tmp_path / "captured_prompt.txt"
    env_file = tmp_path / "captured_env.bin"
    tmux_used = tmp_path / "tmux_used"
    _write_fake_claude_obeying_exit_marker(bin_dir, prompt_file, env_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = backend
    if backend == "tmux":
        _write_fake_tmux(bin_dir, tmux_used)
        env["CLAUDE_SPAWN_PROJECT"] = "proj"
    if self_exit is not None:
        env["CLAUDE_SPAWN_SELF_EXIT"] = self_exit

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert tmux_used.exists() is (backend == "tmux")
    record_path = _find_one_record(pathlib.Path(env["CLAUDE_FLEET_ROOT"]))
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.self_exit is expected
    assert ("exit-requested" in prompt_file.read_text()) is expected
    marker = record_path.parent / session_records.EXIT_REQUESTED_FILENAME
    if expected:
        assert marker.read_text() == _FAKE_SESSION_ID
    else:
        assert not marker.exists()
    child_namespace = _read_spawn_namespace(env_file)
    assert "CLAUDE_SPAWN_SELF_EXIT" not in child_namespace
    assert {"CLAUDE_SPAWN_SESSION_ID", "CLAUDE_SPAWN_RESULT_FILE"} <= child_namespace.keys()


# ===========================================================================
# Model selection: CLAUDE_SPAWN_MODEL forwards to `claude --model <value>`
# ===========================================================================
# The trivial, first-class way to pin the spawned session's model: an env var
# baked into the payload string alongside $flags, so it reaches claude even
# under daemon-owned emulators that don't inherit the caller's environment.
# Unset = no --model on the argv (inherit the spawner's default), keeping every
# existing caller byte-identical.


def _fake_claude_argv_capture_line(capture_file: pathlib.Path) -> str:
    """The single shell line that dumps a fake ``claude``'s argv, NUL-delimited,
    to *capture_file*.

    Factored out so the argv-only writer below and the full-environment writer
    used by the task-4015 tests (which captures argv *alongside* the
    environment, and so cannot simply call the argv-only writer -- both write
    the same ``bin_dir/claude`` path, and the second would overwrite the
    first) stay byte-identical in what they record.
    """
    return f'printf "%s\\0" "$@" > {shlex.quote(str(capture_file))}\n'


def _write_fake_claude_capturing_argv(
    bin_dir: pathlib.Path, capture_file: pathlib.Path
) -> None:
    """Write a fake ``claude`` that captures its full argv (NUL-delimited) to
    *capture_file*, then exits 0.

    NUL-delimited rather than newline-delimited on purpose: the prompt is a
    single argv element that may itself contain newlines (the result-handback
    trailer spawn-claude.sh appends is multi-line), so a NUL separator keeps
    argv boundaries unambiguous. Read back with ``_read_argv`` below.

    Lets a test inspect the exact flag list spawn-claude.sh assembled into
    ``$inner`` -- e.g. whether a ``--model <value>`` pair was spliced in, and
    that the prompt still survives as the final argument.
    """
    p = bin_dir / "claude"
    p.write_text(
        "#!/usr/bin/env bash\n"
        + _fake_claude_argv_capture_line(capture_file)
        + "exit 0\n"
    )
    p.chmod(0o755)


def _read_argv(capture_file: pathlib.Path) -> list[str]:
    """Read a NUL-delimited argv capture (see _write_fake_claude_capturing_argv),
    dropping the trailing empty element left by the final NUL terminator.
    """
    raw = capture_file.read_bytes().decode()
    parts = raw.split("\0")
    if parts and parts[-1] == "":
        parts.pop()
    return parts


def test_spawn_model_env_adds_model_flag(tmp_path: pathlib.Path) -> None:
    """CLAUDE_SPAWN_MODEL=<value> must splice ``--model <value>`` into the
    claude invocation, ahead of the prompt.

    Uses skip_perms="false" (the default baked into _run_spawn) so $flags is
    otherwise empty and the argv is exactly ``--model <value> <prompt>``.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_argv.txt"
    _write_fake_claude_capturing_argv(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_MODEL"] = "claude-fable-5"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    argv = _read_argv(capture_file)
    assert "--model" in argv, f"expected --model in the claude argv, got: {argv!r}"
    assert argv[argv.index("--model") + 1] == "claude-fable-5", (
        f"expected the model value to follow --model, got: {argv!r}"
    )
    # The prompt (plus the result-handback trailer) must still be the final
    # argument, unaffected by the flag.
    assert argv[-1].startswith("test prompt"), (
        f"expected the prompt to remain the final argv entry, got: {argv!r}"
    )


def test_spawn_no_model_env_omits_model_flag(tmp_path: pathlib.Path) -> None:
    """With CLAUDE_SPAWN_MODEL unset, no ``--model`` may appear on the argv --
    the spawned session inherits the spawner's default model (existing-caller
    behavior is byte-identical).
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_argv.txt"
    _write_fake_claude_capturing_argv(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env.pop("CLAUDE_SPAWN_MODEL", None)

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    argv = _read_argv(capture_file)
    assert "--model" not in argv, (
        f"expected NO --model on the argv when CLAUDE_SPAWN_MODEL is unset, "
        f"got: {argv!r}"
    )
    # The prompt (plus its result-handback trailer) is the ONLY argv entry.
    assert len(argv) == 1 and argv[0].startswith("test prompt"), (
        f"expected the prompt as the only argv entry, got: {argv!r}"
    )


def test_spawn_model_env_precedes_raw_claude_args(tmp_path: pathlib.Path) -> None:
    """A raw ``--model`` in CLAUDE_SPAWN_CLAUDE_ARGS is spliced AFTER the
    dedicated CLAUDE_SPAWN_MODEL one, so it is the last ``--model`` on the argv
    -- and claude uses the last ``--model`` it sees, letting the escape hatch
    override the dedicated var when a caller sets both.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_argv.txt"
    _write_fake_claude_capturing_argv(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_MODEL"] = "haiku"
    env["CLAUDE_SPAWN_CLAUDE_ARGS"] = "--model opus"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    argv = _read_argv(capture_file)
    model_idxs = [i for i, tok in enumerate(argv) if tok == "--model"]
    assert len(model_idxs) == 2, f"expected two --model flags, got: {argv!r}"
    # Dedicated var first, raw passthrough (the winner) last.
    assert argv[model_idxs[0] + 1] == "haiku", f"got: {argv!r}"
    assert argv[model_idxs[1] + 1] == "opus", f"got: {argv!r}"
    assert model_idxs[0] < model_idxs[1], f"got: {argv!r}"


# ===========================================================================
# CLAUDE_SPAWN_EFFORT: the reasoning effort, `claude --effort <level>`
# ===========================================================================
# The script keeps its own copy of the closed level set so the wm lane can
# reject a bad value without python3; parametrizing over
# spawn_effort.EffortLevel holds the two copies in lockstep.


def _spawn_capturing_argv(tmp_path: pathlib.Path, **inputs: str) -> list[str]:
    """claude's argv for a wm-lane spawn with *inputs* set."""
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_argv.txt"
    _write_fake_claude_capturing_argv(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env.update(inputs)

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    return _read_argv(capture_file)


@pytest.mark.parametrize("level", list(spawn_effort.EffortLevel))
def test_spawn_effort_env_adds_effort_flag(tmp_path: pathlib.Path, level: spawn_effort.EffortLevel) -> None:
    argv = _spawn_capturing_argv(tmp_path, CLAUDE_SPAWN_EFFORT=level.value)

    assert argv[:-1] == ["--effort", level.value], f"got: {argv!r}"
    assert argv[-1].startswith("test prompt"), f"got: {argv!r}"


def test_spawn_effort_flag_sits_between_the_model_and_raw_claude_args(tmp_path: pathlib.Path) -> None:
    argv = _spawn_capturing_argv(
        tmp_path, CLAUDE_SPAWN_MODEL="haiku", CLAUDE_SPAWN_EFFORT="xhigh", CLAUDE_SPAWN_CLAUDE_ARGS="--verbose"
    )

    assert argv[:-1] == ["--model", "haiku", "--effort", "xhigh", "--verbose"], f"got: {argv!r}"


@pytest.mark.parametrize("inputs", [{}, {"CLAUDE_SPAWN_EFFORT": ""}], ids=["unset", "empty"])
def test_spawn_unset_or_empty_effort_adds_no_effort_flag(tmp_path: pathlib.Path, inputs: dict[str, str]) -> None:
    argv = _spawn_capturing_argv(tmp_path, **inputs)

    assert "--effort" not in argv, f"got: {argv!r}"


@pytest.mark.parametrize("backend", ["wm", "tmux"])
def test_spawn_effort_reaches_claude_but_not_the_childs_environment(tmp_path: pathlib.Path, backend: str) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    env_file = tmp_path / "captured_env.bin"
    argv_file = tmp_path / "captured_argv.bin"
    tmux_used = tmp_path / "tmux_used"
    _write_fake_claude_dumping_full_env(bin_dir, env_file, argv_file)
    _write_foreground_terminal(bin_dir, "xterm")
    _write_fake_tmux(bin_dir, tmux_used)
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = backend
    if backend == "tmux":
        env["CLAUDE_SPAWN_PROJECT"] = "proj"
    env["CLAUDE_SPAWN_EFFORT"] = "xhigh"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert tmux_used.exists() is (backend == "tmux")
    argv = _read_argv(argv_file)
    assert argv[:-1] == ["--effort", "xhigh"], f"got: {argv!r}"
    assert "CLAUDE_SPAWN_EFFORT" not in _read_spawn_namespace(env_file)


@pytest.mark.parametrize("value", ["turbo", "XHIGH", "x-high"])
@pytest.mark.parametrize("backend", ["wm", "tmux", "t3"])
def test_unknown_effort_is_bad_usage_on_every_lane(t3_lane: _T3Lane, backend: str, value: str) -> None:
    tmux_used = t3_lane.tmp_path / "tmux_used"
    _write_fake_tmux(t3_lane.bin_dir, tmux_used)
    t3_lane.env["CLAUDE_SPAWN_BACKEND"] = backend
    t3_lane.env["CLAUDE_SPAWN_PROJECT"] = "proj"
    t3_lane.env["CLAUDE_SPAWN_EFFORT"] = value

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 2, f"stderr: {stderr}"
    assert f"CLAUDE_SPAWN_EFFORT='{value}'" in stderr
    assert not t3_lane.records(), "bad usage must write no session record"
    assert not t3_lane.calls(), "bad usage must precede every T3 call"
    assert not t3_lane.emulator_marker.exists() and not tmux_used.exists()


def _t3_sibling_with_effort(lane: _T3Lane, effort: str, model: str | None = "fable") -> _T3Lane:
    lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    lane.env["CLAUDE_SPAWN_EFFORT"] = effort
    lane.env.pop("CLAUDE_SPAWN_MODEL", None)
    if model is not None:
        lane.env["CLAUDE_SPAWN_MODEL"] = model
    return lane


def test_t3_lane_sends_the_effort_inside_the_model_selection(t3_lane: _T3Lane) -> None:
    lane = _t3_sibling_with_effort(t3_lane, "xhigh")

    result = lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    (launch,) = lane.started_threads()
    assert launch["modelSelection"] == {
        "instanceId": "claudeAgent", "model": "fable", "options": [{"id": "effort", "value": "xhigh"}],
    }


def test_t3_lane_refuses_an_effort_without_a_model_and_writes_no_record(t3_lane: _T3Lane) -> None:
    lane = _t3_sibling_with_effort(t3_lane, "xhigh", model=None)

    result = lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 145, f"stderr: {stderr}"
    assert "CLAUDE_SPAWN_EFFORT" in stderr and "CLAUDE_SPAWN_MODEL" in stderr
    assert not lane.records(), "a refused effort must precede the launching record"
    assert not lane.started_threads()


def test_t3_lane_fails_loudly_naming_a_running_thread_that_lacks_the_effort(t3_lane: _T3Lane) -> None:
    lane = _t3_sibling_with_effort(t3_lane, "xhigh")

    def launch_dropping_the_options(arguments: Mapping[str, Any]) -> ToolSuccess:
        reply = lane.answer_launch(arguments)
        selection = {key: value for key, value in reply.value["modelSelection"].items() if key != "options"}
        return ToolSuccess({**reply.value, "modelSelection": selection})

    lane.server.tool_replies["t3_thread_launch"] = launch_dropping_the_options

    result = lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 127, f"stderr: {stderr}"
    assert _T3_THREAD_ID in stderr and "'xhigh'" in stderr and "'none'" in stderr, stderr
    assert lane.record_dir() in stderr
    assert lane.record().status == session_records.Status.RUNNING


# ===========================================================================
# task-10752: CLAUDE_SPAWN_CLAUDE_BIN -- the executable the tmux and
# terminal-emulator lanes run in place of bare `claude`
# ===========================================================================
# The rule (one override variable per launch surface, empty counts as unset,
# no surface reads another's) lives in
# shared/src/shared/claude_executable.py::claude_executable; the script asks it
# by path. The fleet-wide CLAUDE_BINARY must never reroute a spawned session.


def _write_argv_capturing_executable(
    path: pathlib.Path, capture_file: pathlib.Path
) -> None:
    """Write an argv-capturing fake claude at an arbitrary *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/env bash\n"
        + _fake_claude_argv_capture_line(capture_file)
        + "exit 0\n"
    )
    path.chmod(0o755)


def _write_payload_recording_terminal(
    bin_dir: pathlib.Path, name: str, payload_file: pathlib.Path
) -> None:
    """A foreground fake terminal that records the ``$inner`` payload before running it."""
    p = bin_dir / name
    p.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        while [[ $# -gt 0 ]]; do
          if [[ "$1" == "bash" ]]; then
            printf '%s' "$3" > {shlex.quote(str(payload_file))}
            exec "$@"
          fi
          shift
        done
        exit 1
    """))
    p.chmod(0o755)


@pytest.mark.parametrize("terminal_name", ["gnome-terminal", "konsole"])
def test_spawn_claude_bin_override_runs_in_place_of_claude(
    tmp_path: pathlib.Path, terminal_name: str
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    path_claude_capture = tmp_path / "path_claude.bin"
    _write_fake_claude_capturing_argv(bin_dir, path_claude_capture)
    override = tmp_path / "pool" / "claude-pool"
    override_capture = tmp_path / "override.bin"
    _write_argv_capturing_executable(override, override_capture)
    _write_foreground_terminal(bin_dir, terminal_name)
    env = _base_env(bin_dir, terminal_name)
    env["CLAUDE_SPAWN_CLAUDE_BIN"] = str(override)

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert override_capture.exists(), "the CLAUDE_SPAWN_CLAUDE_BIN executable never ran"
    assert _read_argv(override_capture)[-1].startswith("test prompt")
    assert not path_claude_capture.exists(), "bare `claude` ran despite the override"


@pytest.mark.parametrize("override_value", [None, ""], ids=["unset", "empty"])
def test_spawn_without_claude_bin_override_runs_claude_from_path(
    tmp_path: pathlib.Path, override_value: str | None
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    path_claude_capture = tmp_path / "path_claude.bin"
    _write_fake_claude_capturing_argv(bin_dir, path_claude_capture)
    fleet_binary = tmp_path / "fleet-binary" / "claude"
    fleet_binary_capture = tmp_path / "fleet_binary.bin"
    _write_argv_capturing_executable(fleet_binary, fleet_binary_capture)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_BINARY"] = str(fleet_binary)
    if override_value is not None:
        env["CLAUDE_SPAWN_CLAUDE_BIN"] = override_value

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert path_claude_capture.exists(), "bare `claude` on PATH did not run"
    assert not fleet_binary_capture.exists(), "the spawn lane ran the fleet's CLAUDE_BINARY"
    assert "CLAUDE_SPAWN_CLAUDE_BIN" not in result.stderr.decode(), "a default spawn warned"


def test_spawn_claude_bin_override_is_shell_quoted(tmp_path: pathlib.Path) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    override = tmp_path / "pool dir $(touch INJECTED) ; it's" / "claude-pool"
    override_capture = tmp_path / "override.bin"
    _write_argv_capturing_executable(override, override_capture)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_CLAUDE_BIN"] = str(override)

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert override_capture.exists(), "the metacharacter-laden override never ran"
    injected = list(tmp_path.rglob("INJECTED"))
    assert injected == [], f"the override path was evaluated by a shell: {injected}"


def test_spawn_payload_and_written_files_carry_no_credential_value(
    tmp_path: pathlib.Path,
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude(bin_dir, exit_code=0)
    payload_file = tmp_path / "payload.txt"
    _write_payload_recording_terminal(bin_dir, "xterm", payload_file)
    override = tmp_path / "pool" / "claude-pool"
    override_capture = tmp_path / "override.bin"
    _write_argv_capturing_executable(override, override_capture)
    env = _sentinel_test_env(bin_dir, "xterm", tmp_path)
    env["CLAUDE_SPAWN_CLAUDE_BIN"] = str(override)
    credentials = {
        "ANTHROPIC_BASE_URL": "http://sentinel-base-url-10752.invalid",
        "ANTHROPIC_AUTH_TOKEN": "sentinel-auth-token-10752",
        "ANTHROPIC_API_KEY": "sentinel-api-key-10752",
        "CLAUDE_CODE_OAUTH_TOKEN": "sentinel-oauth-token-10752",
    }
    env |= credentials

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert payload_file.exists() and override_capture.exists()
    written = [payload_file, override_capture] + [
        p
        for root in (env["CLAUDE_FLEET_ROOT"], env["TMPDIR"])
        for p in pathlib.Path(root).rglob("*")
        if p.is_file() and not p.is_symlink()
    ]
    leaks = [
        (str(path), name)
        for path in written
        for name, value in credentials.items()
        if value.encode() in path.read_bytes()
    ]
    assert leaks == [], f"a credential value was written to disk: {leaks}"


@pytest.mark.parametrize(
    ("resolver_rc", "expected_cause"),
    [(3, "exited 3"), (0, "exited 0 but printed no executable")],
    ids=["faulted", "silent"],
)
def test_spawn_falls_back_to_claude_when_the_resolver_cannot_run(
    tmp_path: pathlib.Path, resolver_rc: int, expected_cause: str
) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    path_claude_capture = tmp_path / "path_claude.bin"
    _write_fake_claude_capturing_argv(bin_dir, path_claude_capture)
    faulting_python = bin_dir / "python3"
    faulting_python.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        case "$*" in
          *claude_executable.py*) echo resolver-stderr-10752 >&2; exit {resolver_rc} ;;
        esac
        exit 1
    """))
    faulting_python.chmod(0o755)
    override = tmp_path / "pool" / "claude-pool"
    override_capture = tmp_path / "override.bin"
    _write_argv_capturing_executable(override, override_capture)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "wm"
    env["CLAUDE_SPAWN_CLAUDE_BIN"] = str(override)

    result = _run_spawn(env, tmp_path)

    stderr = result.stderr.decode()
    assert result.returncode == 0, f"stderr: {stderr}"
    assert path_claude_capture.exists(), "bare `claude` must run when the resolver cannot"
    assert not override_capture.exists()
    assert "CLAUDE_SPAWN_CLAUDE_BIN" in stderr, f"no fallback warning on stderr: {stderr}"
    assert "shared/src/shared/claude_executable.py" in stderr, stderr
    assert expected_cause in stderr, stderr
    assert "resolver-stderr-10752" in stderr, "the resolver's own stderr was discarded"


def test_t3_lane_launches_with_the_spawn_claude_bin_override_set(t3_lane: _T3Lane) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    t3_lane.env["CLAUDE_SPAWN_CLAUDE_BIN"] = "/nonexistent/claude-pool"

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert len(t3_lane.started_threads()) == 1


# ===========================================================================
# task-2291 step-7: Fleet Cockpit C1 spawn env exports (child/parent identity)
# ===========================================================================
# CLAUDE_SPAWN_SESSION_ID/CLAUDE_SPAWN_PARENT_ID let the spawned child (and
# its own descendants) discover its own registry identity and its direct
# spawner's, without re-deriving either from SESSION_RECORD_DIR. Default
# 'child' spawn_mode: the child's parent-of-record is the DIRECT spawner --
# this spawn-claude.sh invocation's own inherited CLAUDE_SPAWN_SESSION_ID.
# Both exports mirror result_export's no-op-when-empty idiom, so a registry
# fault (SESSION_RECORD_DIR empty) cleanly exports neither.


def _write_fake_claude_capturing_env(
    bin_dir: pathlib.Path, capture_file: pathlib.Path
) -> None:
    """Write a fake ``claude`` that captures its own CLAUDE_SPAWN_SESSION_ID,
    CLAUDE_SPAWN_PARENT_ID, CLAUDE_SPAWN_WM_TITLE, and
    CLAUDE_CODE_FORCE_SESSION_PERSISTENCE env vars to *capture_file*, then
    exits 0.

    Modeled on ``_write_fake_claude_capturing_prompt`` -- lets a test inspect
    exactly what the Fleet Cockpit C1 identity exports (and, since task 2510,
    the C10-fix window-title marker export; and the unconditional
    transcript-persistence override) resolved to for the spawned child
    process.
    """
    p = bin_dir / "claude"
    p.write_text(
        "#!/usr/bin/env bash\n"
        "{\n"
        '  echo "SESSION=${CLAUDE_SPAWN_SESSION_ID:-}"\n'
        '  echo "PARENT=${CLAUDE_SPAWN_PARENT_ID:-}"\n'
        '  echo "CLAUDE_SPAWN_WM_TITLE=${CLAUDE_SPAWN_WM_TITLE:-}"\n'
        '  echo "PERSIST=${CLAUDE_CODE_FORCE_SESSION_PERSISTENCE:-}"\n'
        f"}} > {capture_file!s}\n"
        "exit 0\n"
    )
    p.chmod(0o755)


def _parse_captured_env(capture_file: pathlib.Path) -> dict[str, str]:
    """Parse the ``KEY=value`` lines written by _write_fake_claude_capturing_env."""
    parsed: dict[str, str] = {}
    for line in capture_file.read_text().splitlines():
        key, _, value = line.partition("=")
        parsed[key] = value
    return parsed


def test_spawn_exports_session_and_parent_ids(tmp_path: pathlib.Path) -> None:
    """The child sees its OWN new session_slug as CLAUDE_SPAWN_SESSION_ID, and
    the spawner's own inherited CLAUDE_SPAWN_SESSION_ID as
    CLAUDE_SPAWN_PARENT_ID (default 'child' spawn_mode: parent-of-record is
    the direct spawner).
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    # Simulate this spawn-claude.sh invocation itself being run BY an
    # already-spawned parent session -- the spawner's own inherited identity
    # token that this new child's CLAUDE_SPAWN_PARENT_ID must carry forward.
    env.pop("CLAUDE_SPAWN_PARENT_ID", None)
    env["CLAUDE_SPAWN_SESSION_ID"] = "root-df-1-1"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())

    captured = _parse_captured_env(capture_file)
    assert captured.get("SESSION") == record.session_slug, (
        f"expected the child's own new session_slug, got {captured!r}"
    )
    assert captured.get("PARENT") == "root-df-1-1", (
        f"expected the spawner's own inherited session id as the parent, got {captured!r}"
    )
    # Transcript-persistence override: exported unconditionally so a spawned
    # interactive session inheriting CLAUDE_CODE_CHILD_SESSION still saves its
    # ~/.claude/projects transcript (Claude Code >=2.1.208 suppression).
    assert captured.get("PERSIST") == "1", (
        f"expected the unconditional persistence override, got {captured!r}"
    )


def test_spawn_parent_id_empty_for_human_root(tmp_path: pathlib.Path) -> None:
    """A human-launched root has no CLAUDE_SPAWN_SESSION_ID of its own to
    inherit, so the child's CLAUDE_SPAWN_PARENT_ID must be empty -- while the
    child still gets its own freshly-minted CLAUDE_SPAWN_SESSION_ID.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env.pop("CLAUDE_SPAWN_SESSION_ID", None)
    env.pop("CLAUDE_SPAWN_PARENT_ID", None)

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())

    captured = _parse_captured_env(capture_file)
    assert captured.get("SESSION") == record.session_slug
    assert captured.get("PARENT") == "", (
        f"a human-launched root has no parent to report, got {captured!r}"
    )


def test_spawn_id_exports_fail_soft_when_registry_faults(tmp_path: pathlib.Path) -> None:
    """A forced registry-write failure (SESSION_RECORD_DIR empty) must yield
    clean no-op exports -- with no ambient CLAUDE_SPAWN_SESSION_ID/PARENT_ID
    to leak through, the child sees both empty -- while the pre-existing
    exit-code contract is untouched (mirrors
    test_spawn_fail_soft_on_unwritable_fleet_root).

    Green-on-arrival guard (matches
    test_spawn_fail_soft_skips_result_handback_when_registry_faults'
    precedent): step-8 gates both exports on a non-empty SESSION_RECORD_DIR,
    so with no ambient identity env to leak through this already passes
    pre-implementation too -- it locks the fail-soft contract rather than
    demonstrating a RED->GREEN transition.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")
    env.pop("CLAUDE_SPAWN_SESSION_ID", None)
    env.pop("CLAUDE_SPAWN_PARENT_ID", None)

    # Shadow _base_env's CLAUDE_FLEET_ROOT with one that can never be
    # created: a path nested UNDER a pre-existing regular file (same trick
    # as test_spawn_fail_soft_on_unwritable_fleet_root).
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("i am a regular file, not a directory\n")
    env["CLAUDE_FLEET_ROOT"] = str(blocker / "fleet")

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, (
        f"a registry fault must never change the exit-code contract: "
        f"got {result.returncode}\nstderr: {result.stderr.decode()}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    assert not fleet_root.exists(), (
        f"no record dir should have been created under an unwritable fleet "
        f"root, but {fleet_root} exists"
    )

    captured = _parse_captured_env(capture_file)
    assert captured.get("SESSION") == "", f"expected a clean no-op export, got {captured!r}"
    assert captured.get("PARENT") == "", f"expected a clean no-op export, got {captured!r}"
    # The persistence override is deliberately NOT gated on the registry: it
    # must still be exported on the fail-soft path, or a registry fault would
    # silently reintroduce transcript loss.
    assert captured.get("PERSIST") == "1", (
        f"persistence override must survive a registry fault, got {captured!r}"
    )


# ===========================================================================
# task-2510 (Fleet Cockpit C10 fix): CLAUDE_SPAWN_WM_TITLE export
# ===========================================================================
# The spawned session's own SessionStart hook (orchestrator rail C2,
# session_hooks._resolve_display) needs the EXACT window title this script
# handed the terminal emulator to resolve the live X11 window id via
# `wmctrl -l` -- this script keys its own LAUNCHING record on launcher_pid
# while the hook keys on session_id (a different record), so the marker must
# travel through the environment, mirroring CLAUDE_SPAWN_SESSION_ID/
# PARENT_ID/RESULT_FILE above.


def test_spawn_exports_wm_title_when_title_nonempty(tmp_path: pathlib.Path) -> None:
    """A non-empty title arg is exported into the spawned session as
    CLAUDE_SPAWN_WM_TITLE, byte-identical to the title handed to the
    emulator.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path, title="focus:df#2510 alpha")
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    captured = _parse_captured_env(capture_file)
    assert captured.get("CLAUDE_SPAWN_WM_TITLE") == "focus:df#2510 alpha"


def test_spawn_omits_wm_title_export_when_title_empty(tmp_path: pathlib.Path) -> None:
    """Additive, no-op behavior: an empty title (the pre-task-2510 default,
    e.g. every existing caller in this suite) must not export
    CLAUDE_SPAWN_WM_TITLE at all -- it comes through empty in the captured
    env, exactly like the fail-soft PARENT/SESSION no-op cases above.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")
    env = _base_env(bin_dir, "xterm")

    result = _run_spawn(env, tmp_path, title="")
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    captured = _parse_captured_env(capture_file)
    assert captured.get("CLAUDE_SPAWN_WM_TITLE", "") == "", (
        f"expected no wm-title export for an empty title, got {captured!r}"
    )


# ===========================================================================
# task-2297 (Fleet Cockpit C6): tmux lane for long-runner watcher sessions
# ===========================================================================
# CLAUDE_SPAWN_BACKEND=tmux opts into a crash-survivable, reattachable tmux
# window instead of any terminal emulator -- bypassing emulator discovery
# entirely so no display/emulator is needed at all. `tmux new-window`/
# `new-session` return immediately while the tmux server owns the payload --
# exactly the DETACHED semantics the konsole/custom-launcher branches already
# get via resolve_detached -- so the window (and its registry record)
# outlives spawn-claude.sh itself, which is what makes the lane reattachable.


def _write_fake_tmux(
    bin_dir: pathlib.Path,
    marker: pathlib.Path,
    target: str = "fleet-proj:0",
    command_log: pathlib.Path | None = None,
    run_payload: bool = True,
) -> None:
    """Write a fake ``tmux`` binary (Fleet Cockpit C6 tmux lane).

    ``has-session`` always reports absent (exit 1), forcing spawn-claude.sh's
    tmux-lane branch down the ``new-session`` path (never ``new-window``) --
    these tests don't care which of the two creates the window, only that
    ONE of them does. ``new-session``/``new-window`` touch *marker* (proves
    the tmux lane -- not an emulator -- ran), locate ``bash`` in argv
    (mirrors ``_DETACHING_TERM_TEMPLATE``), run the payload detached via
    ``setsid env --default-signal=HUP,TERM`` (the same signal-disposition
    reset a real terminal gives its child shell), print a synthetic
    ``"<session>:<window>"`` *target* (mirrors tmux's own ``-P -F`` output),
    and exit 0 -- so the command substitution ``$(tmux ...)`` in
    spawn-claude.sh returns almost immediately while the payload keeps
    running in the background, matching a real `tmux new-window` call.
    With *command_log*, each ``new-session``/``new-window`` first appends the
    byte length of its whole argv, the figure tmux's command-length limit
    applies to. With ``run_payload=False`` the window is "created" (marker,
    target, exit 0) but the payload never runs -- a launcher that reports
    success while claude never starts.
    """
    log_length = (
        f"printf '%s' \"$*\" | wc -c >> {command_log!s}" if command_log else ":"
    )
    launch_payload = (
        'setsid env --default-signal=HUP,TERM "$@" >/dev/null 2>&1 &'
        if run_payload
        else ":"
    )
    script = textwrap.dedent(f"""\
        #!/usr/bin/env bash
        case "$1" in
          has-session)
            exit 1
            ;;
          new-session|new-window)
            {log_length}
            touch {marker!s}
            while [[ $# -gt 0 ]]; do
              if [[ "$1" == "bash" ]]; then
                break
              fi
              shift
            done
            {launch_payload}
            echo "{target}"
            exit 0
            ;;
          *)
            exit 1
            ;;
        esac
    """)
    p = bin_dir / "tmux"
    p.write_text(script)
    p.chmod(0o755)


def _write_marker_only_failing_terminal(
    bin_dir: pathlib.Path, name: str, marker: pathlib.Path
) -> None:
    """Write a fake foreground emulator that touches *marker* then exits 1
    WITHOUT running the payload (no sentinel is ever written).

    Used to prove the tmux lane bypasses emulator discovery entirely --
    CLAUDE_TERMINAL_CMD is set to *name* alongside CLAUDE_SPAWN_BACKEND=tmux,
    so if the tmux branch ever fell through to emulator discovery this
    binary would run and leave *marker* behind.
    """
    p = bin_dir / name
    p.write_text(f"#!/usr/bin/env bash\ntouch {marker!s}\nexit 1\n")
    p.chmod(0o755)


def _write_fake_claude_writing_result_with_exit_code(
    bin_dir: pathlib.Path, exit_code: int
) -> None:
    """Like ``_write_fake_claude_writing_result``, but exits *exit_code*
    instead of the hardcoded 0 -- lets a test lock the tmux lane's exit-code
    contract (the session's own code) and its result-handback delivery
    together in one spawn.
    """
    p = bin_dir / "claude"
    p.write_text(
        "#!/usr/bin/env bash\n"
        "cat > \"${CLAUDE_SPAWN_RESULT_FILE:-/dev/null}\" <<'EOF'\n"
        "---\n"
        "outcome: done\n"
        "changed: none\n"
        "action_needed: none\n"
        "---\n"
        "Test prose.\n"
        "EOF\n"
        f"exit {exit_code}\n"
    )
    p.chmod(0o755)


@pytest.mark.parametrize("exit_code", [0, 3])
def test_tmux_backend_routes_and_runs_session(
    tmp_path: pathlib.Path, exit_code: int,
) -> None:
    """CLAUDE_SPAWN_BACKEND=tmux must route to the tmux lane -- bypassing
    the configured emulator entirely -- and still deliver the full
    exit-code + session-record + result-handback contract.

    RED today: without a tmux branch, CLAUDE_SPAWN_BACKEND is silently
    ignored and ordinary emulator discovery picks CLAUDE_TERMINAL_CMD=xterm.
    The fake xterm below touches emulator_used and exits 1 WITHOUT running
    the payload (no sentinel is ever written), so resolve_foreground's
    genuine-launcher-failure path fires -> exit 127, not exit_code; no
    EXITED record is ever written. GREEN after step-4.
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude_writing_result_with_exit_code(bin_dir, exit_code)

    tmux_marker = tmp_path / "tmux_used"
    emulator_marker = tmp_path / "emulator_used"
    _write_fake_tmux(bin_dir, tmux_marker)
    _write_marker_only_failing_terminal(bin_dir, "xterm", emulator_marker)

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == exit_code, (
        f"expected the session's own exit code {exit_code} via the tmux "
        f"lane, got {result.returncode}\nstderr: {result.stderr.decode()}"
    )
    assert not emulator_marker.exists(), (
        "CLAUDE_SPAWN_BACKEND=tmux must bypass emulator discovery entirely "
        "-- the configured CLAUDE_TERMINAL_CMD=xterm must never run"
    )
    assert tmux_marker.exists(), (
        "expected the tmux lane (new-session/new-window) to have run"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    assert record_path.exists(), "the session record must persist after exit"
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.EXITED, (
        f"expected registry status exited, got {record.status}"
    )
    assert record.exit_code == exit_code

    assert record.result_file is not None
    result_file = pathlib.Path(record.result_file)
    assert result_file.is_file(), (
        f"expected a result.md written to {result_file} by the session"
    )
    assert "outcome:" in result_file.read_text()


def test_tmux_backend_stamps_display_record(tmp_path: pathlib.Path) -> None:
    """A successful tmux-lane spawn must stamp the record's display: kind
    'tmux', tmux_target matching the tmux `-P -F` output, and wm_title
    matching the title argument passed to spawn-claude.sh.

    RED today: step-4 runs the tmux lane but never calls the session-registry
    `set-display` verb, so record.display stays None -- the record `launching`
    creates never populates it, and nothing else writes it. GREEN after
    step-6 wires the post-window-creation stamp (built on step-2's
    `set-display` CLI verb, already landed).
    """
    bin_dir = _make_bin_dir(tmp_path)
    _write_fake_claude_writing_result_with_exit_code(bin_dir, 0)

    tmux_marker = tmp_path / "tmux_used"
    emulator_marker = tmp_path / "emulator_used"
    target = "fleet-proj:0"
    _write_fake_tmux(bin_dir, tmux_marker, target=target)
    _write_marker_only_failing_terminal(bin_dir, "xterm", emulator_marker)

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"

    # Use a distinctive, non-empty title so the wm_title assertion below
    # actually exercises the wiring instead of trivially matching an empty
    # default.
    title = "tmux-lane-display-test"
    result = _run_spawn(env, tmp_path, title=title)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())

    assert record.display is not None, (
        "expected a stamped display on a successful tmux-lane spawn"
    )
    assert record.display.kind == "tmux"
    assert record.display.tmux_target == target, (
        f"expected the display's tmux_target to match the tmux -P -F "
        f"output {target!r}, got {record.display.tmux_target!r}"
    )
    assert record.display.wm_title == title, (
        f"expected the display's wm_title to match the title passed to "
        f"spawn-claude.sh ({title!r}), got {record.display.wm_title!r}"
    )


@pytest.mark.skipif(
    __import__("platform").system() == "Darwin",
    reason="exit-126 path requires non-Darwin host",
)
def test_tmux_backend_missing_tmux_yields_126(tmp_path: pathlib.Path) -> None:
    """CLAUDE_SPAWN_BACKEND=tmux with no `tmux` binary on PATH must exit 126
    with a loud stderr line mentioning tmux -- mirroring the no-emulator 126
    path (test_no_emulator_found_yields_126) rather than a bare
    command-not-found 127.

    RED today: step-4's tmux-lane case has no availability guard, so
    `tmux has-session ...`/`tmux new-session ...` are themselves
    command-not-found (bash exit 127) -> resolve_detached's launch_rc!=0
    branch -> exit 127, not 126. GREEN after step-8.
    """
    # Bounds the launch-grace wait (script default 5s) should the tmux
    # availability guard regress; unused on the passing path.
    result = _run_spawn_without_emulator(
        tmp_path, {"CLAUDE_SPAWN_BACKEND": "tmux", "SPAWN_LAUNCH_GRACE_SECS": "2"}
    )
    assert result.returncode == 126, (
        f"missing tmux in tmux-backend mode must yield 126, got "
        f"{result.returncode}\nstderr: {result.stderr.decode()}"
    )
    stderr = result.stderr.decode()
    assert "tmux" in stderr.lower(), (
        f"expected a loud stderr line mentioning tmux, got:\n{stderr}"
    )


# ===========================================================================
# task-2298 step-1: Fleet Cockpit C7 sibling spawn mode (parent-of-record)
# ===========================================================================
# CLAUDE_SPAWN_MODE=sibling changes which identity the child inherits as its
# own CLAUDE_SPAWN_PARENT_ID: not the direct spawner (this spawn-claude.sh
# invocation's own CLAUDE_SPAWN_SESSION_ID -- the 'child' default exercised
# by the C1 tests above), but the spawner's OWN inherited
# CLAUDE_SPAWN_PARENT_ID -- the shared ancestor. All three tests below route
# through CLAUDE_SPAWN_BACKEND=tmux (Fleet Cockpit C6, see _write_fake_tmux
# above) rather than a foreground emulator, and poll for captured_env.txt via
# _wait_for_path rather than assuming it is present the instant _run_spawn
# returns: the eventual GREEN state (step-4, fire-and-forget) returns from
# spawn-claude.sh before the detached child has necessarily finished writing
# it, so these tests must not depend on the pre-step-4 blocking-wait timing
# they'd otherwise get for free.


def _run_sibling_capture_spawn(
    tmp_path: pathlib.Path,
    *,
    spawner_session_id: str | None,
    spawner_parent_id: str | None,
) -> tuple[subprocess.CompletedProcess[bytes], dict[str, str], pathlib.Path]:
    """Run a CLAUDE_SPAWN_MODE=sibling spawn behind the tmux backend and
    return ``(result, parsed captured env, fleet_root)``.

    Shared setup for the three sibling parent-of-record tests below.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.txt"
    _write_fake_claude_capturing_env(bin_dir, capture_file)
    tmux_marker = tmp_path / "tmux_used"
    _write_fake_tmux(bin_dir, tmux_marker)

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"
    env["CLAUDE_SPAWN_MODE"] = "sibling"
    if spawner_session_id is None:
        env.pop("CLAUDE_SPAWN_SESSION_ID", None)
    else:
        env["CLAUDE_SPAWN_SESSION_ID"] = spawner_session_id
    if spawner_parent_id is None:
        env.pop("CLAUDE_SPAWN_PARENT_ID", None)
    else:
        env["CLAUDE_SPAWN_PARENT_ID"] = spawner_parent_id

    result = _run_spawn(env, tmp_path)
    # require_nonempty=True (task 4776): the fake claude above publishes
    # capture_file via `{ ... } > capture_file` -- bash opens (creates) the
    # redirect target before the block's echoes run, so an exists-only poll
    # can observe an empty file and hand _parse_captured_env nothing,
    # failing later on an unrelated-looking captured.get(...) assertion
    # instead of the intended readiness-timeout. Same race, same fix, as
    # the two pidfile gates this task rewired.
    _wait_for_path_scaled(capture_file, 5, require_nonempty=True)
    captured = _parse_captured_env(capture_file)
    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    return result, captured, fleet_root


def test_sibling_mode_parents_at_shared_ancestor(tmp_path: pathlib.Path) -> None:
    """Sibling mode: the child's CLAUDE_SPAWN_PARENT_ID must be the
    spawner's OWN inherited parent ("A", the shared ancestor) -- NOT the
    spawner's own session id ("P", the direct spawner). The child still
    gets its own freshly-minted CLAUDE_SPAWN_SESSION_ID either way.

    RED today: CLAUDE_SPAWN_MODE is ignored (default 'child' behavior), so
    parent_id_export always resolves to the spawner's own
    CLAUDE_SPAWN_SESSION_ID ("P") regardless of spawn_mode. GREEN after
    step-2.
    """
    result, captured, fleet_root = _run_sibling_capture_spawn(
        tmp_path, spawner_session_id="P", spawner_parent_id="A",
    )
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())

    assert captured.get("SESSION") == record.session_slug, (
        f"expected the child's own new session_slug, got {captured!r}"
    )
    assert captured.get("PARENT") == "A", (
        f"sibling mode must parent the child at the spawner's OWN parent "
        f"(shared ancestor 'A'), not the direct spawner 'P', got {captured!r}"
    )


def test_sibling_mode_null_parent_becomes_root(tmp_path: pathlib.Path) -> None:
    """Sibling mode with no CLAUDE_SPAWN_PARENT_ID of its own (the spawner
    is itself root, or was hand-launched) -- the child's
    CLAUDE_SPAWN_PARENT_ID must be empty (null -> root), not silently fall
    back to the spawner's own session id.

    RED today: same root cause as test_sibling_mode_parents_at_shared_ancestor
    -- CLAUDE_SPAWN_MODE is ignored, so parent_id_export uses the spawner's
    own CLAUDE_SPAWN_SESSION_ID ("P") instead of staying empty.
    """
    result, captured, _fleet_root = _run_sibling_capture_spawn(
        tmp_path, spawner_session_id="P", spawner_parent_id=None,
    )
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    assert captured.get("PARENT") == "", (
        f"a spawner with no parent of its own must yield an empty (root) "
        f"parent for a sibling child, got {captured!r}"
    )


def test_sibling_parentage_two_way_into_hook_record(tmp_path: pathlib.Path) -> None:
    """B7 boundary (C7 spawn-side export <-> C1/C2 hook-side schema): the
    CLAUDE_SPAWN_PARENT_ID a sibling spawn actually exports must, when fed
    to the already-landed SessionStart hook
    (orchestrator.session_hooks.run_session_start), land as
    record.parent_session_id -- proving the two sides of the seam compose
    end-to-end, not just independently.

    RED today: the sibling spawn exports "P" (the direct spawner) instead of
    "A" (the shared ancestor), so the fed-through value fails both the
    equals-"A" and not-equals-"P" assertions below.
    """
    result, captured, fleet_root = _run_sibling_capture_spawn(
        tmp_path, spawner_session_id="P", spawner_parent_id="A",
    )
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    hook_input = {"session_id": "child-hook-boundary", "cwd": str(tmp_path)}
    hook_env = {"CLAUDE_SPAWN_PARENT_ID": captured.get("PARENT", "")}
    record = session_hooks.run_session_start(hook_input, hook_env, root=fleet_root)

    assert record.parent_session_id == "A", (
        f"expected the sibling-exported parent id to land as "
        f"record.parent_session_id, got {record.parent_session_id!r}"
    )
    assert record.parent_session_id != "P", (
        "record.parent_session_id must not be the direct spawner's own "
        "session id in sibling mode"
    )


# ===========================================================================
# task-2298 step-3: Fleet Cockpit C7 sibling mode is fire-and-forget
# ===========================================================================
# The /prd author->decompose handoff needs to spawn its sibling and exit
# cleanly, not babysit it -- so sibling mode must return once the child is
# LAUNCHED, without blocking on the sentinel until it exits. Proven by
# marker presence (started) + absence (done) rather than a wall-clock
# tolerance: sleep_secs is chosen generously large relative to how long
# _run_spawn itself takes to return, not tuned to any specific latency
# budget -- large enough that the snapshot-on-return assertion stays
# unambiguous even on a heavily-loaded CI runner.
#
# Two tests exercise two structurally different detach paths: the tmux lane
# below (test_sibling_mode_is_fire_and_forget) was ALREADY detached by the
# tmux server before this task, so sibling mode there only swaps
# resolve_detached for resolve_sibling; the foreground-emulator lane further
# down (test_sibling_mode_foreground_emulator_is_fire_and_forget) drives the
# NEW explicit `setsid <emu> ... </dev/null >/dev/null 2>&1 &` detach this
# task adds to the xterm/kitty/mac-terminal/custom branches -- the code most
# likely to regress and, absent that second test, entirely uncovered.


def _write_fake_claude_slow_with_markers(
    bin_dir: pathlib.Path, started: pathlib.Path, done: pathlib.Path, sleep_secs: float = 20,
) -> None:
    """Write a fake ``claude`` that touches *started* immediately, sleeps
    *sleep_secs*, then touches *done* and exits 0.

    Used to prove fire-and-forget: the spawner returns after the child is
    launched (started exists) but WITHOUT waiting for it to finish (done
    does not exist yet) -- a marker-presence check, not a timing tolerance.
    The default is deliberately generous (20s, comfortably inside
    ``_run_spawn``'s 30s default timeout): the assertion is taken
    immediately on return, not after the sleep, so a larger value costs
    nothing in wall-clock but makes the "spawn-claude.sh reliably returns
    well before the child finishes" premise robust under CI load.
    """
    p = bin_dir / "claude"
    p.write_text(
        f"#!/usr/bin/env bash\n"
        f"touch {started!s}\n"
        f"sleep {sleep_secs}\n"
        f"touch {done!s}\n"
        f"exit 0\n"
    )
    p.chmod(0o755)


def test_sibling_mode_is_fire_and_forget(tmp_path: pathlib.Path) -> None:
    """Sibling mode must return from spawn-claude.sh once the child is
    LAUNCHED, without blocking on the sentinel until it exits.

    Premise-free: the done-marker absence is checked as a snapshot taken
    immediately after ``_run_spawn`` returns (before any further polling
    delay), and the started-marker's eventual presence is confirmed via
    ``_wait_for_path`` (robust to scheduling jitter, not a race against the
    assertion above it).

    RED today: sibling mode still falls through to
    resolve_detached->await_sentinel, so _run_spawn blocks until the child
    exits and touches done -- done.exists() is True by the time _run_spawn
    returns, failing the "must be absent" assertion below. GREEN after
    step-4.
    """
    bin_dir = _make_bin_dir(tmp_path)
    started = tmp_path / "started"
    done = tmp_path / "done"
    _write_fake_claude_slow_with_markers(bin_dir, started, done, sleep_secs=20)

    tmux_marker = tmp_path / "tmux_used"
    _write_fake_tmux(bin_dir, tmux_marker)

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"
    env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    # Snapshot immediately -- must reflect the state at the moment
    # spawn-claude.sh returned, not after the started-marker poll below.
    done_existed_at_return = done.exists()
    assert not done_existed_at_return, (
        "sibling mode must return WITHOUT waiting for the child to finish "
        "-- the done-marker must not exist yet at the moment "
        "spawn-claude.sh returns"
    )

    # Safe to lengthen under load: the done-marker snapshot carrying the
    # actual fire-and-forget assertion was already taken above, and in
    # fire-and-forget mode nothing rewrites the registry record after
    # launch, so the record.status == RUNNING assertion below has no
    # upper-bound dependency on how long this wait took (task 3486 audit).
    _wait_for_path_scaled(started, 5)

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.RUNNING, (
        f"expected a best-effort refresh to RUNNING, got {record.status}"
    )


def test_sibling_mode_foreground_emulator_is_fire_and_forget(tmp_path: pathlib.Path) -> None:
    """Fire-and-forget must also hold for a foreground terminal emulator
    (xterm) -- not just the tmux lane covered by
    test_sibling_mode_is_fire_and_forget above.

    The tmux lane was ALREADY detached by the tmux server before this task,
    so sibling mode there only swaps resolve_detached for resolve_sibling.
    The xterm branch is different: it needed a brand-new explicit detach
    (``setsid xterm ... </dev/null >/dev/null 2>&1 &``, replacing the plain
    foreground ``xterm ...`` call that resolve_foreground otherwise waits
    on) -- the code most likely to regress, and, without this test, never
    exercised by any sibling-mode test.

    Premise-free and doubles as a pipe-holding check, not just a timing
    check: ``_write_foreground_terminal``'s fake xterm does `exec bash -c
    "$inner"` -- if spawn-claude.sh ever dropped the `setsid` backgrounding
    or the `</dev/null >/dev/null 2>&1` stdio redirect, that exec'd process
    (and the slow fake claude beneath it) would inherit and hold open THIS
    test's own captured stdout/stderr pipe. subprocess.run's
    capture_output read would then block until the child closes those
    descriptors -- i.e. until it finishes sleeping and exits, ~sleep_secs
    later -- so the done-marker would already exist (or the call would
    approach its timeout) by the time control returned, not just fail a
    bare marker check.

    RED before step-4: sibling mode fell through to resolve_foreground's
    plain, attached ``xterm "${args[@]}"`` call, so _run_spawn blocked until
    the fake claude finished sleeping and touched done. GREEN after step-4's
    setsid + stdio-redirect + resolve_sibling for the xterm branch.
    """
    bin_dir = _make_bin_dir(tmp_path)
    started = tmp_path / "started"
    done = tmp_path / "done"
    _write_fake_claude_slow_with_markers(bin_dir, started, done, sleep_secs=20)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    # Snapshot immediately -- must reflect the state at the moment
    # spawn-claude.sh returned, not after the started-marker poll below.
    # Reaching this line at all (rather than subprocess.run blocking on a
    # held-open pipe) is itself part of what's being asserted -- see the
    # docstring above.
    done_existed_at_return = done.exists()
    assert not done_existed_at_return, (
        "sibling mode via a foreground emulator (xterm) must return "
        "WITHOUT waiting for the child to finish -- the done-marker must "
        "not exist yet at the moment spawn-claude.sh returns, and the "
        "caller's stdout/stderr pipe must not be held open by an "
        "undetached child"
    )

    _wait_for_path_scaled(started, 5)

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.RUNNING, (
        f"expected a best-effort refresh to RUNNING, got {record.status}"
    )


# ===========================================================================
# task-4015: CLAUDE_SPAWN_* launch inputs are consumed, then REMOVED from the
# spawned session's own environment
# ===========================================================================
# spawn-claude.sh's inputs (CLAUDE_SPAWN_CLAUDE_ARGS / MODE / MODEL / BACKEND /
# TMUX_SESSION / ...) reach it by ordinary environment inheritance, and until
# task 4015 nothing removed them from the environment the payload then exec'd
# `claude` with. A spawned session therefore carried its OWN launch parameters
# forward, and its Bash tool handed them straight back to the next
# spawn-claude.sh it ran -- so an inherited value was re-served as apparent
# caller intent one level down.
#
# The 2026-08-11 incident: a fleet crash-recovery launch sets
# CLAUDE_SPAWN_CLAUDE_ARGS="--resume <that session's own id>". The recovered
# session inherited it, and its next /spawn -- meant to be a FRESH sibling --
# came up as a live resume of the spawner instead.
#
# Every test below poisons the namespace EXPLICITLY on top of _base_env's
# prefix scrub (see test_base_env_scrubs_every_claude_spawn_var), rather than
# depending on the runner's ambient state, so they fail on the merge worker's
# clean systemd unit too -- same rationale as the task-3062 tests above.


def _write_fake_claude_dumping_full_env(
    bin_dir: pathlib.Path,
    capture_file: pathlib.Path,
    argv_file: pathlib.Path | None = None,
) -> None:
    """Write a fake ``claude`` that dumps its ENTIRE environment (NUL-delimited,
    via ``env -0``) to *capture_file* -- and, when *argv_file* is given, its
    own argv alongside -- then exits 0.

    The full environment, not just the ``CLAUDE_SPAWN_*`` slice, and it is the
    ONLY env capture these tests use. Two reasons it is worth capturing more
    than is asserted:

    - It is exactly what the spawned session's Bash tool would hand to the
      next spawn-claude.sh it runs, so it can be fed straight back in as a
      second invocation's environment (see the two-level test below).
    - NUL delimiting is the only unambiguous framing. An environment value may
      itself contain newlines -- the same reason
      ``_write_fake_claude_capturing_argv`` is NUL-delimited -- so a line-wise
      ``env`` capture would split such a value across "lines", and a parser
      partitioning each on its first ``=`` would record a bogus key from the
      continuation. A ``not in captured`` assertion could then pass for
      entirely the wrong reason, which is precisely what the task-4015 tests
      must not do.

    Read back with ``_read_env0`` (everything) or ``_read_spawn_namespace``
    (just the launch namespace) / ``_read_argv``.
    """
    p = bin_dir / "claude"
    body = f"env -0 > {capture_file!s}\n"
    if argv_file is not None:
        body += _fake_claude_argv_capture_line(argv_file)
    p.write_text("#!/usr/bin/env bash\n" + body + "exit 0\n")
    p.chmod(0o755)


def _read_env0(capture_file: pathlib.Path) -> dict[str, str]:
    """Read a NUL-delimited ``env -0`` capture into a dict.

    Partitions each entry on its FIRST ``=`` (a value may contain further
    ``=`` characters) and drops the trailing empty element left by the final
    NUL terminator -- the env-shaped counterpart of ``_read_argv``.
    """
    parsed: dict[str, str] = {}
    for entry in capture_file.read_bytes().decode().split("\0"):
        if not entry:
            continue
        key, _, value = entry.partition("=")
        parsed[key] = value
    return parsed


def _read_spawn_namespace(capture_file: pathlib.Path) -> dict[str, str]:
    """The ``CLAUDE_SPAWN_*`` slice of a full ``env -0`` capture.

    Filtering by prefix here rather than with ``env | grep`` inside the fake
    claude keeps the capture NUL-delimited end to end (see above), and keeps
    the filter prefix-generic: the whole point of the tests below is that a
    var this file never names -- a future launch knob -- must not survive into
    the child either, so neither the capture nor the read may be an
    enumeration.
    """
    return {
        k: v
        for k, v in _read_env0(capture_file).items()
        if k.startswith("CLAUDE_SPAWN_")
    }


def test_spawn_unsets_inherited_launch_inputs_from_child_env(
    tmp_path: pathlib.Path,
) -> None:
    """The four pure-input launch knobs must NOT be visible in the spawned
    session's own environment, however they reached this invocation.

    The poison values are chosen so neither reroutes the launcher away from
    the foreground-xterm path under test: ``MODE=child`` is the default, and
    ``BACKEND=wm`` is plain emulator discovery. What is asserted is purely what the CHILD can see.

    The positive half matters just as much: the scrub must not be
    over-broad, so the child must still see its own freshly-computed
    CLAUDE_SPAWN_SESSION_ID and CLAUDE_SPAWN_RESULT_FILE -- the values THIS
    spawn computed for THAT child, not inherited ones.

    RED today: nothing in the payload unsets the namespace, so all four
    inherited vars reach the child by plain environment inheritance.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.bin"
    _write_fake_claude_dumping_full_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_CLAUDE_ARGS"] = "--resume poisoned-parent-session"
    env["CLAUDE_SPAWN_MODE"] = "child"
    env["CLAUDE_SPAWN_MODEL"] = "haiku"
    env["CLAUDE_SPAWN_BACKEND"] = "wm"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    captured = _read_spawn_namespace(capture_file)
    for var in (
        "CLAUDE_SPAWN_CLAUDE_ARGS",
        "CLAUDE_SPAWN_MODE",
        "CLAUDE_SPAWN_MODEL",
        "CLAUDE_SPAWN_BACKEND",
    ):
        assert var not in captured, (
            f"{var} is a per-launch INPUT: consumed by this invocation, then "
            f"removed from the child's environment so it cannot be re-served "
            f"to a grandchild. Child saw: {captured!r}"
        )

    # Not over-broad: this child's OWN computed values must survive.
    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert captured.get("CLAUDE_SPAWN_SESSION_ID") == record.session_slug, (
        f"the child must still see its own new session slug "
        f"{record.session_slug!r}, got {captured!r}"
    )
    assert captured.get("CLAUDE_SPAWN_RESULT_FILE") == record.result_file, (
        f"the child must still see the result file allocated for THIS spawn "
        f"({record.result_file!r}), got {captured!r}"
    )


def test_owner_ppid_is_exported_and_is_the_owning_claudes_direct_parent(
    tmp_path: pathlib.Path,
) -> None:
    """CLAUDE_SPAWN_OWNER_PPID must name the payload shell that runs claude.

    Task 4193 (L2 ruling item 4-i). This is the ownership discriminator for
    the window BEFORE the session registry record carries a
    ``claude_session_id`` -- measured median ~27s, p90 ~141s over the live
    fleet, and unbounded.
    ``session_ownership_probes.EventProbes.owner_ppid_verdict`` compares it
    against the owning claude's direct parent, so the contract this test pins
    is exactly: *the value the child sees equals the child's own
    ``getppid()``*.

    That holds only because ``claude`` is invoked WITHOUT ``exec`` -- an
    implicit-exec optimisation would collapse the payload shell into the
    claude process and break the equality silently. bash suppresses that
    optimisation here because ``$inner`` sets traps and ends in
    ``ec=$?; exit $ec``, but nothing in the source SAYS so, which is why it
    is pinned by an end-to-end launch rather than by reading the string.

    Also asserted: it survives ``sanitize_env`` (it is exported after the
    namespace unset) and is present even with no title and no parent, since
    unlike the other four exports it is gated on nothing.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.bin"
    ppid_file = tmp_path / "claude_ppid.txt"
    p_claude = bin_dir / "claude"
    p_claude.write_text(
        "#!/usr/bin/env bash\n"
        f"env -0 > {capture_file!s}\n"
        f"ps -o ppid= -p $$ | tr -d ' ' > {ppid_file!s}\n"
        "exit 0\n"
    )
    p_claude.chmod(0o755)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    # Poison it: an inherited value must be overwritten by THIS spawn's, the
    # same way the other identity exports are.
    env["CLAUDE_SPAWN_OWNER_PPID"] = "999999"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    captured = _read_spawn_namespace(capture_file)
    exported = captured.get("CLAUDE_SPAWN_OWNER_PPID", "")
    assert exported.isdigit() and int(exported) > 1, (
        f"CLAUDE_SPAWN_OWNER_PPID must be a real pid, got {exported!r}"
    )
    assert exported != "999999", (
        "the inherited value must be scrubbed and recomputed for THIS child"
    )
    actual_parent = ppid_file.read_text().strip()
    assert exported == actual_parent, (
        f"CLAUDE_SPAWN_OWNER_PPID ({exported}) must equal the launched "
        f"claude's own direct parent pid ({actual_parent}) -- if these "
        f"diverge, the payload shell was exec'd away and "
        f"session_ownership_probes.EventProbes.owner_ppid_verdict would "
        f"misread every owner event as an inheritor"
    )


def test_spawn_unset_is_prefix_generic_not_an_enumerated_list(
    tmp_path: pathlib.Path,
) -> None:
    """The scrub must cover the whole ``CLAUDE_SPAWN_*`` namespace, not a
    hand-maintained list of the names known today.

    CLAUDE_SPAWN_FUTURE_KNOB exists nowhere in the codebase, which is the
    entire point: it is the only assertion that can distinguish a
    prefix-generic ``${!CLAUDE_SPAWN_@}`` sweep from a fourth named
    enumeration that a future launch knob would silently fall outside of.
    Same idiom this file already applies to its OWN scrub in
    test_base_env_scrubs_every_claude_spawn_var -- kept deliberately
    identical so the harness-side and script-side scrubs read the same.

    A real input var is poisoned alongside it so a regression that drops the
    sweep entirely fails here too, not only in the test above.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.bin"
    _write_fake_claude_dumping_full_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_FUTURE_KNOB"] = "leak"
    env["CLAUDE_SPAWN_CLAUDE_ARGS"] = "--resume poisoned-parent-session"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    captured = _read_spawn_namespace(capture_file)
    assert "CLAUDE_SPAWN_FUTURE_KNOB" not in captured, (
        "the unset must be prefix-generic (${!CLAUDE_SPAWN_@}), so a var "
        "that exists nowhere in the codebase is stripped too -- an "
        "enumerated name list would leak every knob added after it was "
        f"written. Child saw: {captured!r}"
    )
    assert "CLAUDE_SPAWN_CLAUDE_ARGS" not in captured, (
        f"the known input var must be stripped as well, got {captured!r}"
    )


def test_spawn_registry_fault_unsets_parent_result_file_rather_than_inheriting_it(
    tmp_path: pathlib.Path,
) -> None:
    """On a session-registry fault the child must see NO
    CLAUDE_SPAWN_RESULT_FILE at all -- never the SPAWNER's inherited one.

    This case gets its own test rather than an assertion folded into the
    prefix-genericity one above because it is the only one that silently
    corrupts a PARENT session's outcome record: with the registry faulted,
    SESSION_RECORD_DIR is empty, so ``result_export`` is the empty string
    and nothing is exported -- and before task 4015 the parent's inherited
    value simply survived into the child, which would then dutifully write
    its own outcome over its spawner's result.md.

    Uses the same deterministic fault injection as
    test_spawn_fail_soft_skips_result_handback_when_registry_faults: a
    CLAUDE_FLEET_ROOT nested under a pre-existing regular file, so the
    registry's mkdir raises NotADirectoryError rather than depending on
    permission semantics that vary across CI users and containers.

    RED if the unset were nested inside the ``if [ -n
    "$CLAUDE_SPAWN_RESULT_FILE" ]`` / ``if [ -n "$SESSION_RECORD_DIR" ]``
    guards, whose bodies are skipped on exactly this path: the skip path
    must UNSET, not merely decline to set. Fail-soft must also stay
    fail-soft -- the exit-code contract is asserted unchanged.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.bin"
    _write_fake_claude_dumping_full_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    parent_result = "/parent/session/result.md"
    env["CLAUDE_SPAWN_RESULT_FILE"] = parent_result

    blocker = tmp_path / "not_a_dir"
    blocker.write_text("i am a regular file, not a directory\n")
    env["CLAUDE_FLEET_ROOT"] = str(blocker / "fleet")

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, (
        f"a registry fault must never change the exit-code contract: "
        f"expected 0, got {result.returncode}\nstderr: {result.stderr.decode()}"
    )

    captured = _read_spawn_namespace(capture_file)
    assert captured.get("CLAUDE_SPAWN_RESULT_FILE") != parent_result, (
        "a child must never inherit its SPAWNER's result file -- it would "
        f"overwrite the parent's outcome record. Child saw: {captured!r}"
    )
    assert "CLAUDE_SPAWN_RESULT_FILE" not in captured, (
        "with no record dir of its own the child must see NO result file at "
        f"all, not a stale inherited one. Child saw: {captured!r}"
    )


def test_spawned_session_cannot_reserve_its_own_launch_args_to_a_grandchild(
    tmp_path: pathlib.Path,
) -> None:
    """The 2026-08-11 incident, reproduced end-to-end across TWO real spawns.

    Level 1 is a fleet crash-recovery launch:
    CLAUDE_SPAWN_CLAUDE_ARGS="--resume <a session id>". That is a DELIBERATE
    input and the direct child must honour it -- asserted below on the
    level-1 child's own argv. Requirement (4): inputs are consumed before
    the unset, and from inside the script a deliberate command-prefix
    assignment is indistinguishable from an inherited one, so the direct
    child's argv is NOT where this is fixed. Do not "fix" that path -- it
    would delete the documented CLAUDE_SPAWN_CLAUDE_ARGS passthrough and
    break test_spawn_model_env_precedes_raw_claude_args.

    Level 2 is where the fix bites. The recovered session's own environment
    -- captured verbatim at level 1, exactly what its Bash tool would hand
    to the next spawn-claude.sh it runs -- is fed back in as a second
    invocation's environment. That grandchild is meant to be FRESH, and
    before task 4015 it came up as a live resume of its spawner because the
    inherited CLAUDE_SPAWN_CLAUDE_ARGS was re-served as apparent caller
    intent.

    Two real script invocations rather than a fake claude that spawns
    recursively: the level-1 run has fully completed before level 2 starts,
    so the fake ``claude`` can simply be rewritten in between and nothing
    races.
    """
    bin_dir = _make_bin_dir(tmp_path)
    child_env_file = tmp_path / "child_env.bin"
    child_argv_file = tmp_path / "child_argv.bin"
    _write_fake_claude_dumping_full_env(bin_dir, child_env_file, child_argv_file)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_CLAUDE_ARGS"] = "--resume poisoned-parent-session"

    # --- level 1: the crash-recovery launch -------------------------------
    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    child_argv = _read_argv(child_argv_file)
    assert "--resume" in child_argv and "poisoned-parent-session" in child_argv, (
        f"the DIRECT child must still receive args deliberately passed on "
        f"this invocation (requirement 4) -- got: {child_argv!r}"
    )

    # The FULL environment here, not just the launch namespace -- level 2 feeds
    # it back in verbatim as the next invocation's environment, PATH and all.
    child_env = _read_env0(child_env_file)
    assert "CLAUDE_SPAWN_CLAUDE_ARGS" not in child_env, (
        f"the recovered session must not carry its own launch args forward "
        f"in its environment, got: {_read_spawn_namespace(child_env_file)!r}"
    )

    # --- level 2: what that session's next /spawn would actually run ------
    grandchild_argv_file = tmp_path / "grandchild_argv.bin"
    _write_fake_claude_capturing_argv(bin_dir, grandchild_argv_file)

    result2 = _run_spawn(child_env, tmp_path)
    assert result2.returncode == 0, f"stderr: {result2.stderr.decode()}"

    grandchild_argv = _read_argv(grandchild_argv_file)
    assert "--resume" not in grandchild_argv, (
        f"a session spawned from within the recovered session must be FRESH, "
        f"not a resume of its spawner -- got: {grandchild_argv!r}"
    )
    assert not any("poisoned-parent-session" in tok for tok in grandchild_argv), (
        f"the spawner's own resume target must not reach the grandchild's "
        f"argv anywhere, got: {grandchild_argv!r}"
    )


def test_sanitization_preserves_launcher_stamped_record_identity(
    tmp_path: pathlib.Path,
) -> None:
    """The not-over-broad lock, in the two-way style of
    test_sibling_parentage_two_way_into_hook_record: identity must survive
    on the session-registry RECORD even though it no longer travels in the
    child's environment.

    CLAUDE_SPAWN_ROLE / TASK_ID are launcher-side inputs. They are stamped
    by the ``python3 ... launching`` write, which runs in its own subprocess
    BEFORE and OUTSIDE $inner -- so a payload-level unset cannot reach it.
    The child itself has no consumer for them: session_hooks.run_session_start
    reads identity from the environment only in its ``except
    FileNotFoundError`` branch, and a spawn-claude.sh child provably has a
    record at its slug already (CLAUDE_SPAWN_SESSION_ID is exported only
    when SESSION_RECORD_DIR is non-empty), so that branch is unreachable
    here.

    Stripping them is in fact corrective: a leaked inherited identity used
    to resolve as ``implementer:<project>#<id>`` on an unrelated session --
    the same leak
    orchestrator/tests/_session_hook_fixtures.py::isolate_hook_env exists
    to defend against.
    """
    bin_dir = _make_bin_dir(tmp_path)
    capture_file = tmp_path / "captured_env.bin"
    _write_fake_claude_dumping_full_env(bin_dir, capture_file)
    _write_foreground_terminal(bin_dir, "xterm")

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_ROLE"] = "implementer"
    env["CLAUDE_SPAWN_TASK_ID"] = "9999"

    result = _run_spawn(env, tmp_path)
    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.role == "implementer", (
        f"the launching write runs before/outside $inner, so the payload's "
        f"unset must not disturb the stamped role, got {record.role!r}"
    )
    assert record.task_id == "9999", (
        f"same for the stamped task_id, got {record.task_id!r}"
    )

    captured = _read_spawn_namespace(capture_file)
    assert "CLAUDE_SPAWN_ROLE" not in captured, (
        f"identity belongs on the record, not in the child's environment "
        f"where it would be re-served to the next spawn: {captured!r}"
    )
    assert "CLAUDE_SPAWN_TASK_ID" not in captured, (
        f"same for the task id: {captured!r}"
    )


# ===========================================================================
# task-4058: the macOS Terminal sibling lane must NOT prefix its launch with
# `setsid`. setsid(1) is util-linux and is not installed on stock macOS --
# the only platform that ever auto-selects the `mac-terminal` branch (via
# spawn-claude.sh's `uname == Darwin` arm of emulator selection) -- so the
# prefix made the launch fail 127 into /dev/null, `open` was never reached,
# the child was never launched, and resolve_sibling stamped the session
# record RUNNING regardless: a false liveness signal. No test in this file
# reached the mac-terminal branch at all before this task, which is why it
# survived.
# ===========================================================================


def _write_setsid_shim(
    bin_dir: pathlib.Path, marker: pathlib.Path, *, passthrough: bool
) -> None:
    """Write a fake ``setsid`` that appends its argv to *marker* (one line per
    call), then either refuses to run its arguments or passes them through.

    ``passthrough=False`` -- exit 127 WITHOUT exec'ing the arguments. This
    reproduces stock macOS, where ``setsid(1)`` -- a util-linux tool -- is
    simply not installed: the program setsid was asked to run never executes
    and the caller sees 127. ``_base_env`` prepends *bin_dir* to PATH, so the
    shim shadows the host's real /usr/bin/setsid and the condition becomes
    reproducible headlessly on the Linux merge worker instead of only on a
    Darwin host.

    ``passthrough=True`` -- record, then ``exec "$@"`` so the launch still
    proceeds. The positive counterpart, used by the scope guard below to
    prove a branch still routes its launch through setsid.

    The argv marker is a positive signal a genuinely setsid-free PATH could
    not give: it lets a test assert that a branch invoked setsid ZERO times,
    or that a particular launch was not prefixed with it -- which is the
    actual fix contract. Note that spawn-claude.sh's ``_detach`` probes
    setsid functionally (``setsid true``) before using it, so the marker also
    records that probe's own argv line whenever the probe runs -- read it
    per-line (``_recorded_argv_lines``), not as a whole.
    """
    tail = 'exec "$@"' if passthrough else "exit 127"
    p = bin_dir / "setsid"
    p.write_text(
        f'#!/usr/bin/env bash\n'
        f'echo "$*" >> {marker!s}\n'
        f'{tail}\n'
    )
    p.chmod(0o755)


def _recorded_argv_lines(marker: pathlib.Path) -> list[str]:
    """Return the argv lines an argv-recording shim appended to *marker*.

    Empty list when the shim was never invoked at all (the marker file is
    only created by the first call), so callers can assert absence and
    content through one accessor.
    """
    if not marker.exists():
        return []
    return [line for line in marker.read_text().splitlines() if line.strip()]


def _write_fake_open(
    bin_dir: pathlib.Path, marker: pathlib.Path, *, rc: int = 0
) -> None:
    """Write a fake macOS ``open`` that records its argv to *marker* and
    returns immediately -- running the script it was handed when *rc* is 0.

    Mirrors real ``open -a Terminal <script>``: LaunchServices takes the
    handoff and ``open`` exits without waiting for Terminal.app -- which is
    precisely why the mac lane is already detached and needs no setsid, and
    why it is the one sibling lane that can check its launcher's exit status
    without giving up fire-and-forget. Linux ships no ``open`` at all, so
    this fake is what makes the branch runnable headlessly.

    A nonzero *rc* stands in for a genuine launch failure (Terminal.app
    absent or unregistered, an unreadable tmpscript, a LaunchServices
    error): the argv is still recorded, but nothing is executed.
    """
    p = bin_dir / "open"
    p.write_text(
        f'#!/usr/bin/env bash\n'
        f'echo "$*" >> {marker!s}\n'
        f'[ {rc:d} -ne 0 ] && exit {rc:d}\n'
        f'shift 2\n'
        f'bash "$1" &\n'
        f'exit 0\n'
    )
    p.chmod(0o755)


def test_mac_terminal_sibling_launches_child_without_setsid(
    tmp_path: pathlib.Path,
) -> None:
    """The mac-terminal sibling lane must actually launch its child on a host
    that has no ``setsid`` -- i.e. on every macOS host.

    Reaches the branch via ``CLAUDE_TERMINAL_CMD=mac-terminal``:
    spawn-claude.sh dispatches on ``first_word="${emulator%% *}"`` and
    $CLAUDE_TERMINAL_CMD is the highest-priority source of $emulator, so the
    literal string routes into the exact same arm a real Darwin host reaches
    via the ``uname == Darwin`` auto-select in emulator selection. That keeps
    this test headless and unconditional on the Linux merge worker -- where
    this regression would otherwise never be caught -- rather than a
    skipif(platform != Darwin) that is dead code on every machine that runs
    CI.

    RED before the fix: ``setsid open -a Terminal ...`` fails 127 into
    /dev/null, ``open`` is never reached, the child never starts, and yet
    resolve_sibling stamps the record RUNNING anyway. GREEN once the
    ``setsid`` prefix is dropped from that one launch.
    """
    bin_dir = _make_bin_dir(tmp_path)
    started = tmp_path / "started"
    done = tmp_path / "done"
    _write_fake_claude_slow_with_markers(bin_dir, started, done, sleep_secs=20)

    setsid_marker = tmp_path / "setsid_argv"
    _write_setsid_shim(bin_dir, setsid_marker, passthrough=False)
    open_marker = tmp_path / "open_argv"
    _write_fake_open(bin_dir, open_marker)

    env = _base_env(bin_dir, "mac-terminal")
    env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    # Snapshot immediately -- must reflect the state at the moment
    # spawn-claude.sh returned, not after the started-marker poll below.
    # Fire-and-forget must SURVIVE the fix, not be traded away for it.
    done_existed_at_return = done.exists()
    assert not done_existed_at_return, (
        "the mac-terminal sibling lane must return WITHOUT waiting for the "
        "child to finish -- the done-marker must not exist yet at the moment "
        "spawn-claude.sh returns"
    )

    # THE RED GATE, waited on FIRST: reaching `open` at all is where the
    # regression actually surfaces, so the failure carries that diagnosis
    # rather than the generic started-marker timeout that would otherwise
    # fire one assertion later and say nothing about the cause.
    try:
        _wait_for_path_scaled(open_marker, 5)
    except AssertionError as exc:
        raise AssertionError(
            "the mac-terminal sibling lane must reach `open` -- with a "
            "`setsid` prefix in place it never does, because setsid is "
            "absent on macOS and the 127 is swallowed by >/dev/null"
        ) from exc

    recorded_open = open_marker.read_text()
    assert "-a Terminal" in recorded_open, (
        f"`open` must still be handed the Terminal.app application flag, "
        f"got {recorded_open!r}"
    )

    # Reaching `open` is necessary but not sufficient -- the child itself
    # must actually come up.
    _wait_for_path_scaled(started, 5)

    # Checked AFTER the waits above, so any invocation at all would already
    # have been recorded by the time this runs.
    assert _recorded_argv_lines(setsid_marker) == [], (
        f"the mac-terminal branch must not invoke `setsid` at all -- macOS "
        f"does not ship it -- but it was called with "
        f"{_recorded_argv_lines(setsid_marker)!r}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.RUNNING, (
        f"expected a best-effort refresh to RUNNING, got {record.status}"
    )
    # ...and, given the started-marker assertion above, that RUNNING stamp is
    # now a TRUTHFUL liveness signal. Before the fix resolve_sibling wrote the
    # same RUNNING for a child that had never been launched at all -- the
    # false-liveness bug this task exists to close.


def test_xterm_sibling_still_detaches_via_setsid(tmp_path: pathlib.Path) -> None:
    """Scope guard: the xterm sibling lane must STILL route its launch through
    ``setsid``.

    Passes both before and after the mac-terminal fix. It exists to fail an
    over-broad repair: ``setsid`` appears at five launch sites in
    spawn-claude.sh and only the mac one is wrong, so the obvious wrong edit
    is "strip setsid everywhere". xterm/kitty/konsole launch real child
    processes that must outlive the launcher, so setsid stays there; only the
    mac lane -- where ``open`` hands off to LaunchServices and setsid is not
    installed in the first place -- drops it.

    Nothing else in this suite pins setsid on those lanes:
    test_sibling_mode_foreground_emulator_is_fire_and_forget still passes
    without it, because the trailing ``&`` and the stdio redirect alone
    satisfy its fire-and-forget assertions. This closes that hole
    behaviourally -- a recording pass-through shim proves the invocation --
    rather than by grepping the source.
    """
    bin_dir = _make_bin_dir(tmp_path)
    started = tmp_path / "started"
    done = tmp_path / "done"
    _write_fake_claude_slow_with_markers(bin_dir, started, done, sleep_secs=20)
    _write_foreground_terminal(bin_dir, "xterm")

    setsid_marker = tmp_path / "setsid_argv"
    _write_setsid_shim(bin_dir, setsid_marker, passthrough=True)

    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    done_existed_at_return = done.exists()
    assert not done_existed_at_return, (
        "the xterm sibling lane must still be fire-and-forget -- the "
        "done-marker must not exist yet at the moment spawn-claude.sh returns"
    )

    _wait_for_path_scaled(started, 5)

    recorded = _recorded_argv_lines(setsid_marker)
    assert recorded, (
        "the xterm sibling lane launches a real child process that must "
        "outlive this script, so it must STILL be prefixed with `setsid` -- "
        "the mac-terminal fix must not be applied to this branch"
    )
    # Per-line, and by the launch line specifically: _detach also probes
    # `setsid true` for availability before using it, so mere marker
    # presence would be satisfied by the probe alone.
    assert any(line.split()[0] == "xterm" for line in recorded), (
        f"`setsid` must prefix the xterm launch ITSELF, not merely be probed "
        f"for availability; recorded calls: {recorded!r}"
    )


def test_custom_launcher_sibling_launches_child_on_a_setsid_free_host(
    tmp_path: pathlib.Path,
) -> None:
    """The custom-launcher (`*)`) sibling lane must launch its child on a host
    where `setsid` does not work -- the same false-liveness bug the
    mac-terminal lane had, one case below it.

    macOS is the platform whose missing setsid(1) motivated this fix, and any
    macOS user who points $CLAUDE_TERMINAL_CMD at a launcher other than
    Terminal (iTerm, wezterm, alacritty, a wrapper script) lands here, not in
    the mac-terminal branch: a literal ``setsid "${_emcmd[@]}" ...`` fails 127
    into /dev/null, the emulator is never launched, and resolve_sibling stamps
    the record RUNNING regardless. Point-patching only the mac-terminal branch
    would have left that live.

    The fix is spawn-claude.sh's ``_detach``, whose functional setsid probe
    degrades to the plain ``&`` + stdio redirect when setsid cannot run --
    a weaker detach than a new session, but a child that is actually
    launched rather than a silent no-launch. Note this test does NOT assert
    setsid is unused in general (see the xterm scope guard above, which
    requires the opposite where setsid works) -- only that the LAUNCH is not
    routed through a setsid that cannot run it.
    """
    bin_dir = _make_bin_dir(tmp_path)
    started = tmp_path / "started"
    done = tmp_path / "done"
    _write_fake_claude_slow_with_markers(bin_dir, started, done, sleep_secs=20)
    # "custom-term" matches no known emulator name, so it routes to the *)
    # branch -- the same convention DETACHING_NAMES documents at the top.
    _write_foreground_terminal(bin_dir, "custom-term")

    setsid_marker = tmp_path / "setsid_argv"
    _write_setsid_shim(bin_dir, setsid_marker, passthrough=False)

    env = _base_env(bin_dir, "custom-term")
    env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"

    # Snapshot immediately -- fire-and-forget must survive the degraded
    # (setsid-less) detach too, so the caller is not left holding the pipe.
    done_existed_at_return = done.exists()
    assert not done_existed_at_return, (
        "the custom-launcher sibling lane must return WITHOUT waiting for "
        "the child to finish, even when it had to detach without setsid"
    )

    # THE RED ASSERTION: before the fix the literal `setsid` prefix fails 127
    # into /dev/null and the emulator is never launched at all. Wrapped so
    # the regression reports that diagnosis rather than a bare marker
    # timeout that says nothing about the cause.
    try:
        _wait_for_path_scaled(started, 5)
    except AssertionError as exc:
        raise AssertionError(
            "the custom-launcher sibling lane must launch its child even "
            "where setsid cannot run -- a literal `setsid` prefix drops the "
            "launch entirely, failing 127 into /dev/null"
        ) from exc

    recorded = _recorded_argv_lines(setsid_marker)
    assert not any(line.split()[0] == "custom-term" for line in recorded), (
        f"the launch must not be routed through a setsid that cannot run it "
        f"-- doing so drops the launch entirely; recorded calls: {recorded!r}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.RUNNING, (
        f"expected a best-effort refresh to RUNNING, got {record.status}"
    )


def test_mac_terminal_sibling_open_failure_yields_127_not_a_running_record(
    tmp_path: pathlib.Path,
) -> None:
    """A failed ``open`` in the mac-terminal sibling lane must surface as the
    127 launcher-failure verdict, not as a RUNNING record.

    Dropping the setsid prefix closes one cause of a false RUNNING stamp; a
    discarded ``open`` exit status is another one of the same shape
    (Terminal.app absent or unregistered, an unreadable tmpscript, a
    LaunchServices error). ``open`` returns as soon as LaunchServices takes
    the handoff, so this lane -- uniquely among the sibling lanes -- can
    branch on that status without giving up fire-and-forget, which is why it
    runs in the foreground rather than behind a trailing ``&``.

    127 is the script's documented genuine-launcher-failure code and is what
    the branch's own non-sibling path already returns for the same failure.
    The record is left LAUNCHING (never refreshed to RUNNING) for the normal
    stale-pid reaper.
    """
    bin_dir = _make_bin_dir(tmp_path)
    started = tmp_path / "started"
    done = tmp_path / "done"
    _write_fake_claude_slow_with_markers(bin_dir, started, done, sleep_secs=20)

    setsid_marker = tmp_path / "setsid_argv"
    _write_setsid_shim(bin_dir, setsid_marker, passthrough=False)
    open_marker = tmp_path / "open_argv"
    _write_fake_open(bin_dir, open_marker, rc=1)

    env = _base_env(bin_dir, "mac-terminal")
    env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = _run_spawn(env, tmp_path)

    assert result.returncode == 127, (
        f"a failed `open` must yield the 127 launcher-failure verdict, got "
        f"{result.returncode}; stderr: {result.stderr.decode()}"
    )
    assert _recorded_argv_lines(open_marker), (
        "the branch must have attempted the launch at all -- otherwise this "
        "test would pass for the wrong reason"
    )
    assert not started.exists(), (
        "nothing may have been launched when `open` itself failed"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.status == session_records.Status.LAUNCHING, (
        f"a session that never launched must not be stamped RUNNING -- the "
        f"record must stay LAUNCHING for the stale-pid reaper, got "
        f"{record.status}"
    )


# ===========================================================================
# task-5137: a CREATED-but-EMPTY sentinel must never yield an empty exit code
# ===========================================================================
# esc-4389-4. spawn-claude.sh's finish() read the sentinel with
# `rc=$(cat "$sentinel" 2>/dev/null || echo 127)`. The `|| echo 127` fallback
# only fires when `cat` FAILS -- but `cat` on a zero-length file SUCCEEDS and
# prints nothing, so rc became the empty string and was propagated into both
# consumers verbatim:
#
#     usage: session_registry exit [-h] --record RECORD --code CODE
#     session_registry exit: error: argument --code: invalid int value: ''
#     ./skills/spawn/spawn-claude.sh: line 509: exit: : numeric argument required
#     exit=2
#
# Two distinct damages: the caller sees bash's own usage code 2 instead of a
# documented spawn verdict, and the session-registry record is left
# un-updated because the CLI died in argument parsing.
#
# The gap is real because `>` creates and truncates BEFORE the write lands,
# and every readiness gate in the script tests `[ -f "$sentinel" ]` only --
# the create-then-write defect class _wait_for_path(require_nonempty=...)
# (task 4776) already names on the Python side of this file. It is NOT task
# 1643's defect (sentinel never written at all), where absence is
# unambiguous and the `|| echo 127` fallback does fire.


def test_zero_length_sentinel_never_yields_empty_code_or_nonnumeric_exit(
    tmp_path: pathlib.Path,
) -> None:
    """A sentinel that exists but never settles must yield 127, not bash's 2.

    Drives the shortest deterministic path into finish(): the `custom-term`
    dispatch branch -> resolve_detached with launch_rc==0 -> await_sentinel
    returns immediately because the file exists -> finish(). The terminal
    plants the zero-length sentinel itself and never runs the payload, so
    "exists, zero-length, never settles" is a precondition rather than a race
    outcome and the test is deterministic in both directions.

    127 is the right verdict here: the script's documented "no usable exit
    code recovered" code, whose meaning this widens by exactly one clause
    (the sentinel appeared but never settled to a numeric code) rather than
    inventing a new one.
    """
    bin_dir = _make_bin_dir(tmp_path)
    # delay=None: the sentinel is created empty and NEVER settles.
    _write_sentinel_planting_terminal(bin_dir, "custom-term")
    env = _sentinel_test_env(bin_dir, "custom-term", tmp_path)

    result = _run_spawn(env, tmp_path)

    stderr = result.stderr.decode()
    # Verbatim observed failure (esc-4389-4), inlined so a future RED is
    # self-explaining without digging the escalation out.
    observed = (
        "esc-4389-4 observed, verbatim:\n"
        "  session_registry exit: error: argument --code: invalid int value: ''\n"
        "  ./skills/spawn/spawn-claude.sh: line 509: exit: : numeric "
        "argument required\n"
        "  exit=2\n"
        f"this run: rc={result.returncode}\nstderr:\n{stderr}"
    )

    assert b"numeric argument required" not in result.stderr, (
        f"finish() must never run `exit \"\"` -- it read an empty sentinel as "
        f"the exit code.\n{observed}"
    )
    assert b"invalid int value: ''" not in result.stderr, (
        f"session_registry must never be handed an empty --code.\n{observed}"
    )
    assert result.returncode == 127, (
        f"an unsettled sentinel must yield the documented 127 "
        f"(no usable exit code recovered), never bash's usage code 2.\n"
        f"{observed}"
    )

    # The registry half of the defect, which the exit code alone cannot see:
    # asserting the record was actually UPDATED is strictly stronger than
    # grepping stderr, because a CLI call that dies in argument parsing
    # leaves the record stale rather than absent.
    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.exit_code == 127, (
        f"the session record must carry a well-formed integer exit code, got "
        f"{record.exit_code!r} (status {record.status}).\n{observed}"
    )


# The sibling of the test above, covering _sentinel_settled's OTHER rejection
# arm. Its predicate rejects two things -- the empty string (`''`) and any
# non-numeric byte (`*[!0-9]*`) -- and the empty arm is what the never-settling
# and late-settling tests exercise. Without this test, deleting `*[!0-9]*` from
# the case glob leaves the whole suite green while `exit garbage` /
# `--code garbage` reproduces the very class of crash this task closes: bash's
# "numeric argument required" -> exit 2, and an argparse rejection that leaves
# the record un-updated. Non-numeric content is what a truncated or corrupt
# read looks like when it is not zero-length.


def test_non_numeric_sentinel_is_rejected_like_an_empty_one(
    tmp_path: pathlib.Path,
) -> None:
    """A sentinel holding non-numeric content must yield 127, not bash's 2.

    Same deterministic `custom-term` path as the never-settling test, but the
    planting terminal writes the garbage SYNCHRONOUSLY (delay=0) before
    exiting, so the content is already in place the first time finish() reads
    it. A backgrounded writer would race finish()'s first poll and could pass
    by reading the file while still empty -- i.e. through the `''` arm, never
    touching the arm this test exists to cover.
    """
    bin_dir = _make_bin_dir(tmp_path)
    GARBAGE = "garbage"
    _write_sentinel_planting_terminal(
        bin_dir, "custom-term", delay=0, code=GARBAGE
    )
    env = _sentinel_test_env(bin_dir, "custom-term", tmp_path)

    result = _run_spawn(env, tmp_path)

    stderr = result.stderr.decode()
    context = f"planted sentinel content={GARBAGE!r}, rc={result.returncode}\nstderr:\n{stderr}"

    assert b"numeric argument required" not in result.stderr, (
        f"finish() must never run `exit` on non-numeric sentinel content -- "
        f"the `*[!0-9]*` rejection arm of _sentinel_settled is what prevents "
        f"it.\n{context}"
    )
    assert b"invalid int value" not in result.stderr, (
        f"session_registry must never be handed a non-integer --code.\n{context}"
    )
    assert result.returncode == 127, (
        f"a sentinel that never settles to a NUMERIC code must yield the "
        f"documented 127, never bash's usage code 2.\n{context}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.exit_code == 127, (
        f"the session record must carry a well-formed integer exit code, got "
        f"{record.exit_code!r} (status {record.status}).\n{context}"
    )


# The counterpart to the never-settling test, and the reason step-2's fallback
# alone is not the whole fix: degrading EVERY racing spawn to 127 would
# silently destroy the session's real exit code -- a liveness-signal regression traded
# for the crash. This is the faithful reproduction of the production race:
# the code IS on its way, and a reader that gives up on the first empty read
# throws it away. MEASURED against the pre-fix script this exits 2; against
# the content-aware read alone it exits 127; only a bounded re-poll recovers 3.


def test_late_settling_sentinel_recovers_the_sessions_own_code_not_127(
    tmp_path: pathlib.Path,
) -> None:
    """A sentinel that settles late must yield the session's OWN code.

    Same deterministic `custom-term` path as the test above, but the planting
    terminal backgrounds a delayed `echo 3 > "$s"` after creating the file
    empty -- so finish() observes exactly the production window (sentinel
    exists, content not yet there) with a real code arriving shortly after.
    """
    bin_dir = _make_bin_dir(tmp_path)

    # Timing budget -- DERIVED, not guessed, and deliberately not inherited.
    #
    # WRITE_DELAY is a *deliberately injected* wall-clock sleep inside the
    # fake terminal: it does NOT stretch with host load, which is exactly the
    # situation _wait_for_path_scaled's `extra_secs` parameter documents. The
    # grace it must fit inside DOES need to stretch, so it is set explicitly
    # via _load_scaled_grace(5) rather than inheriting _base_env's fixed
    # SPAWN_LAUNCH_GRACE_SECS="2" pin. On an idle host that floor gives 5s
    # against a 0.5s write -- 10x margin -- and it only grows under load.
    WRITE_DELAY = 0.5
    SESSION_EXIT_CODE = 3

    _write_sentinel_planting_terminal(
        bin_dir, "custom-term", delay=WRITE_DELAY, code=SESSION_EXIT_CODE
    )
    env = _sentinel_test_env(bin_dir, "custom-term", tmp_path)
    grace = _load_scaled_grace(5)
    env["SPAWN_LAUNCH_GRACE_SECS"] = str(grace)

    # `grace` is ALREADY load-scaled, so per _run_spawn's docstring this must
    # be passed with scale_timeout=False -- scaling it a second time would
    # discard this site's own derivation instead of honoring it. The margin
    # covers the grace the script may spend re-polling plus the injected
    # sleep plus normal subprocess startup.
    result = _run_spawn(
        env,
        tmp_path,
        timeout=int(grace + WRITE_DELAY + _spawn_run_budget(20)),
        scale_timeout=False,
    )

    stderr = result.stderr.decode()
    context = (
        f"rc={result.returncode}, grace={grace}s, injected write delay="
        f"{WRITE_DELAY}s\nstderr:\n{stderr}"
    )

    # Same guards as the never-settling test: neither consumer may ever see
    # the empty string, whatever else this run does.
    assert b"numeric argument required" not in result.stderr, (
        f"finish() must never run `exit \"\"`.\n{context}"
    )
    assert b"invalid int value: ''" not in result.stderr, (
        f"session_registry must never be handed an empty --code.\n{context}"
    )

    assert result.returncode == SESSION_EXIT_CODE, (
        f"a sentinel that settles within the launch grace must yield the "
        f"session's OWN exit code {SESSION_EXIT_CODE} -- not 127 (the "
        f"content-aware read giving up on the first empty poll, destroying a "
        f"live exit code) and not 2 (the pre-fix empty-string crash).\n"
        f"{context}"
    )

    fleet_root = pathlib.Path(env["CLAUDE_FLEET_ROOT"])
    record_path = _find_one_record(fleet_root)
    record = session_records.SessionRecord.from_json(record_path.read_text())
    assert record.exit_code == SESSION_EXIT_CODE, (
        f"the session record must carry the session's own exit code, got "
        f"{record.exit_code!r} (status {record.status}).\n{context}"
    )


# The WRITER half of task 5137. The two tests above harden the READER against
# any writer we do not control; this one closes the window at the source for
# OUR payload, which is what makes it correct to leave all eight `-f`
# existence gates in spawn-claude.sh untouched: a same-directory rename means
# the sentinel PATH only ever appears fully written, so every one of them is
# content-correct without being rewritten.
#
# Asserted at RUNTIME via a PATH-shadowed `mv` recorder, not by grepping the
# script. The two obvious alternatives both fail: grepping the source for
# `mv`/`.tmp` pins the author's wording rather than the program's behaviour
# and would pass against a commented-out line; polling the sentinel path
# during a real spawn hoping to catch it existing-and-empty can only fail
# probabilistically, so it could never go reliably RED -- a flaky test
# shipped to fix a flake. The recorder observes an actual runtime fact and is
# deterministic in both directions.


# Terminator line between recorded `mv` calls. Argv is logged ONE ITEM PER
# LINE rather than space-joined, so a path containing whitespace cannot be
# silently re-split into two fields by the parse below -- pytest's tmp_path is
# derived from the test name and is safe today, but that is not a property
# this file controls.
_MV_CALL_END = "--end-of-mv-call--"


def _write_mv_recorder(bin_dir: pathlib.Path, log: pathlib.Path) -> None:
    """Shadow `mv` on the payload's PATH, recording argv then renaming for real.

    _base_env already puts *bin_dir* first on PATH and the payload inherits
    it, so this shim sees every rename the payload performs.

    The real `mv` is resolved ONCE here with shutil.which and interpolated as
    an absolute path, rather than re-resolved in the shim against a pinned
    ``PATH=/usr/bin:/bin``. That pin is not where `mv` lives on every platform
    this repo could run on (a Nix-style tree, say), and there the payload's
    publish would break and surface as an unrelated exit-code mismatch. An
    absolute exec also cannot recurse back into this shim, which is what the
    PATH reset was for.

    Both interpolated paths are shell-quoted; see _MV_CALL_END for why argv is
    recorded one item per line.
    """
    real_mv = shutil.which("mv")
    assert real_mv is not None, "no real `mv` on PATH to delegate to"
    # shutil.which reads THIS process's PATH, which never contains bin_dir
    # (only the spawn subprocess's env does) -- assert it anyway, since a
    # shim exec'ing itself would fork-bomb rather than fail a assertion.
    assert not real_mv.startswith(str(bin_dir)), (
        f"the recorder must delegate to the real mv, not itself: {real_mv!r}"
    )
    p = bin_dir / "mv"
    p.write_text(
        "#!/usr/bin/env bash\n"
        "{ printf '%s\\n' \"$@\"; printf '%s\\n' "
        f"{shlex.quote(_MV_CALL_END)}; }} >> {shlex.quote(str(log))}\n"
        f"exec {shlex.quote(real_mv)} \"$@\"\n"
    )
    p.chmod(0o755)


def _read_mv_calls(log: pathlib.Path) -> list[list[str]]:
    """Parse _write_mv_recorder's log into one argv list per recorded call."""
    if not log.exists():
        return []
    calls: list[list[str]] = []
    current: list[str] = []
    for line in log.read_text().splitlines():
        if line == _MV_CALL_END:
            calls.append(current)
            current = []
        else:
            current.append(line)
    return calls


def test_payload_publishes_sentinel_by_atomic_rename(tmp_path: pathlib.Path) -> None:
    """The payload must publish the sentinel by rename, never by a direct `>`.

    A NORMAL happy-path spawn -- the real foreground terminal and a fake
    claude exiting 3 -- so the genuine $inner EXIT trap runs and the assertion
    is about the shipped payload, not a stand-in.
    """
    bin_dir = _make_bin_dir(tmp_path)
    SESSION_EXIT_CODE = 3
    _write_fake_claude(bin_dir, exit_code=SESSION_EXIT_CODE)
    _write_foreground_terminal(bin_dir, "xterm")
    mv_log = tmp_path / "mv_argv"
    _write_mv_recorder(bin_dir, mv_log)
    env = _sentinel_test_env(bin_dir, "xterm", tmp_path)

    result = _run_spawn(env, tmp_path)

    assert result.returncode == SESSION_EXIT_CODE, (
        f"the atomic publish must be additive to the exit-code contract: "
        f"expected {SESSION_EXIT_CODE}, got {result.returncode}\n"
        f"stderr: {result.stderr.decode()}"
    )

    recorded = _read_mv_calls(mv_log)
    # The destination is `mv`'s last argv item, so match on that alone -- no
    # re-splitting of a joined line, and no ambiguity with the `.done.tmp`
    # source (which this pattern's anchored `.done` end does not match).
    sentinel_renames = [
        call
        for call in recorded
        if call and re.search(r"spawn-claude-\w+\.done$", call[-1])
    ]
    assert len(sentinel_renames) == 1, (
        f"the payload must publish the sentinel with exactly one rename; "
        f"recorded mv calls: {recorded!r}\n"
        f"an EMPTY log is the pre-fix state: the payload wrote the sentinel "
        f"directly with `>`, which creates and truncates before the write "
        f"lands, so any `-f` gate can observe it existing and zero-length."
    )

    # Source and destination must be the tmp path and the sentinel itself --
    # i.e. the sentinel appears via rename, never via a direct write to its
    # own path, and the rename is same-directory (hence atomic).
    fields = sentinel_renames[0]
    assert len(fields) >= 2, (
        f"a rename must carry at least a source and a destination, got "
        f"{fields!r}"
    )
    dest = fields[-1]
    source = fields[-2]
    assert dest.endswith(".done"), (
        f"the rename DESTINATION must be the sentinel path, got {dest!r} "
        f"(full argv: {sentinel_renames[0]!r})"
    )
    assert source != dest and source.startswith(dest), (
        f"the rename SOURCE must be a different path prefixed by the "
        f"sentinel (a same-directory temp), got source={source!r} "
        f"dest={dest!r}"
    )

    # A failed or half-done publish must not leak: nothing may survive.
    spawn_tmp = pathlib.Path(env["TMPDIR"])
    leftovers = list(spawn_tmp.glob("spawn-claude-*.done.tmp"))
    assert not leftovers, (
        f"the two-step publish must leave no temp file behind, found "
        f"{leftovers!r}"
    )


# ===========================================================================
# task 7489: CLAUDE_SPAWN_BACKEND vocabulary and the t3 lane
# ===========================================================================
# The t3 lane drives orchestrator/src/orchestrator/spawn_t3_lane.py, which
# reaches T3 over /mcp. Here T3 is
# orchestrator/tests/cross_suite_helpers/_fake_t3_server.py's FakeT3Server,
# named by server-runtime.json and paired with this host; the _T3Lane
# responders answer in T3 Code v0.1.6's shapes and, on
# t3_thread_launch, play the child: a transcript carrying the message (which
# names the record dir) and, when asked, a final result.md.

_T3_THREAD_ID = "thread-7489"
_T3_PROJECT_ID = "project-df"


def _path_without_real_t3() -> str:
    dirs = os.environ.get("PATH", "").split(":")
    return ":".join(d for d in dirs if d and not (pathlib.Path(d) / "t3").exists())


def _process_started_at_iso(pid: int) -> str:
    """The process's start instant as T3's server-runtime.json `startedAt` spells it."""
    stat = pathlib.Path(f"/proc/{pid}/stat").read_text()
    start_ticks = int(stat.rpartition(")")[2].split()[19])
    btime = next(
        int(line.split()[1])
        for line in pathlib.Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime ")
    )
    started = datetime.fromtimestamp(btime + start_ticks / os.sysconf("SC_CLK_TCK"), UTC)
    return started.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_t3_home(tmp_path: pathlib.Path, pid: int, started_at: str, origin: str) -> pathlib.Path:
    home = tmp_path / "t3home"
    (home / "userdata").mkdir(parents=True)
    (home / "userdata" / "server-runtime.json").write_text(json.dumps({
        "version": 1, "pid": pid, "port": 3773, "origin": origin,
        "startedAt": started_at, "serviceManaged": True, "serverVersion": "0.1.6",
        "ownerId": "owner-test",
    }))
    return home


_ORCH_MODULE_DIR = _ORCH_SRC / "orchestrator"

# Runs the real module of the same name, except for the verbs listed in
# FAULTING_VERBS, which fault the way spawn_t3_lane.py does (traceback, exit 3).
# With CALL_LOG set, each argv is first appended to it as one JSON line.
_MODULE_PROXY_TEMPLATE = textwrap.dedent('''\
    import json, os, sys
    FAULTING_VERBS = {faulting_verbs!r}
    CALL_LOG = {call_log!r}
    if CALL_LOG is not None:
        with open(CALL_LOG, "a") as log:
            log.write(json.dumps(sys.argv[1:]) + "\\n")
    if sys.argv[1:2] and sys.argv[1] in FAULTING_VERBS:
        print("Traceback (most recent call last):\\nRuntimeError: injected", file=sys.stderr)
        sys.exit(3)
    os.environ["PYTHONPATH"] = {orch_src!r}
    os.execv(sys.executable, [sys.executable, {real_module!r}, *sys.argv[1:]])
''')


def _spawn_script_with_faulting_lane_verbs(
    tmp_path: pathlib.Path, faulting_verbs: set[str], *, registry_call_log: pathlib.Path | None = None,
) -> pathlib.Path:
    """A copy of spawn-claude.sh in a scratch repo tree whose lane module faults on *faulting_verbs*.

    With *registry_call_log*, its session_registry.py logs each argv there.
    """
    repo = tmp_path / "repo"
    script = repo / "skills" / "spawn" / "spawn-claude.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(SPAWN_SCRIPT, script)
    module_dir = repo / "orchestrator" / "src" / "orchestrator"
    module_dir.mkdir(parents=True)
    proxies = (
        ("session_registry.py", set(), registry_call_log),
        ("spawn_t3_lane.py", faulting_verbs, None),
    )
    for name, verbs, call_log in proxies:
        (module_dir / name).write_text(_MODULE_PROXY_TEMPLATE.format(
            faulting_verbs=sorted(verbs), call_log=None if call_log is None else str(call_log),
            orch_src=str(_ORCH_SRC), real_module=str(_ORCH_MODULE_DIR / name),
        ))
    return script


class _T3Lane:
    """A t3-lane spawn: the fake T3 the runtime names, this host paired with it, and the scenario it plays."""

    def __init__(self, tmp_path: pathlib.Path, server: FakeT3Server) -> None:
        self.tmp_path = tmp_path
        self.server = server
        self.bin_dir = _make_bin_dir(tmp_path)
        _write_fake_claude(self.bin_dir, exit_code=0)
        self.emulator_marker = tmp_path / "emulator_used"
        _write_marker_only_failing_terminal(self.bin_dir, "xterm", self.emulator_marker)
        self.cwd = tmp_path / "project"
        self.cwd.mkdir()
        self.env = _base_env(self.bin_dir, "xterm")
        self.env["PATH"] = f"{self.bin_dir}:{_path_without_real_t3()}"
        self.env["CLAUDE_SPAWN_BACKEND"] = "t3"
        self.env["T3CODE_HOME"] = str(_write_t3_home(tmp_path, 1, "2026-10-23T09:09:43.139Z", server.origin))
        self.env["SPAWN_STARTED_GRACE_SECS"] = "20"
        self.spawn_tmp = tmp_path / "spawntmp"
        self.spawn_tmp.mkdir()
        self.env["TMPDIR"] = str(self.spawn_tmp)
        self.registry_log = tmp_path / "registry_calls.log"
        self.script = SPAWN_SCRIPT
        self.scenario: dict[str, Any] = {
            "workspace_root": str(self.cwd),
            "project_archived_at": None,
            "thread_status": "running",
            "latest_run_id": "run-1",
            "archived_after_reads": None,
            "writes_transcript": True,
            "sid": "0b7c2f1e-7489-4c3a-9d1e-5a6b7c8d9e0f",
            "write_result": False,
        }
        self._launched = False
        self._reads = 0
        self.credential = server.write_paired_credential(self.env["CLAUDE_FLEET_ROOT"])
        server.tool_replies |= {
            "t3_project_list": self.answer_project_list,
            "t3_thread_launch": self.answer_launch,
            "t3_thread_read": self.answer_read,
            "t3_thread_wait": self.answer_wait,
            "t3_thread_list": self.answer_thread_list,
        }

    def answer_project_list(self, arguments: Mapping[str, Any]) -> ToolSuccess:
        project = {
            "id": _T3_PROJECT_ID, "title": "df", "workspaceRoot": self.scenario["workspace_root"],
            "archivedAt": self.scenario["project_archived_at"], "deletedAt": None,
        }
        return ToolSuccess({"projects": [project], "nextCursor": None})

    def answer_launch(self, arguments: Mapping[str, Any]) -> ToolSuccess:
        self._launched = True
        message = str(arguments.get("message", ""))
        if self.scenario["writes_transcript"]:
            transcripts = pathlib.Path(self.env["CLAUDE_PROJECTS_DIR"]) / session_records.encode_cwd(str(self.cwd))
            transcripts.mkdir(parents=True, exist_ok=True)
            line = {"type": "user", "message": {"role": "user", "content": message}}
            (transcripts / f"{self.scenario['sid']}.jsonl").write_text(json.dumps(line) + "\n")
        result = re.search(r"write your outcome to: (\S+)", message)
        if self.scenario["write_result"] and result:
            pathlib.Path(result.group(1)).write_text(
                "---\noutcome: done\nchanged: none\naction_needed: none\n---\nDone.\n")
        default_selection = {"instanceId": "claudeAgent", "model": "claude-opus-5-5"}
        return ToolSuccess({
            "threadId": _T3_THREAD_ID, "projectId": _T3_PROJECT_ID, "runId": "run-1", "status": "starting",
            "modelSelection": arguments.get("modelSelection") or default_selection,
        })

    def _archived(self) -> bool:
        after = self.scenario["archived_after_reads"]
        return after is not None and self._reads > after

    def answer_read(self, arguments: Mapping[str, Any]) -> ToolSuccess:
        self._reads += 1
        thread = {
            "threadId": _T3_THREAD_ID, "projectId": _T3_PROJECT_ID, "title": "worker:df#7489 t3-lane-test",
            "status": self.scenario["thread_status"], "latestRunId": self.scenario["latest_run_id"],
            "archived": self._archived(), "settled": False, "worktreePath": None, "runtimeMode": "full-access",
        }
        return ToolSuccess({"thread": thread, "recentRuns": [], "items": [], "nextPosition": None, "hasMore": False})

    def answer_wait(self, arguments: Mapping[str, Any]) -> ToolSuccess:
        return ToolSuccess({
            "threadId": _T3_THREAD_ID, "runId": self.scenario["latest_run_id"],
            "status": self.scenario["thread_status"], "timedOut": False,
        })

    def answer_thread_list(self, arguments: Mapping[str, Any]) -> ToolSuccess:
        listed = self._launched and not self._archived()
        threads = [{"threadId": _T3_THREAD_ID, "status": self.scenario["thread_status"]}] if listed else []
        return ToolSuccess({"projectId": _T3_PROJECT_ID, "threads": threads, "nextCursor": None, "total": len(threads)})

    def run(
        self,
        *,
        skip_perms: str = "true",
        timeout: int = 60,
        start_new_session: bool = False,
        title: str = "worker:df#7489 t3-lane-test",
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            [str(self.script), str(self.cwd), skip_perms, title, "do the thing"],
            env=self.env,
            capture_output=True,
            timeout=_spawn_run_budget(timeout),
            start_new_session=start_new_session,
        )

    def calls(self) -> list[RecordedRequest]:
        return self.server.mcp_requests()

    def started_threads(self) -> list[Any]:
        return self.server.tool_calls("t3_thread_launch")

    def unpair(self) -> None:
        self.credential.unlink()

    def log_registry_calls(self, faulting_lane_verbs: set[str] | None = None) -> None:
        self.script = _spawn_script_with_faulting_lane_verbs(
            self.tmp_path, faulting_lane_verbs or set(), registry_call_log=self.registry_log,
        )

    def registry_exit_calls(self) -> list[list[str]]:
        if not self.registry_log.exists():
            return []
        argvs = [json.loads(line) for line in self.registry_log.read_text().splitlines()]
        return [argv for argv in argvs if argv[:1] == ["exit"]]

    def records(self) -> list[pathlib.Path]:
        return list(pathlib.Path(self.env["CLAUDE_FLEET_ROOT"]).glob("sessions/*/record.json"))

    def record_dir(self) -> str:
        return str(_find_one_record(pathlib.Path(self.env["CLAUDE_FLEET_ROOT"])).parent)

    def record(self) -> session_records.SessionRecord:
        records = self.records()
        assert len(records) == 1, f"expected exactly one record.json, found {records}"
        return session_records.SessionRecord.from_json(records[0].read_text())


@pytest.fixture
def t3_lane(tmp_path: pathlib.Path) -> Iterator[_T3Lane]:
    with FakeT3Server.running() as server:
        yield _T3Lane(tmp_path, server)


def _enter_worktree(lane: _T3Lane) -> pathlib.Path:
    """Spawn from a worktree under the project root, which stays the T3 project."""
    worktree = lane.cwd / ".worktrees" / "7489"
    worktree.mkdir(parents=True)
    lane.cwd = worktree
    return worktree


def test_unknown_spawn_backend_is_bad_usage(t3_lane: _T3Lane) -> None:
    t3_lane.env["CLAUDE_SPAWN_BACKEND"] = "kitty"

    result = t3_lane.run()

    assert result.returncode == 2, f"stderr: {result.stderr.decode()}"
    assert "CLAUDE_SPAWN_BACKEND='kitty'" in result.stderr.decode()
    assert not t3_lane.records(), "bad usage must write no session record"
    assert not t3_lane.calls() and not t3_lane.emulator_marker.exists()


def test_wm_backend_takes_the_emulator_path(t3_lane: _T3Lane) -> None:
    _write_foreground_terminal(t3_lane.bin_dir, "xterm")
    t3_lane.env["CLAUDE_SPAWN_BACKEND"] = "wm"

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert t3_lane.record().status == session_records.Status.EXITED
    assert not t3_lane.calls(), "the wm backend must never call T3"


def test_explicit_t3_lane_refuses_claude_cli_arguments_before_launch(t3_lane: _T3Lane) -> None:
    t3_lane.env["CLAUDE_SPAWN_CLAUDE_ARGS"] = "--resume abc"

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 145, f"stderr: {stderr}"
    assert "CLAUDE_SPAWN_CLAUDE_ARGS" in stderr
    assert "t3 lane" in stderr and "explicitly (CLAUDE_SPAWN_BACKEND=t3)" in stderr
    assert not t3_lane.records(), "a refusal must precede the launching record"
    assert not t3_lane.calls() and not t3_lane.emulator_marker.exists()


@pytest.mark.parametrize(("skip_perms", "runtime_mode"), [
    ("false", "approval-required"),
    ("true", "full-access"),
])
def test_t3_lane_runs_the_thread_in_the_runtime_mode_skip_permissions_picks(
    t3_lane: _T3Lane, skip_perms: str, runtime_mode: str,
) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = t3_lane.run(skip_perms=skip_perms)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    (launch,) = t3_lane.started_threads()
    assert launch["runtimeMode"] == runtime_mode


def test_auto_backend_selects_the_t3_lane_inside_a_t3_hosted_spawner(t3_lane: _T3Lane) -> None:
    t3_lane.env.pop("CLAUDE_SPAWN_BACKEND")
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    t3_lane.env["T3CODE_HOME"] = str(_write_t3_home(
        t3_lane.tmp_path / "hosted", os.getpid(), _process_started_at_iso(os.getpid()), t3_lane.server.origin,
    ))

    # A new session has no controlling tty, as inside a T3-hosted claude.
    result = t3_lane.run(start_new_session=True)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert len(t3_lane.started_threads()) == 1, "auto must have chosen the t3 lane"
    assert not t3_lane.emulator_marker.exists()


def test_auto_backend_without_a_t3_server_takes_the_emulator_path(t3_lane: _T3Lane) -> None:
    _write_foreground_terminal(t3_lane.bin_dir, "xterm")
    t3_lane.env.pop("CLAUDE_SPAWN_BACKEND")
    t3_lane.env["T3CODE_HOME"] = str(t3_lane.tmp_path / "no-t3-home")

    result = t3_lane.run(skip_perms="false", start_new_session=True)

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert "T3 host detection faulted" not in result.stderr.decode()
    assert not t3_lane.calls(), "no server-runtime.json means not T3-hosted"


def test_t3_lane_without_a_credential_or_a_t3_to_self_pair_names_the_pair_verb(t3_lane: _T3Lane) -> None:
    t3_lane.unpair()

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 126, f"stderr: {stderr}"
    assert "t3-mcp-pair-failed" in stderr and "spawn_t3_lane.py pair" in stderr
    assert not t3_lane.started_threads()


def test_t3_lane_with_nothing_answering_the_runtime_origin_says_start_t3_not_pair(t3_lane: _T3Lane) -> None:
    t3_lane.env["T3CODE_HOME"] = str(_write_t3_home(t3_lane.tmp_path / "dead", 1, "2026-10-23T09:09:43.139Z", DEAD_ORIGIN))

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 126, f"stderr: {stderr}"
    assert "descriptor-unreachable" in stderr and "start T3 Code" in stderr
    assert "spawn_t3_lane.py pair" not in stderr


def test_t3_lane_refuses_a_cwd_outside_every_t3_project(t3_lane: _T3Lane) -> None:
    t3_lane.scenario["workspace_root"] = str(t3_lane.tmp_path / "elsewhere")

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 145, f"stderr: {stderr}"
    assert "cwd-outside-projects" in stderr and f"cwd={t3_lane.cwd}" in stderr
    assert "explicitly (CLAUDE_SPAWN_BACKEND=t3)" in stderr
    assert not t3_lane.started_threads()
    assert result.stdout == b"", "a refused spawn names no record"


def test_t3_lane_refuses_a_cwd_only_an_archived_project_contains_naming_its_root(t3_lane: _T3Lane) -> None:
    t3_lane.scenario["project_archived_at"] = "2026-10-30T00:00:00.000Z"

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 145, f"stderr: {stderr}"
    assert f"project-archived: {os.path.realpath(t3_lane.cwd)}" in stderr
    assert not t3_lane.started_threads()


def test_t3_lane_binds_a_worktree_cwd_as_the_projects_existing_worktree(t3_lane: _T3Lane) -> None:
    worktree = _enter_worktree(t3_lane)
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    (launch,) = t3_lane.started_threads()
    assert launch["projectId"] == _T3_PROJECT_ID
    assert launch["workspaceStrategy"] == {"type": "existing_worktree", "worktreePath": str(worktree)}


def test_t3_lane_refuses_a_worktree_t3_does_not_list_with_t3s_own_message(t3_lane: _T3Lane) -> None:
    worktree = _enter_worktree(t3_lane)
    t3_lane.server.tool_replies["t3_thread_launch"] = ToolFailure("invalid_request", "not listed by git worktree list")

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 145, f"stderr: {stderr}"
    assert "cwd-not-project-worktree" in stderr and "not listed by git worktree list" in stderr
    assert f"cwd={worktree}" in stderr
    assert t3_lane.record().display is None


def test_t3_lane_launch_failure_prints_t3s_detail_verbatim_and_is_127(t3_lane: _T3Lane) -> None:
    detail = "50% of %41 \\n \u2014 x"
    t3_lane.server.tool_replies["t3_thread_launch"] = ToolFailure("orchestration_error", detail)

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 127, f"stderr: {stderr}"
    assert f"orchestration_error: {detail}" in stderr


def test_t3_thread_that_fails_before_running_is_failed_to_start(t3_lane: _T3Lane) -> None:
    t3_lane.scenario.update(thread_status="failed", latest_run_id=None, writes_transcript=False)

    result = t3_lane.run()

    assert result.returncode == 144, f"stderr: {result.stderr.decode()}"
    assert t3_lane.record().status == session_records.Status.FAILED_TO_START


def test_t3_child_mode_finishes_on_the_threads_result_file_and_records_the_exit(t3_lane: _T3Lane) -> None:
    t3_lane.log_registry_calls()
    t3_lane.scenario["write_result"] = True

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    record = t3_lane.record()
    assert (record.status, record.exit_code) == (session_records.Status.EXITED, 0)
    assert t3_lane.registry_exit_calls() == [["exit", "--record", t3_lane.record_dir(), "--code", "0"]]
    assert record.claude_session_id == t3_lane.scenario["sid"], "await-started must bind the transcript"
    (launch,) = t3_lane.started_threads()
    assert record.result_file and record.result_file in launch["message"]
    assert not list(t3_lane.spawn_tmp.glob("spawn-claude-t3-prompt-*")), "the prompt temp file must be cleaned up"
    assert result.stdout == b"", "child mode names no record on stdout"


def test_t3_child_mode_finishes_when_the_thread_is_archived(t3_lane: _T3Lane) -> None:
    t3_lane.log_registry_calls()
    t3_lane.scenario["archived_after_reads"] = 1

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    record = t3_lane.record()
    assert (record.status, record.exit_code) == (session_records.Status.EXITED, 0)
    assert t3_lane.registry_exit_calls() == [["exit", "--record", t3_lane.record_dir(), "--code", "0"]]


def test_t3_child_mode_on_a_deleted_thread_is_127_and_records_it(t3_lane: _T3Lane) -> None:
    t3_lane.log_registry_calls()
    t3_lane.server.tool_replies["t3_thread_read"] = replies_in_turn(
        t3_lane.answer_read, ToolFailure("thread_not_found", f"Thread '{_T3_THREAD_ID}' was not found."),
    )

    result = t3_lane.run()

    assert result.returncode == 127, f"stderr: {result.stderr.decode()}"
    assert t3_lane.registry_exit_calls() == [["exit", "--record", t3_lane.record_dir(), "--code", "127"]]


def test_t3_child_mode_wait_fault_reports_a_lost_join_and_records_no_exit(t3_lane: _T3Lane) -> None:
    t3_lane.log_registry_calls(faulting_lane_verbs={"wait"})

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 127, f"stderr: {stderr}"
    assert "JOIN LOST" in stderr and f"{_T3_THREAD_ID} may still be running" in stderr
    assert t3_lane.record_dir() in stderr
    assert t3_lane.record().status == session_records.Status.RUNNING
    assert t3_lane.registry_exit_calls() == [], "a lost join must not write an exit code"


def test_t3_sibling_mode_returns_with_a_running_t3_record(t3_lane: _T3Lane) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    t3_lane.env["CLAUDE_SPAWN_MODEL"] = "sonnet"

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    record = t3_lane.record()
    assert record.status == session_records.Status.RUNNING
    assert record.display is not None and record.display.kind == "t3"
    assert record.display.t3_environment_id == ENVIRONMENT_ID
    (launch,) = t3_lane.started_threads()
    assert launch["modelSelection"] == {"instanceId": "claudeAgent", "model": "sonnet"}
    assert launch["title"] == "worker:df#7489 t3-lane-test"


def _named_successor(spawn: subprocess.CompletedProcess[bytes]) -> dict[str, str]:
    """The `record=… t3_thread_id=…` line a T3 sibling spawn printed, split on its one space and percent-decoded."""
    (line,) = spawn.stdout.decode().splitlines()
    tokens = {key: value for key, _, value in (word.partition("=") for word in line.split(" "))}
    assert tokens.keys() == {"record", "t3_thread_id"}, line
    return {key: urllib.parse.unquote(value) for key, value in tokens.items()}


@pytest.mark.parametrize("fleet_dir", [None, "fleet root é"], ids=["default-root", "spaced-root"])
def test_t3_sibling_spawn_names_its_stamped_record_on_stdout(t3_lane: _T3Lane, fleet_dir: str | None) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    if fleet_dir is not None:
        t3_lane.env["CLAUDE_FLEET_ROOT"] = str(t3_lane.tmp_path / fleet_dir)
        t3_lane.credential = t3_lane.server.write_paired_credential(t3_lane.env["CLAUDE_FLEET_ROOT"])

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert _named_successor(result) == {"record": t3_lane.record_dir(), "t3_thread_id": _T3_THREAD_ID}
    record = t3_lane.record()
    assert record.status == session_records.Status.RUNNING
    assert record.display is not None and record.display.t3_thread_id == _T3_THREAD_ID


_PROXY_ONLY_T3_SETTINGS = {
    "defaultModelSelection": {"instanceId": "claude-proxy", "model": "claude-opus-5-5"},
    "providerInstances": {
        "claudeAgent": {"driver": "claudeAgent", "enabled": False},
        "claude-proxy": {"driver": "claudeAgent", "enabled": True},
    },
}


def _with_proxy_only_settings(lane: _T3Lane) -> _T3Lane:
    settings = pathlib.Path(lane.env["T3CODE_HOME"]) / "userdata" / "settings.json"
    settings.write_text(json.dumps(_PROXY_ONLY_T3_SETTINGS))
    return lane


def test_t3_lane_runs_a_pinned_model_on_the_projects_enabled_instance(t3_lane: _T3Lane) -> None:
    lane = _with_proxy_only_settings(t3_lane)
    lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    lane.env["CLAUDE_SPAWN_MODEL"] = "fable"

    result = lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    (launch,) = lane.started_threads()
    assert launch["modelSelection"] == {"instanceId": "claude-proxy", "model": "fable"}
    record = lane.record()
    assert record.display is not None and record.display.t3_thread_id == _T3_THREAD_ID


@pytest.mark.parametrize(("model", "provider", "settings_override", "expected_stderr"), [
    ("fable", "claudeAgent", {}, "CLAUDE_SPAWN_T3_PROVIDER names it"),
    ("", "claudeAgent", {}, "without CLAUDE_SPAWN_MODEL"),
    ("fable", "", {"defaultModelSelection": None, "providerInstances": {
        "claudeAgent": {"driver": "claudeAgent", "enabled": False},
    }}, "the fallback is disabled"),
])
def test_t3_lane_refuses_a_provider_it_cannot_use_and_writes_no_record(
    t3_lane: _T3Lane, model: str, provider: str, settings_override: dict, expected_stderr: str,
) -> None:
    lane = _with_proxy_only_settings(t3_lane)
    if settings_override:
        settings = pathlib.Path(lane.env["T3CODE_HOME"]) / "userdata" / "settings.json"
        settings.write_text(json.dumps({**_PROXY_ONLY_T3_SETTINGS, **settings_override}))
    lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    lane.env["CLAUDE_SPAWN_MODEL"] = model
    lane.env["CLAUDE_SPAWN_T3_PROVIDER"] = provider

    result = lane.run()

    assert result.returncode == 145, f"stderr: {result.stderr.decode()}"
    assert expected_stderr in result.stderr.decode()
    assert not lane.records(), "a refused provider must precede the launching record"
    assert not lane.started_threads()


@pytest.mark.parametrize(("spawn_mode", "spawner_env", "expected_parent"), [
    ("child", {"CLAUDE_SPAWN_SESSION_ID": "worker-df-7488-4242"}, "worker-df-7488-4242"),
    ("sibling", {"CLAUDE_SPAWN_SESSION_ID": "worker-df-7488-4242",
                 "CLAUDE_SPAWN_PARENT_ID": "lead-df-7400-4141"}, "lead-df-7400-4141"),
    ("child", {}, None),
])
def test_t3_lane_stamps_the_spawn_parent_on_the_record(
    t3_lane: _T3Lane, spawn_mode: str, spawner_env: dict[str, str], expected_parent: str | None,
) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = spawn_mode
    t3_lane.env.update(spawner_env)
    t3_lane.scenario["write_result"] = True

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    assert t3_lane.record().parent_session_id == expected_parent


@pytest.mark.parametrize("self_exit", [None, "", "true", "0"])
def test_t3_lane_leaves_self_exit_off_unless_the_input_is_exactly_1(
    t3_lane: _T3Lane, self_exit: str | None,
) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    t3_lane.env.pop("CLAUDE_SPAWN_SELF_EXIT", None)
    if self_exit is not None:
        t3_lane.env["CLAUDE_SPAWN_SELF_EXIT"] = self_exit

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    (launch,) = t3_lane.started_threads()
    assert "t3_thread_organize" not in launch["message"] and "exit-requested" not in launch["message"]
    assert t3_lane.record().self_exit is False


_SPAWN_SKILL_DOC = SPAWN_SCRIPT.parents[2] / "skills" / "spawn" / "SKILL.md"
_T3_ACTS = {"settle", "archive"}


def _set_end_of_work_inputs(env: dict[str, str], t3_end: str | None, self_exit: str | None) -> None:
    """Set or clear CLAUDE_SPAWN_T3_END and CLAUDE_SPAWN_SELF_EXIT; None means unset."""
    for key, value in (("CLAUDE_SPAWN_T3_END", t3_end), ("CLAUDE_SPAWN_SELF_EXIT", self_exit)):
        env.pop(key, None)
        if value is not None:
            env[key] = value


@pytest.mark.parametrize(("t3_end", "self_exit", "expected_end", "expected_self_exit"), [
    (None, None, None, False),
    ("none", None, None, False),
    ("", None, None, False),
    ("settle", None, session_records.T3End.SETTLE, False),
    ("archive", None, session_records.T3End.ARCHIVE, True),
    (None, "1", session_records.T3End.ARCHIVE, True),
    ("archive", "1", session_records.T3End.ARCHIVE, True),
])
def test_t3_lane_resolves_the_end_of_work_act_into_the_record_and_the_trailer(
    t3_lane: _T3Lane,
    t3_end: str | None,
    self_exit: str | None,
    expected_end: session_records.T3End | None,
    expected_self_exit: bool,
) -> None:
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    _set_end_of_work_inputs(t3_lane.env, t3_end, self_exit)

    result = t3_lane.run()

    assert result.returncode == 0, f"stderr: {result.stderr.decode()}"
    record = t3_lane.record()
    assert record.t3_end is expected_end
    assert record.self_exit is expected_self_exit
    (launch,) = t3_lane.started_threads()
    prompt = launch["message"]
    assert "exit-requested" not in prompt
    if expected_end is None:
        assert "t3_thread_organize" not in prompt
        return
    (other_act,) = _T3_ACTS - {expected_end.value}
    assert "t3_thread_organize" in prompt
    assert f'"{expected_end.value}"' in prompt and f'"{other_act}"' not in prompt
    assert "Ending a T3 session" in prompt
    assert str(_SPAWN_SKILL_DOC) in prompt
    assert "### Ending a T3 session" in _SPAWN_SKILL_DOC.read_text().splitlines(), "the trailer points at no heading"


@pytest.mark.parametrize(("t3_end", "self_exit", "named"), [
    ("settle", "1", ("CLAUDE_SPAWN_SELF_EXIT=1", "CLAUDE_SPAWN_T3_END=settle")),
    ("Archive", None, ("CLAUDE_SPAWN_T3_END='Archive'",)),
    ("exit", None, ("CLAUDE_SPAWN_T3_END='exit'",)),
])
def test_t3_lane_refuses_a_contradictory_or_unknown_end_of_work_input_before_anything(
    t3_lane: _T3Lane, t3_end: str, self_exit: str | None, named: tuple[str, ...],
) -> None:
    _set_end_of_work_inputs(t3_lane.env, t3_end, self_exit)

    result = t3_lane.run()

    stderr = result.stderr.decode()
    assert result.returncode == 2, f"stderr: {stderr}"
    assert all(name in stderr for name in named), stderr
    assert not t3_lane.records(), "bad usage must write no session record"
    assert not t3_lane.calls(), "bad usage must precede every T3 call"
    assert not t3_lane.emulator_marker.exists()


def test_tmux_lane_notes_once_that_t3_end_does_not_apply_and_stamps_nothing(tmp_path: pathlib.Path) -> None:
    bin_dir = _make_bin_dir(tmp_path)
    prompt_file = tmp_path / "captured_prompt.txt"
    env_file = tmp_path / "captured_env.bin"
    tmux_used = tmp_path / "tmux_used"
    _write_fake_claude_obeying_exit_marker(bin_dir, prompt_file, env_file)
    _write_foreground_terminal(bin_dir, "xterm")
    _write_fake_tmux(bin_dir, tmux_used)
    env = _base_env(bin_dir, "xterm")
    env["CLAUDE_SPAWN_BACKEND"] = "tmux"
    env["CLAUDE_SPAWN_PROJECT"] = "proj"
    _set_end_of_work_inputs(env, "archive", None)

    result = _run_spawn(env, tmp_path)

    stderr = result.stderr.decode()
    assert result.returncode == 0, f"stderr: {stderr}"
    assert len([line for line in stderr.splitlines() if "CLAUDE_SPAWN_T3_END" in line]) == 1, stderr
    record = session_records.SessionRecord.from_json(
        _find_one_record(pathlib.Path(env["CLAUDE_FLEET_ROOT"])).read_text()
    )
    assert record.t3_end is None
    assert record.self_exit is True
    prompt = prompt_file.read_text()
    assert "exit-requested" in prompt and "t3_thread_organize" not in prompt
    assert "CLAUDE_SPAWN_T3_END" not in _read_spawn_namespace(env_file)


@pytest.mark.parametrize("backend", ["wm", "tmux"])
def test_unknown_t3_end_is_bad_usage_on_every_lane(t3_lane: _T3Lane, backend: str) -> None:
    t3_lane.env["CLAUDE_SPAWN_BACKEND"] = backend
    _set_end_of_work_inputs(t3_lane.env, "junk", None)

    result = t3_lane.run()

    assert result.returncode == 2, f"stderr: {result.stderr.decode()}"
    assert "CLAUDE_SPAWN_T3_END='junk'" in result.stderr.decode()
    assert not t3_lane.records(), "bad usage must write no session record"
    assert not t3_lane.emulator_marker.exists()


# PRD §7 B11: a T3-hosted watcher's handoff archives itself only once the
# successor the spawn named on stdout is confirmed by that record.

_HANDOFF_TITLE = "escalation-watcher:df handoff"
_PREDECESSOR_THREAD_ID = "thread-predecessor"


def _seed_watcher_record(lane: _T3Lane, slug_pid: int, **fields: Any) -> pathlib.Path:
    """Write an escalation-watcher record titled like the handoff's successor under the lane's fleet root."""
    root = lane.env["CLAUDE_FLEET_ROOT"]
    slug = session_records.build_session_slug("escalation-watcher", "df", None, slug_pid)
    session_records.write_record(session_records.SessionRecord(
        session_slug=slug, title=_HANDOFF_TITLE, role="escalation-watcher", project="df",
        launcher_pid=os.getpid(), **fields,
    ), root=root)
    return session_records.record_path_for_slug(slug, root=root).parent


def _seed_predecessor(lane: _T3Lane) -> pathlib.Path:
    return _seed_watcher_record(
        lane, os.getpid(), status=session_records.Status.RUNNING, start_ts="2026-11-02T00:00:00+00:00",
        display=session_records.Display(kind="t3", t3_thread_id=_PREDECESSOR_THREAD_ID),
    )


def _seed_older_namesake(lane: _T3Lane) -> pathlib.Path:
    return _seed_watcher_record(
        lane, os.getppid(), status=session_records.Status.LAUNCHING, start_ts="2026-11-01T00:00:00+00:00",
    )


@pytest.mark.parametrize("older_namesake", [False, True], ids=["alone", "older-namesake"])
def test_t3_handoff_confirms_the_successor_the_spawn_named_and_exits_the_predecessor(
    t3_lane: _T3Lane, older_namesake: bool,
) -> None:
    """An executable mirror of skills/spawn/SKILL.md §handoff steps 4-6 on their production surfaces; it does not guard that prose."""
    t3_lane.env["CLAUDE_SPAWN_MODE"] = "sibling"
    own_dir = _seed_predecessor(t3_lane)
    decoy_dir = _seed_older_namesake(t3_lane) if older_namesake else None

    spawn = t3_lane.run(title=_HANDOFF_TITLE)

    assert spawn.returncode == 0, f"stderr: {spawn.stderr.decode()}"
    named = _named_successor(spawn)
    named_dir = pathlib.Path(named["record"])
    assert named_dir not in (own_dir, decoy_dir)
    root = t3_lane.env["CLAUDE_FLEET_ROOT"]
    successor = session_records.read_record(named_dir.name, root=root)
    assert successor.title == _HANDOFF_TITLE
    assert successor.status == session_records.Status.RUNNING
    assert successor.display is not None and successor.display.t3_thread_id == named["t3_thread_id"] == _T3_THREAD_ID

    exit_verb = subprocess.run(
        ["python3", str(_ORCH_MODULE_DIR / "session_registry.py"), "exit", "--record", str(own_dir), "--code", "0"],
        env=t3_lane.env, capture_output=True, timeout=60,
    )

    assert exit_verb.returncode == 0, exit_verb.stderr.decode()
    own = session_records.read_record(own_dir.name, root=root)
    assert (own.status, own.exit_code) == (session_records.Status.EXITED, 0)
