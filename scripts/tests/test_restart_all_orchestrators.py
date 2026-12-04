"""Tests for restart-all-orchestrators.sh's `--drain` merge-drain gate
(task 2397, γ of the orchestrator fleet-redeploy PRD).

Drives the script via subprocess against a fake `systemctl` shimmed onto
PATH -- adapted from test_restart_orchestrator.py's single-unit harness,
EXTENDED with `list-units` support and per-unit state so the gate's
per-unit poll loop can be exercised offline. drain_check.py itself is
NOT mocked -- it runs for real against heartbeat JSON files the tests
write directly into a tmp fleet dir (ORCH_FLEET_DIR).
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest
from script_virtual_clock import VirtualClock, install_virtual_clock
from shared.testing_own_time import OwnTimeClock
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

# The repo-wide deploy-clock guard's OWN snapshot/compare (task 3797), reused
# rather than re-implemented here: two copies of the same "(bytes, mtime_ns) or
# absent" comparison would drift the moment the guard tightens what it looks at.
# Importable because conftest.py appends REPO_ROOT to sys.path for this
# directory. Functions only -- importing one of that module's FIXTURES into a
# test module would bind a module-scoped copy that shadows the conftest's.
from df_pytest_isolation import (
    PIPE_CLOSING_LEAKER_SRC,
    WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS,
    assert_synthetic_units,
    deploy_clock_snapshot,
    deploy_clock_violation_reason,
    fleet_dir_redirect_violation_reason,
    load_scaled_grace,
    read_drain_poll_trace,
    read_leaked_pid,
    run_in_new_session,
    run_in_new_session_until,
    run_in_new_session_while_progressing,
    synthetic_unit,
    wait_pid_gone,
    wait_proof_grace_secs,
)

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = Path(__file__).parent.parent / "restart-all-orchestrators.sh"
# SYNTHETIC, not the real `orchestrator-reify.service` this used to be (task
# 3799). The fake systemctl shadows the real one only for as long as its tmpdir
# sits on PATH; an orphaned poll loop that outlives it -- 27.8h in the worst
# case measured for task 3798 -- resolves /usr/bin/systemctl and restarts
# whatever name it was handed. `reify` still names what the fixture stands in
# for, so the tests below keep reading as being about the reify orchestrator.
UNIT_R = synthetic_unit("reify")

FAKE_SYSTEMCTL_SRC = '''#!/usr/bin/env python3
"""Fake `systemctl` for testing restart-all-orchestrators.sh.

Extends test_restart_orchestrator.py's single-unit fake with `list-units`
support and PER-UNIT state. State shape:
    {
      "running_units": [<unit>, ...],
      "units": {<unit>: {"MainPID": int, "ActiveState": str,
                          "ActiveEnterTimestamp": str,
                          "ActiveEnterTimestampMonotonic": int,
                          "scenario": "fresh"|"stale"|"delayed-fresh",
                          "fresh_after": int, "restarted": bool,
                          "post_restart_shows": int,
                          "InvocationID": str}},
      "calls": [...],
    }
`list-units` prints one line per entry in running_units (first
whitespace-delimited field is the unit name, matching the real script's
`awk '{print $1}'` parse). `show -p FIELDS UNIT` and `restart UNIT`
operate on state["units"][UNIT]; a unit with no configured scenario
defaults to "stale" (restart is a no-op, mirroring the single-unit fake's
default). Scenario "delayed-fresh" (task 2967) reports stale for the
first `fresh_after` post-restart `show` calls, then flips fresh --
mirroring tests/scripts/test_restart_all_orchestrators.py's bash
"delayed-fresh" fake's semantics, but keyed by per-unit state
(`restarted`, `post_restart_shows`, `fresh_after`) rather than an env var,
since this fake is already per-unit-state-based.

`show -p InvocationID --value UNIT` (task 5371) prints the unit's
"InvocationID" state key (default: 32 zeros) bare, as the real systemctl
does under --value: the sweep reads it to address its drain request.
"""
import json
import os
import sys
import tempfile
import time

STATE_PATH = os.environ["FAKE_SYSTEMCTL_STATE"]


def _load():
    with open(STATE_PATH) as f:
        return json.load(f)


def _save(state):
    fd, tmp_name = tempfile.mkstemp(dir=os.path.dirname(STATE_PATH) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
        os.replace(tmp_name, STATE_PATH)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _observe_lease(args):
    """Snapshot the in-flight fleet-redeploy lease as of THIS call (task 4755).

    This fake is the only vantage point a test has on the lease while it is
    actually held: it runs as a descendant of restart-all-orchestrators.sh,
    mid-sweep, whereas the test process only ever sees the before and after.

    `pid_cmdline` is what turns "pid is a plausible integer" into "pid is the
    sweep's own": the lease names a pid, and the process wearing that pid
    right now is read straight out of /proc. Resolved HERE rather than in the
    test because the pid is only guaranteed to still be running while the
    sweep that recorded it is mid-flight.
    """
    obs = {"args": args, "observed_at": time.time(), "lease": None, "pid_cmdline": None}
    try:
        with open(os.environ.get("ORCH_FLEET_LEASE", "")) as f:
            obs["lease"] = json.load(f)
    except (OSError, ValueError):
        return obs
    pid = obs["lease"].get("pid") if isinstance(obs["lease"], dict) else None
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:
            return obs
        obs["pid_cmdline"] = raw.replace(b"\\x00", b" ").decode(errors="replace").strip()
    return obs


def _observe_drain_requests():
    """Snapshot every drain request in the fleet dir as of THIS call (task 5371).

    The same vantage point as _observe_lease: this fake runs mid-sweep, so it
    is the only place a test can see which requests the sweep holds at the
    moment each unit is restarted. {filename: parsed body (None if unparseable)}.
    """
    fleet_dir = os.environ.get("ORCH_FLEET_DIR", "")
    seen = {}
    try:
        names = sorted(os.listdir(fleet_dir))
    except OSError:
        return seen
    for name in names:
        if not name.endswith(".drain.json"):
            continue
        try:
            with open(os.path.join(fleet_dir, name)) as f:
                seen[name] = json.load(f)
        except (OSError, ValueError):
            seen[name] = None
    return seen


def main(argv):
    args = [a for a in argv[1:] if a != "--user"]
    if not args:
        return 1
    verb, rest = args[0], args[1:]

    state = _load()
    state.setdefault("calls", []).append(argv[1:])
    state.setdefault("lease_observations", []).append(_observe_lease(args))
    state.setdefault("drain_request_observations", []).append(
        {"args": args, "requests": _observe_drain_requests()}
    )

    if verb == "list-units":
        for unit in state.get("running_units", []):
            print(f"{unit} loaded active running Orchestrator")
        _save(state)
        return 0

    if verb == "restart":
        unit = rest[0] if rest else ""
        units = state.setdefault("units", {})
        ustate = units.setdefault(unit, {})
        scenario = ustate.get("scenario", "stale")
        if scenario == "fresh":
            ustate["MainPID"] = ustate.get("MainPID", 1000) + 1
            ustate["ActiveState"] = "active"
            ustate["ActiveEnterTimestampMonotonic"] = (
                ustate.get("ActiveEnterTimestampMonotonic", 0) + 5_000_000
            )
            ustate["ActiveEnterTimestamp"] = "restarted"
        elif scenario == "delayed-fresh":
            ustate["restarted"] = True
            ustate["post_restart_shows"] = 0
        _save(state)
        return 0

    if verb == "show":
        fields = None
        unit = None
        value_only = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "-p":
                fields = rest[i + 1]
                i += 2
            elif tok == "--value":
                value_only = True
                i += 1
            elif tok.startswith("--property="):
                fields = tok.split("=", 1)[1]
                i += 1
            elif tok.startswith("-"):
                i += 1
            else:
                unit = tok
                i += 1
        ustate = state.get("units", {}).get(unit, {})
        if ustate.get("scenario") == "delayed-fresh" and ustate.get("restarted"):
            ustate["post_restart_shows"] = ustate.get("post_restart_shows", 0) + 1
            if ustate["post_restart_shows"] > ustate.get("fresh_after", 0):
                ustate["MainPID"] = ustate.get("MainPID", 1000) + 1
                ustate["ActiveState"] = "active"
                ustate["ActiveEnterTimestampMonotonic"] = (
                    ustate.get("ActiveEnterTimestampMonotonic", 0) + 5_000_000
                )
                ustate["ActiveEnterTimestamp"] = "restarted"
        current = {
            "MainPID": str(ustate.get("MainPID", 0)),
            "ActiveState": ustate.get("ActiveState", "active"),
            "ActiveEnterTimestamp": ustate.get("ActiveEnterTimestamp", "baseline"),
            "ActiveEnterTimestampMonotonic": str(ustate.get("ActiveEnterTimestampMonotonic", 0)),
            "InvocationID": ustate.get("InvocationID", "0" * 32),
        }
        keys = fields.split(",") if fields else list(current.keys())
        for k in keys:
            print(current.get(k, "") if value_only else f"{k}={current.get(k, '')}")
        _save(state)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_systemctl(tmp_path, *, running_units, units=None):
    """Write a fake multi-unit `systemctl` into <tmp_path>/bin/.

    Returns (bin_dir, state_path).

    Every unit name handed in must be SYNTHETIC (task 3799). This is the
    PATH-shimming seam -- the point where a name starts being answerable by a
    fake that only shadows `systemctl` while its tmpdir lives -- so checking it
    here covers every caller, including the ones nobody has written yet. See
    test_fake_systemctl_rejects_a_real_unit_name for the hazard.
    """
    assert_synthetic_units(
        [*running_units, *(units or {})],
        where="scripts/tests/test_restart_all_orchestrators.py::_make_fake_systemctl",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "systemctl"
    fake.write_text(FAKE_SYSTEMCTL_SRC)
    fake.chmod(0o755)

    state_path = tmp_path / "systemctl_state.json"
    state_path.write_text(json.dumps({
        "running_units": list(running_units),
        "units": units or {},
        "calls": [],
    }))
    return bin_dir, state_path


def _install_fixed_epoch(bin_dir, epoch):
    """Shadow `date +%s` with a constant, delegating every other `date` call.

    The sweep stamps each drain request's requested_ts from `date +%s`, and a
    new-producer heartbeat must echo it back to be read as acknowledged. Fixing
    the clock lets a test write that heartbeat BEFORE the sweep starts, with no
    watcher racing the gate's first poll.
    """
    shim = bin_dir / "date"
    shim.write_text(
        '#!/bin/sh\n'
        f'if [ "$#" -eq 1 ] && [ "$1" = "+%s" ]; then echo {int(epoch)}; '
        'else exec /bin/date "$@"; fi\n'
    )
    shim.chmod(0o755)


def _install_spawn_latency(bin_dir, secs, *, until_first_poll_in=None):
    """Shadow `python3` with a shim that sleeps *secs*, then execs the real one.

    bin_dir is first on the script's PATH, so this delays every interpreter
    start the sweep makes: the fake systemctl (`#!/usr/bin/env python3`) and
    `python3 drain_check.py` alike. It delegates rather than replaces, so
    drain_check.py still runs for real. The real interpreter and the real
    `sleep` are resolved here, before bin_dir is ever on PATH, so the shim
    cannot find itself, nor a virtual-clock `sleep` installed beside it.

    Given *until_first_poll_in*, a gate's poll ledger, only the starts made
    while that ledger is still empty are delayed: those before the first poll.
    """
    real = shutil.which("python3")
    if real is None:
        pytest.fail("no python3 on PATH to delegate the spawn-latency shim to")
    real_sleep = shutil.which("sleep")
    if real_sleep is None:
        pytest.fail("no sleep on PATH for the spawn-latency shim to delay with")
    delay = f"{shlex.quote(real_sleep)} {secs}"
    if until_first_poll_in is not None:
        delay = f"[ -s {shlex.quote(str(until_first_poll_in))} ] || {delay}"
    shim = bin_dir / "python3"
    shim.write_text(f'#!/bin/sh\n{delay}\nexec {shlex.quote(real)} "$@"\n')
    shim.chmod(0o755)


def _write_heartbeat(fleet_dir, unit, **overrides):
    """Write <fleet_dir>/<unit>.json, replacing it ATOMICALLY.

    Written to a sibling tempfile in the same directory and moved into place
    with `os.replace`, mirroring the script's own `stamp_fleet_deploy_clock`
    mktemp + `mv -f` idiom -- rather than `Path.write_text`, which truncates
    the target file before writing its new content. That truncate-then-write
    window is a torn read for any concurrent reader: this function is also
    called from the `_rewrites_on_gate_polls` watcher thread (below) WHILE
    the spawned script polls this same file every
    ORCH_DRAIN_POLL_INTERVAL_SECS, and a poll landing inside the window would
    see a zero-length file -- drain_check.py's `_read_heartbeat` turns a
    `ValueError` from the empty/partial JSON into "absent", a verdict no
    rewrite asked for. `os.replace` is a same-filesystem rename, atomic on
    POSIX, so a concurrent reader always observes either the old content or
    the full new content, never a partial write (reviewer_comprehensive #2).
    """
    fleet_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "unit": unit,
        "merge_idle": True,
        "depth": 0,
        "queue_empty": True,
        "ts_epoch": time.time(),
    }
    payload.update(overrides)
    target = fleet_dir / f"{unit}.json"
    fd, tmp_name = tempfile.mkstemp(
        dir=fleet_dir, prefix=f".{unit}.", suffix=".json.tmp",
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(payload))
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _run_script(bin_dir, state_path, fleet_dir, *extra_args, env=None, timeout=20):
    """Run restart-all-orchestrators.sh with the fake systemctl on PATH.

    ORCH_FLEET_DEPLOY_CLOCK is NOT set here:
    df_pytest_isolation.py::_df_deploy_clocks_unwritten, autoused by every
    conftest, already points it at a tmp file suite-wide (task 3797). A
    per-test override still wins via `env=`, which is applied after the
    os.environ copy below.

    The spawn is SESSION-ISOLATED via run_in_new_session (task 3798), not a
    plain subprocess.run: subprocess.run's timeout kill()s the direct child
    only, and this script forks poll loops that outlived it by up to 27.8h,
    reparented to systemd --user. `_decode` below still applies -- the re-raised
    TimeoutExpired carries the partial output the timeout tests assert on.
    """
    cmd, full_env = _script_invocation(bin_dir, state_path, fleet_dir, extra_args, env)
    return run_in_new_session(cmd, env=full_env, timeout=timeout)


def _run_script_until(
    bin_dir, state_path, fleet_dir, *extra_args, condition, timeout, env=None
):
    """`_run_script`, stopped as soon as *condition* holds.

    Returns df_pytest_isolation.run_in_new_session_until's RunUntilOutcome.
    ``timeout`` is a must-not-hang deadline, paid only when *condition* never
    holds.
    """
    cmd, full_env = _script_invocation(bin_dir, state_path, fleet_dir, extra_args, env)
    return run_in_new_session_until(cmd, condition=condition, env=full_env, timeout=timeout)


class _SweepProgress(NamedTuple):
    verdicts_seen: frozenset[tuple[str, str]]
    systemctl_calls: int


def _sweep_progress(state_path, trace_path) -> _SweepProgress:
    """How far a sweep has got: every DISTINCT gate verdict it has recorded,
    and how many systemctl commands it has issued. Distinct, not the ledger's
    length: a gate re-polling the verdict it already had is waiting, not
    advancing."""
    return _SweepProgress(
        frozenset(read_drain_poll_trace(trace_path, complete_only=True)),
        len(_load_state(state_path)["calls"]),
    )


# Bounds time WITHOUT progress; a correct sweep's longest such stretch is the awaited unit's polls.
_SWEEP_STALL_TIMEOUT_SECS = 15


def _run_sweep_while_progressing(
    bin_dir, state_path, fleet_dir, trace_path, *extra_args, env,
    stall_timeout=_SWEEP_STALL_TIMEOUT_SECS,
    stall_clock: Callable[[int], Callable[[], float]] = OwnTimeClock,
):
    """`_run_script`, stopped as stalled once `_sweep_progress` has not
    changed for *stall_timeout* seconds counted on *stall_clock*, by default
    the script's own time, however long the whole sweep takes.

    On a stall the TimeoutExpired carries the last progress, the ledger and
    the partial output as notes.
    """
    assert env.get("ORCH_DRAIN_POLL_TRACE_FILE") == str(trace_path), (
        "the progress probe reads the ledger at trace_path, so the script must write it there"
    )
    cmd, full_env = _script_invocation(bin_dir, state_path, fleet_dir, extra_args, env)
    try:
        return run_in_new_session_while_progressing(
            cmd, progress=lambda: _sweep_progress(state_path, trace_path),
            stall_timeout=stall_timeout, stall_clock=stall_clock, env=full_env,
        )
    except subprocess.TimeoutExpired as exc:
        exc.add_note(f"last progress={_sweep_progress(state_path, trace_path)!r}")
        exc.add_note(f"ledger={read_drain_poll_trace(trace_path, complete_only=True)!r}")
        exc.add_note(f"stdout={_decode(exc.stdout)!r}")
        exc.add_note(f"stderr={_decode(exc.stderr)!r}")
        raise


# Well above a loaded host's pre-poll interpreter starts, well below the module's pytest timeout.
_PRE_POLL_OWN_TIME_BUDGET_SECS = 60


class _OwnTimeSinceFirstPoll:
    """The sweep's own time since its gate's first complete poll, so a stall
    pin measures the re-polling it pins, not the interpreter starts before it.
    Only _PRE_POLL_OWN_TIME_BUDGET_SECS of that stretch is forgiven, so a sweep
    that never polls still stalls out."""

    def __init__(self, pid: int, *, trace_path: Path) -> None:
        self._own_time = OwnTimeClock(pid)
        self._trace_path = trace_path
        self._first_poll_at: float | None = None

    def __call__(self) -> float:
        now = self._own_time()
        if self._first_poll_at is None and read_drain_poll_trace(
            self._trace_path, complete_only=True,
        ):
            self._first_poll_at = now
        pre_poll = now if self._first_poll_at is None else self._first_poll_at
        return now - min(pre_poll, _PRE_POLL_OWN_TIME_BUDGET_SECS)


def _script_invocation(bin_dir, state_path, fleet_dir, extra_args, env):
    """The argv and env both spawn wrappers run the script with: the fake
    systemctl prepended onto PATH, its state file and the fleet dir pointed
    into the test's tmpdir, then *env* on top.

    SCRIPT is read HERE, at call time, which is what lets the containment
    tests redirect it at a synthetic leaker.
    """
    full_env = dict(os.environ)
    full_env["PATH"] = f"{bin_dir}{os.pathsep}{full_env['PATH']}"
    full_env["FAKE_SYSTEMCTL_STATE"] = str(state_path)
    full_env["ORCH_FLEET_DIR"] = str(fleet_dir)
    if env:
        full_env.update(env)
    return ["bash", str(SCRIPT), *extra_args], full_env


def _load_state(state_path):
    return json.loads(state_path.read_text())


def _assert_poll_ledger(polls, *, at_least, verdict, unit, too_few, context):
    """Assert the poll ledger's COUNT and its VOCABULARY, as two assertions.

    Never one fused assertion: a short ledger means the script was killed or
    returned before polling that often, a wrong record means
    drain_check_verdict wrote the wrong thing. Unrelated causes, so a fused
    message describing only the first sends the next reader chasing a timeout
    for a defect that has nothing to do with timing.
    """
    assert len(polls) >= at_least, (
        f"drain poll ledger holds {len(polls)} record(s), expected >= "
        f"{at_least}. {too_few} ledger={polls!r} {context}"
    )
    assert all(p == (verdict, unit) for p in polls), (
        f"the ledger's COUNT is fine ({len(polls)} >= {at_least}); its "
        f"vocabulary or field order is not. Every record must be "
        f"({verdict!r}, {unit!r}) -- look at drain_check_verdict's trace "
        f"write in restart-all-orchestrators.sh, NOT at any timeout. "
        f"ledger={polls!r} {context}"
    )


def _run_drain_until_polled(bin_dir, state_path, fleet_dir, trace_path, *, verdict, env):
    """Run --drain until UNIT_R has polled *verdict* twice; return
    (completed, polls).

    Two polls prove the gate's wait loop read, slept and re-read without
    proceeding. The gate anchors its busy and unknown graces just after poll
    1, so a caller's grace need only outlast one poll, not this deadline,
    which is a must-not-hang bound. Owns ORCH_DRAIN_POLL_TRACE_FILE.
    """
    polls_needed = 2
    deadline = load_scaled_grace(20)

    def polled_enough():
        polls_so_far = read_drain_poll_trace(trace_path, complete_only=True)
        return polls_so_far.count((verdict, UNIT_R)) >= polls_needed

    try:
        outcome = _run_script_until(
            bin_dir, state_path, fleet_dir, "--drain",
            condition=polled_enough,
            env={**env, "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path)},
            timeout=deadline,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"{UNIT_R} never polled {verdict} {polls_needed} times inside the "
            f"{exc.timeout}s must-not-hang deadline; "
            f"ledger={read_drain_poll_trace(trace_path, complete_only=True)!r} "
            f"stdout={_decode(exc.stdout)!r} stderr={_decode(exc.stderr)!r}"
        )

    polls = read_drain_poll_trace(trace_path)
    completed = outcome.completed
    context = f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
    assert outcome.stopped_on_condition is True, (
        f"the script exited on its own before {UNIT_R} polled {verdict} "
        f"{polls_needed} times, i.e. it stopped waiting (force-fired, proceeded "
        f"or restarted) instead of still polling; ledger={polls!r} {context}"
    )
    _assert_poll_ledger(
        polls, at_least=polls_needed, verdict=verdict, unit=UNIT_R,
        too_few=(
            f"the run was stopped before {UNIT_R} polled {verdict} "
            f"{polls_needed} times."
        ),
        context=context,
    )
    return completed, polls


def test_fleet_dir_is_redirected_away_from_the_live_checkout(
    _df_fleet_dir_redirect, tmp_path_factory,
):
    """ORCH_FLEET_DIR must point somewhere hermetic for the WHOLE session.

    THE CONSEQUENCE of it being unset, which is what this pins: this file's
    _run_script sets ORCH_FLEET_DIR per call, but the defect class is "a spawner
    that forgets" -- and restart-all-orchestrators.sh's FLEET_DIR default and
    drain_check.DEFAULT_FLEET_DIR
    both resolve their fleet dir from `${ORCH_FLEET_DIR:-...}`, so an unset (or
    EMPTY -- `${VAR:-...}` treats those identically) value falls through to the
    machine-global /home/leo/src/dark-factory/data/fleet. A test-spawned drain
    gate then reads five other projects' LIVE production heartbeats and decides
    the real fleet's drain state from them.

    This directory's OWN proof. tests/scripts/test_fleet_dir_isolation.py has
    the mirror: the two roots are wired separately (this one does not load the
    repo-root conftest at all), so a green test in one says nothing about the
    other. Only the WIRING differs between the two copies, so only the wiring is
    duplicated -- the comparison and its messages live once, in
    df_pytest_isolation.fleet_dir_redirect_violation_reason, for the same reason
    deploy_clock_snapshot is imported above rather than re-implemented here. Two
    copies of the assertion body had already drifted in message text before they
    were a day old.

    Takes the redirect from the fixture BY NAME rather than reading os.environ
    bare, so deleting the fixture fails collection with a message naming
    `_df_fleet_dir_redirect` instead of passing off a leftover env var.
    """
    value = os.environ.get("ORCH_FLEET_DIR")
    reason = fleet_dir_redirect_violation_reason(value, tmp_path_factory.getbasetemp())
    assert reason is None, reason

    # The genuinely per-root half: this proves THIS rootdir's conftest bound a
    # LIVE instance of the fixture -- which then either ESTABLISHED the value
    # checked above or ADOPTED one another root's instance had already
    # established (df_pytest_isolation.fleet_dir_redirect_target, task 4890).
    # The two are indistinguishable from here, deliberately: what this pins is
    # that the yielded path and the env var AGREE, which is exactly what
    # stopped holding in a two-root session before adoption existed.
    assert Path(_df_fleet_dir_redirect).resolve() == Path(value or "").resolve()


# ---------------------------------------------------------------------------
# Fixture-unit-name containment (task 3799).
#
# The mirror of this test lives in tests/scripts/test_orchestrator_watchdog.py
# as test_boundary_fake_systemctl_rejects_a_real_unit_name. Two copies for the
# same reason as the process-group pair below: these directories cannot import
# each other's test modules, so each root must prove its OWN factory validates.
# What they share is the rule itself -- df_pytest_isolation.assert_synthetic_units.
# ---------------------------------------------------------------------------


def test_fake_systemctl_rejects_a_real_unit_name(tmp_path):
    """_make_fake_systemctl must refuse a genuinely installed unit name.

    THE HAZARD, in the terms the incident established: the fake shadows
    `systemctl` only for as long as its tmpdir sits on PATH. A poll loop that
    outlives the test -- task 3798 measured orphans surviving 27.8 HOURS, well
    past pytest's tmpdir GC -- resolves /usr/bin/systemctl instead and issues a
    REAL restart of whatever unit name this factory handed it.
    `orchestrator-reify.service` is INSTALLED on this box, so that worst case is
    a real fleet restart; a synthetic name makes it a no-op against a unit that
    does not exist.

    Checked at the FACTORY, not by grepping test sources: this file's siblings
    hold ~40 real unit-name literals that are CONTRACT PINS against real
    production configuration, which a source-text guard would false-positive on.

    pytest.raises(pytest.fail.Exception) rather than AssertionError -- pytest.fail
    raises Failed, a BaseException, deliberately so a fixture's own
    `except Exception` cannot swallow it.
    """
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _make_fake_systemctl(tmp_path, running_units=["orchestrator-reify.service"])
    message = str(excinfo.value)
    assert "orchestrator-reify.service" in message, message
    assert "_make_fake_systemctl" in message, message


# ---------------------------------------------------------------------------
# Process-group containment (task 3798).
#
# The mirror of this test lives in tests/scripts/test_orchestrator_watchdog.py
# as test_boundary_run_drain_script_timeout_kills_the_whole_process_group. The
# two are deliberately NOT cross-imported: these directories cannot import each
# other's test modules, which is the same constraint that forced
# test_boundary_fake_systemctl_matches_unit_suite_verbatim into existence. What
# they DO share is the one thing that matters -- a single spawn implementation
# in df_pytest_isolation.run_in_new_session, and (since the amendment pass) a
# single set of probes: PIPE_CLOSING_LEAKER_SRC / read_leaked_pid /
# wait_pid_gone. Copies of those here and in the mirror were byte-identical
# under cosmetic renames, which is the same "which of the copies did I fix"
# hazard one function over from the one the shared spawn exists to close.
# ---------------------------------------------------------------------------


def test_run_script_timeout_kills_the_whole_process_group(tmp_path, monkeypatch):
    """_run_script's timeout must reach the poll loops the script forks.

    subprocess.run's timeout path kill()s the DIRECT CHILD only, so a
    backgrounded grandchild survives, is reparented to systemd --user, and
    spends its grace unattended -- 86 concurrent orphans on 2026-08-06 and 82
    more on 2026-08-07 (task 3798).

    WHY THE LEAKER REDIRECTS ITS BACKGROUND CHILD'S STDIO, AND WHY THAT MUST
    NOT BE "SIMPLIFIED" AWAY: a background child that KEPT the inherited
    stdout/stderr pipes would hold their write ends open, so any drain run
    against it after the kill never sees EOF. This test drives the REAL
    spawner; with the stdio redirected to /dev/null nothing holds the pipe, the
    timeout is raised on schedule, and a regression fails CLEANLY on the
    surviving pid below. Dropping the `>/dev/null 2>&1` makes this test's
    behaviour depend on internals of whatever the spawner does after its kill,
    which is not what it is here to pin.

    Points SCRIPT at the synthetic leaker rather than the real script: it is
    read at call time inside _run_script, and the production script must never
    be driven by a test that exists to observe a timeout.
    """
    pidfile = tmp_path / "leaked.pid"
    leaker = tmp_path / "leaker.sh"
    leaker.write_text(PIPE_CLOSING_LEAKER_SRC)
    monkeypatch.setattr(sys.modules[__name__], "SCRIPT", leaker)

    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )

    leaked_pid = None
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            _run_script(
                bin_dir, state_path, fleet_dir, "--drain",
                env={"LEAK_PIDFILE": str(pidfile)},
                timeout=2,
            )

        leaked_pid = read_leaked_pid(pidfile)
        assert wait_pid_gone(leaked_pid), (
            f"pid {leaked_pid} -- a grandchild backgrounded by the spawned "
            "script -- is STILL ALIVE after _run_script timed out. The timeout "
            "killed only the direct child, so every poll loop the script forked "
            "is now an orphan free to spend its grace and then issue a REAL "
            "systemctl restart. Fix: spawn via "
            "df_pytest_isolation.run_in_new_session."
        )
    finally:
        if leaked_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(leaked_pid, signal.SIGKILL)


def test_run_script_until_stops_the_whole_process_group(tmp_path, monkeypatch):
    """Mirrors tests/scripts/test_orchestrator_watchdog.py::test_boundary_run_drain_script_until_stops_the_whole_process_group."""
    pidfile = tmp_path / "leaked.pid"
    leaker = tmp_path / "leaker.sh"
    leaker.write_text(PIPE_CLOSING_LEAKER_SRC)
    monkeypatch.setattr(sys.modules[__name__], "SCRIPT", leaker)

    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )

    def leaked_pid_recorded():
        try:
            return pidfile.read_text().strip().isdigit()
        except OSError:
            return False

    leaked_pid = None
    try:
        outcome = _run_script_until(
            bin_dir, state_path, fleet_dir, "--drain",
            condition=leaked_pid_recorded,
            env={"LEAK_PIDFILE": str(pidfile)},
            timeout=load_scaled_grace(10),
        )

        leaked_pid = read_leaked_pid(pidfile)
        assert outcome.stopped_on_condition is True, outcome
        assert wait_pid_gone(leaked_pid), (
            f"pid {leaked_pid} -- a grandchild backgrounded by the spawned "
            "script -- is STILL ALIVE after _run_script_until stopped on its "
            "condition. The stop reached only the direct child. Fix: spawn via "
            "df_pytest_isolation.run_in_new_session_until."
        )
    finally:
        if leaked_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(leaked_pid, signal.SIGKILL)


def test_run_sweep_while_progressing_stops_the_whole_process_group(tmp_path, monkeypatch):
    """The leaker writes no ledger and calls no systemctl, so its progress never
    changes and the stall bound is what stops it."""
    pidfile = tmp_path / "leaked.pid"
    leaker = tmp_path / "leaker.sh"
    leaker.write_text(PIPE_CLOSING_LEAKER_SRC)
    monkeypatch.setattr(sys.modules[__name__], "SCRIPT", leaker)

    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    trace_path = tmp_path / "drain-poll-trace.tsv"

    leaked_pid = None
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            _run_sweep_while_progressing(
                bin_dir, state_path, fleet_dir, trace_path, "--drain",
                env={"LEAK_PIDFILE": str(pidfile), "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path)},
                stall_timeout=_STALL_PIN_TIMEOUT_SECS,
            )

        leaked_pid = read_leaked_pid(pidfile)
        assert wait_pid_gone(leaked_pid), (
            f"pid {leaked_pid} -- a grandchild backgrounded by the spawned "
            "script -- is STILL ALIVE after _run_sweep_while_progressing stopped "
            "it as stalled. The stall stop reached only the direct child. Fix: "
            "spawn via df_pytest_isolation.run_in_new_session_while_progressing."
        )
    finally:
        if leaked_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(leaked_pid, signal.SIGKILL)


def _decode(maybe_bytes):
    """subprocess.run's TimeoutExpired attaches partial output as bytes
    even when text=True was passed to the original call -- normalize."""
    if maybe_bytes is None:
        return ""
    if isinstance(maybe_bytes, bytes):
        return maybe_bytes.decode(errors="replace")
    return maybe_bytes


# ---------------------------------------------------------------------------
# step-7: RED -- DEFER+FORCE (I3 two-way), plus idle-is-transparent
# ---------------------------------------------------------------------------

def test_force_restarts_busy_unit_when_grace_is_zero(tmp_path):
    """FORCE: a busy unit force-restarts immediately when
    ORCH_RESTART_FORCE_FIRE_AFTER_SECS=0 -- a force line is printed AND the
    restart is actually recorded AND the script exits 0."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=False, ts_epoch=time.time())

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_RESTART_FORCE_FIRE_AFTER_SECS": "0",
        },
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "force-restarting" in result.stdout.lower(), (
        f"expected a force-restart line; got stdout={result.stdout!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )


def test_defer_withholds_restart_while_busy(tmp_path):
    """DEFER: a busy unit is withheld from restart while the gate is still
    provably polling it. The run is stopped on the poll ledger once UNIT_R has
    polled busy twice, not by a wall-clock kill."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=False, ts_epoch=time.time())
    trace_path = tmp_path / "drain-poll-trace.tsv"

    completed, polls = _run_drain_until_polled(
        bin_dir, state_path, fleet_dir, trace_path,
        verdict="busy",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_POLL_INTERVAL_SECS": "1",
            "ORCH_RESTART_FORCE_FIRE_AFTER_SECS": str(
                wait_proof_grace_secs(WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS)
            ),
        },
    )

    calls = _load_state(state_path)["calls"]
    context = f"ledger={polls!r} stdout={completed.stdout!r} calls={calls!r}"
    assert f"deferring restart of {UNIT_R}: mid-merge" in completed.stdout, context
    assert "force-restarting" not in completed.stdout.lower(), context
    assert ["--user", "restart", UNIT_R] not in calls, context


def test_idle_unit_restarts_transparently_with_no_defer_line(tmp_path):
    """A fresh, idle unit restarts with no defer/force line at all --
    the gate is a no-op when the unit isn't mid-merge."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=True, ts_epoch=time.time())

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={"RESTART_VERIFY_TIMEOUT": "5"},
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "deferring" not in result.stdout.lower(), (
        f"expected no defer line for an idle unit; got stdout={result.stdout!r}"
    )
    assert "force-restarting" not in result.stdout.lower(), (
        f"expected no force line for an idle unit; got stdout={result.stdout!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )


# ---------------------------------------------------------------------------
# Hermeticity: this suite must never stamp the REAL fleet-deploy clock (3797)
# ---------------------------------------------------------------------------

def test_suite_never_stamps_the_repo_fleet_deploy_clock(
    tmp_path, _df_fleet_deploy_clock_redirect,
):
    """Driving the script must not touch the live checkout's deploy clock.

    ``restart-all-orchestrators.sh`` resolves ``CLOCK_FILE`` from
    ``$ORCH_FLEET_DEPLOY_CLOCK``, falling back to
    ``$REPO_DIR/data/orchestrator/last_redeploy_orchestrator.json`` where
    ``REPO_DIR`` is the checkout the SCRIPT lives in -- i.e. this worktree.
    Every exit-0 verified-fresh run in this file reaches
    ``stamp_fleet_deploy_clock``, so without a redirect a fake-systemctl test
    writes a REAL "the fleet just redeployed" stamp that
    ``scripts/orchestrator-watchdog.py`` then believes, suppressing its
    staleness backstop for ``ORCH_RESTART_MIN_INTERVAL_SECS`` (8h default).

    Both halves matter. The first asserts the repo clocks are untouched, reusing
    the repo-wide guard's own comparison (``deploy_clock_snapshot`` /
    ``deploy_clock_violation_reason``) rather than a second hand-rolled copy of
    it that could drift. The second asserts the script DID stamp somewhere
    harmless, so a future "fix" that merely stops stamping cannot pass.

    That second half is deliberately TIME-RELATIVE -- "the redirected clock
    changed across this run" -- not "it exists afterwards". The redirect is a
    session-scoped shared file, so earlier exit-0 tests in this file have
    already stamped it by the time this runs; an existence check would be
    satisfied by THEIR stamp and would stay green if the exit-0 path stopped
    stamping altogether. The redirect is taken from the fixture rather than
    ``os.environ`` so that deleting the fixture is a collection error naming it,
    not a bare KeyError.
    """
    repo_root = SCRIPT.parent.parent
    before = deploy_clock_snapshot(repo_root)

    redirected = Path(_df_fleet_deploy_clock_redirect)
    stamped_before = (
        (redirected.read_bytes(), redirected.stat().st_mtime_ns)
        if redirected.exists() else None
    )

    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=True, ts_epoch=time.time())

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={"RESTART_VERIFY_TIMEOUT": "5"},
    )

    # Non-vacuity: the assertions below are only meaningful if the run actually
    # reached the stamp, which happens only on the all-verified-fresh exit 0.
    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )

    reason = deploy_clock_violation_reason(
        before, deploy_clock_snapshot(repo_root), root=repo_root,
    )
    assert reason is None, (
        f"{reason}\nThe write came from THIS test spawning "
        "restart-all-orchestrators.sh against a fake systemctl: point "
        "ORCH_FLEET_DEPLOY_CLOCK at a tmp file "
        "(df_pytest_isolation.py::_df_deploy_clocks_unwritten, autoused suite-wide)."
    )

    stamped_after = (
        (redirected.read_bytes(), redirected.stat().st_mtime_ns)
        if redirected.exists() else None
    )
    assert stamped_after is not None and stamped_after != stamped_before, (
        f"the script stamped nothing on this run: {redirected} is unchanged "
        f"({stamped_before!r} -> {stamped_after!r}). The clock must be "
        "REDIRECTED, not disabled -- stamping on a verified fleet restart is "
        "the correct production behaviour (task 2396 I2)."
    )
    stamp = json.loads(redirected.read_text())
    assert isinstance(stamp, dict) and "ts" in stamp and "iso" in stamp, (
        f"redirected clock has the wrong schema: {stamp!r}; expected the "
        "{ts, iso} shape both the coordinator and the watchdog read."
    )


# ---------------------------------------------------------------------------
# step-9: RED -- I4 (fail-toward-convergence), stale/absent branch
# ---------------------------------------------------------------------------

def test_absent_heartbeat_restarts_after_zero_grace(tmp_path):
    """ABSENT (I4 fail-toward-convergence): a unit with no heartbeat file at
    all still restarts once ORCH_DRAIN_UNKNOWN_GRACE_SECS elapses -- here 0,
    so immediately."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    # No heartbeat file written for UNIT_R at all.

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_UNKNOWN_GRACE_SECS": "0",
        },
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )


def test_absent_heartbeat_polls_through_a_nonzero_grace_then_restarts(tmp_path):
    """ABSENT + BOUNDED: the unknown grace TERMINATES, and the restart follows.

    The complement of test_unknown_grace_withholds_restart_while_absent below,
    which proves the wait is REAL by being stopped inside it on its poll
    ledger and so can never observe its end. Nothing else covers that end:
    the only other top-level absent elapse test uses a grace of 0, where
    drain_await_fresh breaks on its FIRST elapsed-check and the loop never
    sleeps. Here the grace is a small NONZERO 3s and the run COMPLETES -- >= 2
    ledger polls catch the loop iterating, the proceed line shows the grace
    elapsed, and the restart shows the gate opened anyway (I4
    fail-toward-convergence).
    """
    fleet_dir = tmp_path / "fleet"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    # No heartbeat file written for UNIT_R at all.

    unknown_grace = 3
    # This run must FINISH, so the budget covers the grace, its polls, the
    # python3 spawns and the restart verify. load_scaled_grace with its DEFAULT
    # cap, NOT WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS: that cap exists to bound a
    # grace DERIVED from a spawn timeout via wait_proof_grace_secs, so an
    # escaped poller self-terminates inside LEAK_SELF_TERMINATION_CEILING_SECS.
    # Nothing here derives a grace from this number and nothing is killed, so
    # borrowing that cap would only under-budget a loaded host.
    timeout = load_scaled_grace(20)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_UNKNOWN_GRACE_SECS": str(unknown_grace),
            "ORCH_DRAIN_POLL_INTERVAL_SECS": "1",
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
        },
        timeout=timeout,
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert (
        f"proceeding with restart of {UNIT_R}: heartbeat absent "
        f"after {unknown_grace}s grace"
    ) in result.stdout, (
        f"the grace must ELAPSE and say so: that line is the only "
        f"operator-visible evidence the bounded wait ended rather than never "
        f"having started. got stdout={result.stdout!r}"
    )
    _assert_poll_ledger(
        read_drain_poll_trace(trace_path),
        at_least=2, verdict="absent", unit=UNIT_R,
        too_few=(
            f"the {unknown_grace}s grace must have been POLLED through rather "
            f"than slept through in one shot: >= 2 polls is what proves "
            f"drain_await_fresh's loop body ran."
        ),
        context=f"timeout={timeout}s stdout={result.stdout!r}",
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"a bounded wait must END in the restart it was holding back; got "
        f"calls={state['calls']!r} stdout={result.stdout!r}"
    )


def test_an_unwritable_poll_trace_never_aborts_the_redeploy(tmp_path):
    """A mis-typed ORCH_DRAIN_POLL_TRACE_FILE must not take down the fleet.

    The ledger is an OBSERVABILITY knob; nothing about a fleet redeploy
    depends on it succeeding. The hazard is that restart-all-orchestrators.sh
    runs under `set -euo pipefail` while drain_check_verdict is only ever
    invoked via command substitution assigned to a plain variable --
    `_DRAIN_VERDICT="$(...)"` in drain_await_fresh, `verdict="$(...)"` in
    drain_gate -- so a failed `>>` that lands as that function's LAST command
    fails the assignment and aborts the ENTIRE run. An operator who
    fat-fingers a path would lose the redeploy, not just the trace.

    What this pins is the OBSERVABLE property -- a mis-typed path costs the
    operator the trace and nothing else -- not one spelling of the guard, so
    it holds however drain_check_verdict is ordered internally.

    Fresh + IDLE heartbeat, so the run completes on drain_gate's shortest path
    -- which still makes drain_await_fresh's ONE opening drain_check_verdict
    call, so the trace write IS exercised. The knob points inside a directory
    that does not exist: the likeliest operator typo, and no permissions games
    needed to reproduce it.
    """
    fleet_dir = tmp_path / "fleet"
    trace_path = tmp_path / "no-such-dir" / "drain-poll-trace.tsv"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=True)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
        },
    )

    assert result.returncode == 0, (
        f"an unwritable trace path must never take down a fleet redeploy; "
        f"got rc={result.returncode} stdout={result.stdout!r} "
        f"stderr={result.stderr!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"the redeploy must not merely survive the failed trace write, it "
        f"must still do its JOB; got calls={state['calls']!r} "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    # LOUD, not silent: the operator set the knob and gets no trace, so the
    # reason must reach stderr (no-silent-fail-soft). Asserted on the PATH
    # rather than on libc's wording, which is locale- and bash-version
    # dependent.
    assert str(trace_path) in result.stderr, (
        f"a swallowed trace-write failure leaves the operator with no trace "
        f"and no reason; expected {str(trace_path)!r} to appear in stderr. "
        f"got stderr={result.stderr!r}"
    )
    assert not trace_path.exists(), (
        f"nothing should have been created at {str(trace_path)!r} -- if it "
        f"exists, this test is no longer exercising the unwritable path"
    )


def test_the_poll_ledger_records_idle_on_the_gate_fast_path(tmp_path):
    """Pins the ledger's field ORDER, and a token other than "absent".

    Every other ledger assertion drives the ABSENT path, where drain_check.py
    prints the very token the gate acts on and the two fields never coincide
    by accident but the vocabulary is never exercised beyond one word. An
    idle unit takes drain_gate's shortest path: drain_await_fresh's one
    opening poll reads idle, its `while` body is never entered, drain_gate
    returns. So exactly one record, and the count pins that shape too.
    """
    fleet_dir = tmp_path / "fleet"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=True)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
        },
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    polls = read_drain_poll_trace(trace_path)
    assert polls == [("idle", UNIT_R)], (
        f"the fast path is exactly one poll, recorded <verdict>\\t<unit> in "
        f"that order; got {polls!r} stdout={result.stdout!r}"
    )


def test_a_drain_check_that_cannot_run_is_traced_as_the_coerced_absent(tmp_path):
    """The ledger records what the GATE acted on, not what drain_check.py said.

    Here drain_check.py says nothing at all: ORCH_DRAIN_FRESH_WINDOW_SECS is
    passed straight through to its --fresh-window, so a non-numeric value
    makes argparse exit 2 with an empty stdout and drain_check_verdict's
    `|| raw="absent"` fail-toward-convergence fallback supplies the verdict.
    The heartbeat on disk is fresh and IDLE, so an "absent" in the ledger can
    only have come from that coercion -- and the run must still complete and
    restart, since an unreadable verdict is exactly the case the gate is
    built to fail forward through.

    This is the REACHABLE half of the coercion. The other arm -- exit 0 with
    an unrecognized token -- cannot be driven from the script's public
    surface: drain_check.py's main() prints one of four literals and returns
    0, and this harness deliberately does not shim `python3` (a fake first on
    bin_dir would also shadow the fake systemctl's own `#!/usr/bin/env
    python3` shebang, see _rewrites_on_gate_polls). It stays a defensive backstop
    against a future drain_check.py change.
    """
    fleet_dir = tmp_path / "fleet"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    bad_window = "not-a-number"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=True)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            # 0, so the grace breaks on its first elapsed-check: one poll.
            "ORCH_DRAIN_UNKNOWN_GRACE_SECS": "0",
            "ORCH_DRAIN_FRESH_WINDOW_SECS": bad_window,
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
        },
    )

    assert result.returncode == 0, (
        f"a drain_check.py that cannot run must not abort the redeploy; got "
        f"rc={result.returncode} stdout={result.stdout!r} "
        f"stderr={result.stderr!r}"
    )
    polls = read_drain_poll_trace(trace_path)
    assert polls == [("absent", UNIT_R)], (
        f"the heartbeat is fresh and idle, so 'absent' here can only be the "
        f"coerced verdict the gate acted on -- anything else means the "
        f"ledger is recording drain_check.py's raw reading instead. got "
        f"{polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert bad_window in result.stderr, (
        f"drain_check_verdict leaves the subprocess's stderr unsuppressed so "
        f"an unreadable verdict is not silent; expected {bad_window!r} in "
        f"stderr. got stderr={result.stderr!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"fail-toward-convergence: an unreadable verdict still restarts; got "
        f"calls={state['calls']!r} stdout={result.stdout!r}"
    )


def test_stale_heartbeat_restarts_after_zero_grace(tmp_path):
    """STALE (I4 fail-toward-convergence): a unit whose heartbeat exists but
    is older than the freshness window still restarts once
    ORCH_DRAIN_UNKNOWN_GRACE_SECS elapses -- here 0, so immediately."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=True, ts_epoch=time.time() - 99999)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_UNKNOWN_GRACE_SECS": "0",
            "ORCH_DRAIN_FRESH_WINDOW_SECS": "120",
        },
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )


def test_unknown_grace_withholds_restart_while_absent(tmp_path):
    """Proves the unknown-grace wait is a REAL bounded wait, not an instant
    fail-open. Two absent polls prove `drain_await_fresh`'s loop slept and
    re-polled; one poll is exactly what a fail-open produces."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    # No heartbeat file written for UNIT_R at all.
    trace_path = tmp_path / "drain-poll-trace.tsv"

    completed, polls = _run_drain_until_polled(
        bin_dir, state_path, fleet_dir, trace_path,
        verdict="absent",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_POLL_INTERVAL_SECS": "1",
            "ORCH_DRAIN_UNKNOWN_GRACE_SECS": str(
                wait_proof_grace_secs(WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS)
            ),
        },
    )

    calls = _load_state(state_path)["calls"]
    context = f"ledger={polls!r} stdout={completed.stdout!r} calls={calls!r}"
    assert "proceeding with restart" not in completed.stdout, context
    assert ["--user", "restart", UNIT_R] not in calls, context


# ---------------------------------------------------------------------------
# task 4077: RED -- drain_gate's busy->idle resume path (both the in-loop
# `verdict == "idle"` arm of its busy poll loop and the post-await
# `verdict == "idle"` arm nested inside that loop's stale/absent handoff)
# and its stale-during-defer re-classification (the in-loop stale/absent
# block that hands off to drain_await_fresh), including the deliberate
# non-reset of the force-fire anchor on a busy<->stale/absent oscillation.
# ---------------------------------------------------------------------------

_HB_BUSY = {"merge_idle": False}  # fresh + mid-merge
_HB_IDLE = {"merge_idle": True}  # fresh + drained
# Aged out no matter when it's actually written -- mirrors
# test_stale_heartbeat_restarts_after_zero_grace's ts_epoch spelling above.
# Computed once at import time rather than at write time: it only needs to
# stay further in the past than any fresh_window this file uses (default
# 120s), and a plain module-level dict constant (matching _HB_BUSY/_HB_IDLE)
# can't carry a call-time value.
_HB_STALE = {"merge_idle": True, "ts_epoch": time.time() - 99999}

# Every test below polls at this cadence; named so the poll counts DERIVED
# from it (_polls_outlasting) move together with it instead of each test
# repeating a bare "1" string for ORCH_DRAIN_POLL_INTERVAL_SECS
# (reviewer_comprehensive #1).
_DRAIN_POLL_INTERVAL_SECS = 1
# ONE binding feeding both the grace and the timeout -- see
# df_pytest_isolation.py::wait_proof_grace_secs. Here the grace is a
# MUST-NEVER-BE-REACHED bound rather than a wait-proving one: if the
# in-loop resume regresses, the run stalls out on this bound instead of
# force-firing early and looking like a pass.
_IN_LOOP_RESUME_STALL_TIMEOUT_SECS = 15
# Longer than the worst spawn-to-first-poll latency measured under load (2.80s
# at loadavg ~90 on 32 cores, task 5838) and than the 3s wall-clock offset the
# old timer-driven rewrites fired at.
_SLOW_START_SECS = 4
# Delays every interpreter start (fake systemctl and drain_check.py) so the run's sleep floor alone outlasts the in-loop bound.
_STARVED_IN_LOOP_SPAWN_LATENCY_SECS = 2.5
# Small, so each counted run (see _polls_outlasting) is a handful of polls. At
# least 2 because of the ONE wall-clock race the counted tests keep: the
# watcher's first rewrite reacts to the gate's first busy poll and must land
# before the busy loop's last pre-force poll, and the script's whole-second
# monotonic clock can shrink an F-second deadline to about F-1 seconds, one
# poll interval at F=2. Losing that race force-fires with no stale/absent
# detour, so the test fails rather than passes. If it ever flakes, raise this
# constant, which only adds polls via _polls_outlasting. Never put a
# wall-clock offset back.
_SHORT_FORCE_FIRE_SECS = 2


@dataclasses.dataclass(frozen=True)
class _Rewrite:
    """Rewrite the heartbeat to `to` once the gate has polled `after` `polls`
    times since the previous rewrite."""

    after: str  # a drain verdict: "busy" | "idle" | "stale" | "absent"
    to: dict | None  # `_write_heartbeat` kwargs; None unlinks, driving "absent"
    polls: int = 1


# How often the rewrite watcher re-reads the ledger. Responsiveness only: a
# rewrite that lands late just adds polls of the state it replaces.
_REWRITE_WATCH_INTERVAL_SECS = 0.02


@contextlib.contextmanager
def _rewrites_on_gate_polls(fleet_dir, unit, trace_path, rewrites):
    """Apply `rewrites` to <fleet_dir>/<unit>.json in order, each once the
    drain gate has polled the verdict it waits for, while the script runs.

    `drain_check.py` classifies a verdict purely from the on-disk heartbeat
    JSON (scripts/drain_check.py::classify), so a single static file can
    never exercise a mid-poll verdict CHANGE -- busy->idle, busy->stale->idle,
    or a stale<->busy oscillation. One watcher thread drives those
    transitions, triggered by the gate's own poll ledger at `trace_path`
    (the script's ORCH_DRAIN_POLL_TRACE_FILE).

    WHY THE LEDGER AND NOT A CLOCK. restart-all-orchestrators.sh::
    drain_check_verdict appends a record only AFTER python3 has READ the
    heartbeat, and records the verdict the gate then acts on. A record
    therefore proves the gate has acted on the state that produced it, so a
    rewrite it triggers can never land before the read it depends on,
    however loaded the host. An offset from spawn can: nothing bounds when
    the script's first poll lands (see _SLOW_START_SECS).

    THE CALLER INVARIANT. Each rewrite counts the records appended since the
    previous rewrite fired, and a poll already in flight when that rewrite
    landed may still have read the state it replaced. So `after` must be a
    verdict the PREVIOUS heartbeat state cannot produce: then every counted
    record is a read of the state just written.

    A rewrite whose trigger never arrives is not an error: a trap rewrite
    must never fire on correct code, and the callers' ledger assertions
    report everything else. An exception on the watcher thread is collected
    and surfaced on exit, so a failed rewrite can never masquerade as a
    passing test: as an AssertionError, or, if the with-body raised too (the
    stall `subprocess.TimeoutExpired` from `_run_sweep_while_progressing`,
    say), as a note on that exception, which is the more diagnostic of the
    two and stays primary.

    Rewriting real heartbeat JSON, rather than shimming a fake `python3` onto
    PATH to script drain_check.py's own output, is deliberate: this module's
    own docstring records that drain_check.py is NOT mocked here -- it runs
    for real against heartbeat files the tests write -- and a scripted-verdict
    shim would stop exercising classify()'s fresh-window arithmetic. It would
    also collide with `_make_fake_systemctl`'s fake, whose shebang is
    `#!/usr/bin/env python3`: bin_dir is already first on PATH, so a fake
    `python3` placed there would shadow it too.
    """
    stop = threading.Event()
    errors = []

    def _position_once_triggered(rewrite, since):
        while True:
            records = read_drain_poll_trace(trace_path, complete_only=True)
            if records[since:].count((rewrite.after, unit)) >= rewrite.polls:
                return len(records)
            if stop.wait(_REWRITE_WATCH_INTERVAL_SECS):
                return None

    def _watch():
        try:
            position = 0
            for rewrite in rewrites:
                position = _position_once_triggered(rewrite, position)
                if position is None:
                    return
                if rewrite.to is None:
                    (Path(fleet_dir) / f"{unit}.json").unlink(missing_ok=True)
                else:
                    _write_heartbeat(fleet_dir, unit, **rewrite.to)
        except Exception as exc:  # collected, not raised -- see docstring
            errors.append(exc)

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join(timeout=5)
        if errors:
            in_flight = sys.exc_info()[1]
            if in_flight is not None:
                in_flight.add_note(f"ALSO: heartbeat rewrite(s) raised: {errors!r}")
            else:
                raise AssertionError(f"heartbeat rewrite(s) raised: {errors!r}")


def _run_busy_unit_through(
    tmp_path, rewrites, *, stall_timeout, initial=None, fixed_epoch=None,
    spawn_latency_secs=None, **knobs,
):
    """Run restart-all-orchestrators.sh --drain on a busy UNIT_R, applying
    `rewrites` as the gate polls, and return (result, state, polls).

    `initial` replaces the busy starting heartbeat (`_write_heartbeat`
    overrides), and `fixed_epoch` pins the script's `date +%s` -- so the
    requested_ts a new-producer heartbeat must echo is known in advance.
    `spawn_latency_secs` delays every interpreter start via `_install_spawn_latency`.

    `knobs` are merged into the env the script runs with, over
    {"RESTART_VERIFY_TIMEOUT": "5", "ORCH_DRAIN_POLL_INTERVAL_SECS":
    str(_DRAIN_POLL_INTERVAL_SECS)}. The run is stopped once it has gone
    `stall_timeout` seconds without progress (`_run_sweep_while_progressing`).
    `state` is the fake systemctl's recorded state and `polls` the gate's
    finished poll ledger, as read by `read_drain_poll_trace`.
    """
    assert "ORCH_DRAIN_POLL_TRACE_FILE" not in knobs, (
        "_run_busy_unit_through OWNS ORCH_DRAIN_POLL_TRACE_FILE: its rewrite "
        "watcher must read the very ledger the script writes. Assert on the "
        "returned `polls` instead of passing the knob."
    )
    fleet_dir = tmp_path / "fleet"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, **(_HB_BUSY if initial is None else initial))
    if fixed_epoch is not None:
        _install_fixed_epoch(bin_dir, fixed_epoch)
    if spawn_latency_secs is not None:
        _install_spawn_latency(bin_dir, spawn_latency_secs)

    env = {
        "RESTART_VERIFY_TIMEOUT": "5",
        "ORCH_DRAIN_POLL_INTERVAL_SECS": str(_DRAIN_POLL_INTERVAL_SECS),
        "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
    }
    env.update(knobs)

    with _rewrites_on_gate_polls(fleet_dir, UNIT_R, trace_path, rewrites):
        result = _run_sweep_while_progressing(
            bin_dir, state_path, fleet_dir, trace_path, "--drain", env=env,
            stall_timeout=stall_timeout,
        )

    return result, _load_state(state_path), read_drain_poll_trace(trace_path)


def _polls_outlasting(secs: int) -> int:
    """How many polls of a new verdict carry drain_gate past `secs` seconds
    of its force-fire clock.

    drain_gate's busy loop checks the force-fire deadline F at the TOP of
    each iteration and sleeps one poll interval before every poll, so:
      (i) the busy loop alone makes at most ceil(F/interval) polls before it
          force-fires;
      (ii) the k-th poll of a new verdict, counting from the busy loop's
          first poll of it, lands at least k-1 intervals after the defer
          anchor: the next poll, drain_await_fresh's opening read, needs no
          sleep, and each later one has one.
    Both bounds come from the script's own sleeps, so host load can only
    strengthen them. The ceil(secs/interval)+1 polls returned here are
    therefore more than the busy loop alone can make before a `secs`
    deadline, and put the script at least `secs` past its defer anchor.
    """
    return math.ceil(secs / _DRAIN_POLL_INTERVAL_SECS) + 1


def _assert_resumed_from_the_busy_loop(result, state, polls):
    """Assert drain_gate's IN-LOOP resume: defer on a busy read, then resume
    on an idle read taken straight from the busy poll loop.

    `polls` is `read_drain_poll_trace` output. The ledger is what pins the ORDER
    in which the gate observed the unit's states; stdout only implies it.
    """
    context = (
        f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert result.returncode == 0, context
    assert polls[:1] == [("busy", UNIT_R)], (
        f"the gate's FIRST poll must read {UNIT_R} busy. A first poll of "
        f"anything else means the drain landed before the gate ever saw the "
        f"unit busy -- the 2026-09-23 merge-gate red (task 5348 sighting 1): "
        f"no defer line, rc 0, restart recorded. An EMPTY ledger instead "
        f"means the script never wrote ORCH_DRAIN_POLL_TRACE_FILE: the knob "
        f"did not reach it, or the write failed (see stderr). {context}"
    )
    assert len(polls) >= 2, (
        f"an in-loop resume takes at least two polls: the busy read that "
        f"deferred and the idle read that resumed. Fewer means the script "
        f"left the gate without its busy loop ever polling. {context}"
    )
    assert polls == [("busy", UNIT_R)] * (len(polls) - 1) + [("idle", UNIT_R)], (
        f"the ledger's COUNT is fine; its shape is not. Every poll after the "
        f"first busy one must read busy until one final idle: a stale/absent "
        f"record is a detour through drain_await_fresh (the OTHER resume "
        f"site), and a ledger ending on busy is a force-fire. {context}"
    )
    assert f"deferring restart of {UNIT_R}: mid-merge" in result.stdout, (
        f"expected a defer line before the resume; {context}"
    )
    assert f"resuming restart of {UNIT_R}: drained" in result.stdout, (
        f"expected the in-loop idle resume line; {context}"
    )
    assert "force-restarting" not in result.stdout.lower(), (
        f"expected a resume, not a force-fire; {context}"
    )
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r} "
        f"{context}"
    )


def _run_in_loop_resume(tmp_path, *, stall_timeout, **extra):
    """`_run_busy_unit_through` for the in-loop resume: UNIT_R drains once the
    gate has polled it busy, and the busy grace is derived from
    `stall_timeout` (the ONE binding, see _IN_LOOP_RESUME_STALL_TIMEOUT_SECS)
    so a regressed resume stalls out instead of force-firing. `extra` goes to
    `_run_busy_unit_through` as is."""
    return _run_busy_unit_through(
        tmp_path, [_Rewrite(after="busy", to=_HB_IDLE)],
        stall_timeout=stall_timeout,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS=str(wait_proof_grace_secs(stall_timeout)),
        **extra,
    )


def test_busy_unit_that_drains_mid_defer_resumes_and_restarts(tmp_path):
    """The ordinary successful outcome of a --drain redeploy: drain_gate's
    IN-LOOP idle verdict (scripts/restart-all-orchestrators.sh::drain_gate,
    the `verdict == "idle"` arm reached straight from its busy poll loop,
    before any stale/absent handoff). A unit that goes busy, then drains
    WHILE deferred, must resume the restart from inside the poll loop rather
    than waiting out the full busy grace. The drain lands only after the
    gate's first busy poll, so the defer-then-resume order does not depend on
    how fast the script starts."""
    result, state, polls = _run_in_loop_resume(
        tmp_path, stall_timeout=_IN_LOOP_RESUME_STALL_TIMEOUT_SECS,
    )

    _assert_resumed_from_the_busy_loop(result, state, polls)


def test_a_slow_start_still_defers_before_the_drain_lands(tmp_path):
    """The test above with the gate's first poll landing AFTER the drain, as
    host load makes it land: the 2026-09-23 merge-gate red.

    BASH_ENV is sourced by bash before the script's first line, so the late
    start is charged to the run's first no-progress stretch, the same stall
    budget real slowness is, and modelling it needs no change to
    FAKE_SYSTEMCTL_SRC, whose verbatim mirror lives in
    tests/scripts/test_orchestrator_watchdog.py. The stall bound is the test
    above's plus the deterministic stall, so the first no-progress stretch
    keeps that test's headroom after paying the stall, and every later
    stretch, which does not pay it, has the stall's worth more.
    """
    slow_start = tmp_path / "slow-start.sh"
    slow_start.write_text(f"sleep {_SLOW_START_SECS}\n")

    result, state, polls = _run_in_loop_resume(
        tmp_path, stall_timeout=_IN_LOOP_RESUME_STALL_TIMEOUT_SECS + _SLOW_START_SECS,
        BASH_ENV=str(slow_start),
    )

    _assert_resumed_from_the_busy_loop(result, state, polls)


def test_the_in_loop_resume_completes_when_every_interpreter_start_is_starved(tmp_path):
    """The offline-lane red of task 12058 (pass 20261128T081954-ad1ad6) made
    deterministic. The run is correct and keeps making progress, so it must
    complete however long its interpreter starts take."""
    result, state, polls = _run_in_loop_resume(
        tmp_path, stall_timeout=_IN_LOOP_RESUME_STALL_TIMEOUT_SECS,
        spawn_latency_secs=_STARVED_IN_LOOP_SPAWN_LATENCY_SECS,
    )

    _assert_resumed_from_the_busy_loop(result, state, polls)
    starved_starts = len(state["calls"]) + len(polls)
    assert starved_starts * _STARVED_IN_LOOP_SPAWN_LATENCY_SECS > _IN_LOOP_RESUME_STALL_TIMEOUT_SECS, (
        f"{starved_starts} starved interpreter starts sleep only "
        f"{starved_starts * _STARVED_IN_LOOP_SPAWN_LATENCY_SECS}s in all, inside the "
        f"{_IN_LOOP_RESUME_STALL_TIMEOUT_SECS}s bound, so a whole-run bound of that size "
        "would not have killed this run either and this guard proves nothing; raise "
        "_STARVED_IN_LOOP_SPAWN_LATENCY_SECS"
    )


@pytest.mark.parametrize(
    "verdict_label, overrides", [("stale", _HB_STALE), ("absent", None)],
    ids=["stale", "absent"],
)
def test_unit_that_stops_heartbeating_mid_defer_drops_into_the_shorter_grace(
    tmp_path, verdict_label, overrides,
):
    """A unit that stops heartbeating WHILE deferred (e.g. it crashed
    mid-merge) must drop into the shorter bounded stale/absent grace instead
    of waiting out the rest of the busy grace -- drain_gate's in-loop
    stale/absent re-classification (scripts/restart-all-orchestrators.sh::
    drain_gate, the `verdict == "stale"/"absent"` block inside its busy poll
    loop that hands off to drain_await_fresh) and that block's trailing
    `else` arm, which proceeds once the shorter grace elapses with the
    heartbeat still unfresh. Parametrized over the two ways a dead unit
    stops reporting: its heartbeat ages out ("stale") or its file
    disappears entirely ("absent") -- drain_gate treats both identically.

    The busy grace (60s, via wait_proof_grace_secs) and the unknown grace (0s)
    are deliberately asymmetric, and that asymmetry IS the assertion: this
    run only completes in a few seconds because ORCH_DRAIN_UNKNOWN_GRACE_SECS
    is 0. A regression that kept waiting out the 60s busy grace instead would
    still eventually restart with the same "proceeding" text, but only after
    consuming the whole busy grace -- which is exactly what the RED proof
    (mutant MB) demonstrates via the run's stall bound.
    """
    # ONE binding feeding both the grace and the timeout -- see
    # df_pytest_isolation.py::wait_proof_grace_secs. Deliberately unreachable here:
    # the point is that the run finishes long before this busy grace would.
    stall_timeout = 15

    result, state, polls = _run_busy_unit_through(
        tmp_path, [_Rewrite(after="busy", to=overrides)],
        stall_timeout=stall_timeout,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS=str(wait_proof_grace_secs(stall_timeout)),
        ORCH_DRAIN_UNKNOWN_GRACE_SECS="0",
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    # THE LOAD-BEARING ASSERTION: drain_gate's TOP-LEVEL stale/absent path
    # -- the early `return 0` it takes on the verdict from its very first
    # drain_await_fresh, above the defer line -- prints a byte-identical
    # "proceeding" line but returns BEFORE any defer line, so this is what
    # proves the IN-LOOP re-classification block ran, not the top-level path
    # with the unit simply starting stale/absent. The rewrite waits for the
    # gate's first busy poll, so correct code cannot reach that top-level path.
    assert f"deferring restart of {UNIT_R}: mid-merge" in result.stdout, (
        f"expected a defer line before the re-classification; got "
        f"stdout={result.stdout!r}"
    )
    assert (
        f"proceeding with restart of {UNIT_R}: heartbeat {verdict_label} "
        "after 0s grace"
    ) in result.stdout, (
        f"expected the shorter-grace proceed line; got stdout={result.stdout!r}"
    )
    assert "force-restarting" not in result.stdout.lower(), (
        f"expected the shorter unknown grace, not the busy grace; got "
        f"stdout={result.stdout!r}"
    )
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )
    assert (verdict_label, UNIT_R) in polls, (
        f"the gate never READ the {verdict_label} rewrite: ledger={polls!r} "
        f"stdout={result.stdout!r}"
    )


def test_unit_that_stops_heartbeating_mid_defer_proceeds_after_a_nonzero_grace_elapses(
    tmp_path,
):
    """Sibling of test_unit_that_stops_heartbeating_mid_defer_drops_into_the_
    shorter_grace, covering the arm that test's ORCH_DRAIN_UNKNOWN_GRACE_SECS=0
    cannot reach (reviewer_comprehensive #5): with a grace of 0,
    the stale/absent poll loop in
    scripts/restart-all-orchestrators.sh::drain_await_fresh breaks on its
    FIRST elapsed-check, before ever sleeping or re-reading the heartbeat --
    so the "poll at least once with a nonzero grace, never see a fresh
    reading, then proceed" combination, entered from the MID-DEFER
    drain_await_fresh call nested inside drain_gate's busy poll loop (rather
    than from drain_gate's own opening await), had no test at all (only the
    top-level entry point had a same-shaped zero-grace test; neither entry
    had a nonzero one). A heartbeat that STAYS stale once the gate has seen
    it busy (no further rewrite -- unlike the tests below, which hand the
    gate a fresh reading afterwards, this one deliberately lets the grace
    genuinely elapse) with a small nonzero grace forces at least one real
    sleep-and-recheck cycle before the grace elapses.
    """
    # ONE binding feeding both the grace and the timeout -- see
    # df_pytest_isolation.py::wait_proof_grace_secs. Deliberately unreachable here.
    stall_timeout = 15
    unknown_grace = 3

    result, state, polls = _run_busy_unit_through(
        tmp_path, [_Rewrite(after="busy", to=_HB_STALE)],
        stall_timeout=stall_timeout,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS=str(wait_proof_grace_secs(stall_timeout)),
        ORCH_DRAIN_UNKNOWN_GRACE_SECS=str(unknown_grace),
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert f"deferring restart of {UNIT_R}: mid-merge" in result.stdout, (
        f"expected a defer line before the re-classification; got "
        f"stdout={result.stdout!r}"
    )
    assert (
        f"proceeding with restart of {UNIT_R}: heartbeat stale "
        f"after {unknown_grace}s grace"
    ) in result.stdout, (
        f"expected the nonzero-grace proceed line; got stdout={result.stdout!r}"
    )
    assert "force-restarting" not in result.stdout.lower(), (
        f"expected the shorter unknown grace, not the busy grace; got "
        f"stdout={result.stdout!r}"
    )
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )
    assert ("stale", UNIT_R) in polls, (
        f"the gate never READ the stale rewrite: ledger={polls!r} "
        f"stdout={result.stdout!r}"
    )


@pytest.mark.parametrize(
    "verdict_label, overrides", [("stale", _HB_STALE), ("absent", None)],
    ids=["stale", "absent"],
)
def test_unit_that_drains_during_the_unknown_grace_resumes_after_the_await(
    tmp_path, verdict_label, overrides,
):
    """drain_gate's SECOND resume site: the post-drain_await_fresh idle
    verdict (scripts/restart-all-orchestrators.sh::drain_gate, the
    `verdict == "idle"` arm nested inside its in-loop stale/absent handoff,
    which reads _DRAIN_VERDICT rather than making a fresh
    drain_check_verdict call). A unit that stops
    heartbeating mid-defer -- via either way a dead unit stops reporting,
    "stale" or "absent" (parametrized to match its sibling,
    test_unit_that_stops_heartbeating_mid_defer_drops_into_the_shorter_grace;
    reviewer_comprehensive #5 -- this test previously covered only "stale")
    -- then comes back drained WHILE still inside the bounded unknown grace,
    must resume the restart from there.

    THE DISCRIMINATOR: this site's resume line
    (f"resuming restart of {UNIT_R}: drained") is byte-identical to the
    in-loop resume site's (drain_gate's `verdict == "idle"` arm reached
    straight from the busy poll loop, pinned by
    test_busy_unit_that_drains_mid_defer_resumes_and_restarts), so the two
    can't be told apart by text. They're told apart by a POLL COUNT instead,
    in the script's own clock (see _polls_outlasting): drain_await_fresh
    never consults the force-fire clock, and the idle rewrite waits for one
    more stale/absent poll than the outer busy loop can make before its
    _SHORT_FORCE_FIRE_SECS deadline. Had control stayed in that loop, it
    would have force-fired before the idle was ever written, so a resume
    line with no force line proves the idle was read INSIDE
    drain_await_fresh. Do not "simplify" the idle rewrite's
    `polls=_polls_outlasting(...)` count; it is the assertion.

    That proof reads the script's own clock, but REACHING the scenario is
    not load-proof: the stale/absent rewrite must still win the one race
    documented at _SHORT_FORCE_FIRE_SECS. Losing it force-fires with no
    detour, which fails the force-line assertion here and can never pass it.
    """
    # ORCH_DRAIN_UNKNOWN_GRACE_SECS is the must-never-elapse bound here (the
    # unit drains on its own a few polls into it); ONE binding still feeds it
    # from stall_timeout, per df_pytest_isolation.py::wait_proof_grace_secs.
    stall_timeout = 20
    outlasting = _polls_outlasting(_SHORT_FORCE_FIRE_SECS)

    result, state, polls = _run_busy_unit_through(
        tmp_path,
        [
            _Rewrite(after="busy", to=overrides),
            _Rewrite(after=verdict_label, to=_HB_IDLE, polls=outlasting),
        ],
        stall_timeout=stall_timeout,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS=str(_SHORT_FORCE_FIRE_SECS),
        ORCH_DRAIN_UNKNOWN_GRACE_SECS=str(wait_proof_grace_secs(stall_timeout)),
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert f"deferring restart of {UNIT_R}: mid-merge" in result.stdout, (
        f"expected a defer line before the stale interlude; got "
        f"stdout={result.stdout!r}"
    )
    assert f"resuming restart of {UNIT_R}: drained" in result.stdout, (
        f"expected the post-await idle resume line; got stdout={result.stdout!r}"
    )
    # THE SITE-2 PROOF -- see the docstring's poll-count argument.
    assert "force-restarting" not in result.stdout.lower(), (
        f"expected the resume to come from inside drain_await_fresh, not a "
        f"force-fire; got stdout={result.stdout!r}"
    )
    # Fail-toward-convergence proof: the resume must come from the idle
    # verdict itself, not from the unknown grace merely elapsing.
    assert "proceeding with restart" not in result.stdout, (
        f"expected the idle verdict to resume the restart, not the unknown "
        f"grace elapsing; got stdout={result.stdout!r}"
    )
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )
    busy, unfresh, idle = ("busy", UNIT_R), (verdict_label, UNIT_R), ("idle", UNIT_R)
    assert busy in polls and polls == (
        [busy] * polls.count(busy) + [unfresh] * polls.count(unfresh) + [idle]
    ), (
        f"expected one or more busy polls, then {verdict_label} polls, then "
        f"exactly one idle poll; ledger={polls!r} stdout={result.stdout!r}"
    )
    assert polls.count(unfresh) >= outlasting, (
        f"the ledger's shape is fine; its {verdict_label} run is not. The idle "
        f"rewrite waits for {outlasting} {verdict_label} polls, so a shorter "
        f"run means something other than that count released it, and the "
        f"site-2 proof above no longer holds. ledger={polls!r} "
        f"stdout={result.stdout!r}"
    )


def test_busy_stale_busy_oscillation_does_not_reset_the_force_fire_anchor(tmp_path):
    """The deliberate NON-reset of `start_secs` in drain_gate's
    busy-resumption arm (scripts/restart-all-orchestrators.sh::drain_gate,
    the `elif verdict == "busy"` arm of its in-loop stale/absent handoff --
    the one carrying the "anchored once ... can't defer the forced restart
    indefinitely" comment): a unit that goes busy -> stale -> busy again
    must NOT get a fresh force-fire deadline on the second busy reading --
    the deadline is anchored to when the unit FIRST went busy.

    The unit goes stale once the gate has seen it busy, comes back busy once
    the gate has polled the stale state _polls_outlasting(F) times (F =
    _SHORT_FORCE_FIRE_SECS), and drains -- the idle TRAP -- once the gate
    has polled busy again. By _polls_outlasting's lemma, that counted stale
    run alone carries the script at least F seconds past its first defer, so
    the two counterfactuals differ in what the script does next, measured in
    its own clock:
      - Anchor PRESERVED (correct): elapsed already exceeds F when the unit
        re-defers, so the very next loop-top check force-fires. Exactly one
        busy poll follows the stale run and the trap is never read: a force
        line and no resume line.
      - Anchor RESET (the regression): elapsed restarts at 0, so the loop
        polls again, reads the trap and prints "resuming restart of <unit>:
        drained". Even if the trap lands late, the ledger shows a second busy
        poll after the stale run.
    Every assertion below reads what the script itself did, its stdout and
    its own poll ledger: exactly two defer lines (the initial one plus the
    re-defer after the stale interlude, itself independent corroboration
    that the oscillation happened), a force line PRESENT, a resume line
    ABSENT, and a ledger that ends on the stale run followed by exactly one
    busy poll. Host load cannot turn a reset anchor into a pass. REACHING
    the oscillation is not load-proof, though: the first (busy->stale)
    rewrite must win the one race documented at _SHORT_FORCE_FIRE_SECS.
    Losing it force-fires after a single defer, which fails the defer-count
    assertion.
    """
    # ORCH_DRAIN_UNKNOWN_GRACE_SECS is a must-never-elapse bound here (the
    # unit comes back busy on its own a few polls into it), so this site wants
    # the LARGEST stall bound a wait-proving test may legally take -- which
    # is precisely what WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS is defined to be.
    # The 22 -> wait_proof_grace_secs(22)=88 <= 90 derivation, and why that
    # ceiling is load-bearing, live ONCE at that constant in
    # df_pytest_isolation and are deliberately not re-spelled here (task 4890
    # amendment): a bare literal would survive a move of
    # WAIT_PROOF_GRACE_MULTIPLIER or LEAK_SELF_TERMINATION_CEILING_SECS with a
    # silently-wrong comment, out of reach of
    # test_the_spawn_timeout_cap_is_the_largest_the_ceiling_permits, which
    # pins the constant but cannot see a copy of its arithmetic.
    stall_timeout = WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS
    outlasting = _polls_outlasting(_SHORT_FORCE_FIRE_SECS)

    result, state, polls = _run_busy_unit_through(
        tmp_path,
        [
            _Rewrite(after="busy", to=_HB_STALE),
            _Rewrite(after="stale", to=_HB_BUSY, polls=outlasting),
            _Rewrite(after="busy", to=_HB_IDLE),  # the TRAP -- see the docstring
        ],
        stall_timeout=stall_timeout,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS=str(_SHORT_FORCE_FIRE_SECS),
        ORCH_DRAIN_UNKNOWN_GRACE_SECS=str(wait_proof_grace_secs(stall_timeout)),
    )

    context = f"ledger={polls!r} stdout={result.stdout!r}"
    assert result.returncode == 0, f"{context} stderr={result.stderr!r}"
    defer_count = result.stdout.count(f"deferring restart of {UNIT_R}: mid-merge")
    assert defer_count == 2, (
        f"expected exactly two defer lines (initial + re-defer after the "
        f"stale interlude), which also independently catches a disabled "
        f"stale/absent handoff; got count={defer_count} {context}"
    )
    # THE ANCHOR PROOF -- see the docstring's two counterfactuals.
    assert f"resuming restart of {UNIT_R}: drained" not in result.stdout, (
        f"expected NO resume line -- one here means start_secs was reset "
        f"on the busy-resumption arm; {context}"
    )
    assert f"force-restarting {UNIT_R}" in result.stdout, (
        f"expected the preserved anchor to force-fire on the loop-top check "
        f"right after the re-defer: the counted stale run had already carried "
        f"the script past F={_SHORT_FORCE_FIRE_SECS}s; {context}"
    )
    assert ["--user", "restart", UNIT_R] in state["calls"], (
        f"expected a restart call for {UNIT_R}; got calls={state['calls']!r}"
    )
    stale, busy = ("stale", UNIT_R), ("busy", UNIT_R)
    assert polls.count(stale) >= outlasting, (
        f"the ledger holds {polls.count(stale)} stale poll(s), expected >= "
        f"{outlasting}: the busy rewrite waits for that many, so fewer means "
        f"something other than that count ended the stale run, and the "
        f"script may not have been past F={_SHORT_FORCE_FIRE_SECS}s when it "
        f"re-deferred. {context}"
    )
    assert polls[-2:] == [stale, busy], (
        f"the ledger's stale COUNT is fine; its ending is not. After the "
        f"stale run the gate must poll busy exactly ONCE -- the re-defer read "
        f"-- and then force-fire. A second poll means the loop kept polling "
        f"past F, i.e. start_secs was reset on the busy-resumption arm. "
        f"{context}"
    )


# ---------------------------------------------------------------------------
# The in-flight fleet-redeploy lease (task 4755), producer side.
#
# INVARIANT: for as long as a sweep is running, `$ORCH_FLEET_LEASE` names a
# live lease recording the sweep's own pid, the epoch it started, and the unit
# it is currently restarting -- and it is gone again on every exit path the
# shell can catch. The three readers (the watchdog's staleness backstop, the
# merge-landed coordinator, and the watchdog's liveness probe) all stand down
# while that file is live, which is how the fleet stops redeploying on top of
# its own in-flight sweep.
#
# This half of the suite owns MID-SWEEP observation and SIGNAL handling,
# matching how the two suites already divide; the exit-path lifecycle
# assertions that pair with the clock stamp live in
# tests/scripts/test_restart_all_orchestrators.py.
# ---------------------------------------------------------------------------

UNIT_S = synthetic_unit("solar")


def _lease_observations(state_path):
    """Every mid-sweep lease snapshot the fake systemctl recorded, in order."""
    return _load_state(state_path).get("lease_observations", [])


@contextlib.contextmanager
def _sweep_in_background(bin_dir, state_path, fleet_dir, lease_path, *extra_args, env=None):
    """Spawn the sweep, yield (popen, pgid) once its lease is on disk, always reap.

    A foreground `run_in_new_session` cannot serve the signal tests: they need
    to signal a sweep that is still running, and the only way to know one has
    got as far as acquiring its lease is to watch for the file. Session
    isolation and the group kill are kept -- `start_new_session=True` plus a
    pgid frozen at spawn is exactly `run_in_new_session`'s own defence, and for
    the same task-845 reason (`os.getpgid` on a reaped-and-recycled pid resolves
    the NEW owner's group). The `finally` is what honours the task-3798 leaked
    drain-process guard: whatever the test did or failed to do, the whole group
    is SIGKILLed before the test returns.
    """
    full_env = dict(os.environ)
    full_env["PATH"] = f"{bin_dir}{os.pathsep}{full_env['PATH']}"
    full_env["FAKE_SYSTEMCTL_STATE"] = str(state_path)
    full_env["ORCH_FLEET_DIR"] = str(fleet_dir)
    full_env["ORCH_FLEET_LEASE"] = str(lease_path)
    if env:
        full_env.update(env)
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), *extra_args],
        env=full_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pgid = proc.pid
    try:
        deadline = time.monotonic() + load_scaled_grace(
            10, cap_secs=WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS,
        )
        while not lease_path.exists():
            assert proc.poll() is None, (
                f"the sweep exited (rc={proc.returncode}) before writing a lease at "
                f"{lease_path}"
            )
            assert time.monotonic() < deadline, (
                f"no lease appeared at {lease_path} while the sweep ran"
            )
            time.sleep(0.05)
        yield proc, pgid
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=10)


def _await_gate_poll(proc, trace_path, poll):
    """Return once the backgrounded sweep's drain-poll ledger holds *poll*.

    *poll* is a (verdict, unit) record. Fails, carrying the sweep's output, if
    the sweep exits first, and fails at a must-not-hang deadline.
    """
    deadline = time.monotonic() + load_scaled_grace(
        10, cap_secs=WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS,
    )
    while poll not in read_drain_poll_trace(trace_path, complete_only=True):
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=10)
            pytest.fail(
                f"the sweep exited (rc={proc.returncode}) before its gate polled "
                f"{poll!r}; ledger="
                f"{read_drain_poll_trace(trace_path, complete_only=True)!r} "
                f"stdout={stdout!r} stderr={stderr!r}"
            )
        assert time.monotonic() < deadline, (
            f"the sweep's gate never polled {poll!r}; ledger="
            f"{read_drain_poll_trace(trace_path, complete_only=True)!r}"
        )
        time.sleep(0.05)


def test_lease_is_held_mid_sweep_and_names_the_sweeps_own_pid(tmp_path):
    """(a) While the sweep runs, the lease records {pid, started_ts, current_unit}.

    `pid` is asserted to be the SWEEP's pid, not merely a positive integer:
    the fake reads /proc/<pid>/cmdline at observation time, and a lease whose
    pid names some other process would silently defeat every reader -- all
    three of them stand down only while that pid is alive, so a wrong pid is
    either a lease that never expires or one that never holds.
    """
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )

    result = _run_script(
        bin_dir, state_path, fleet_dir,
        env={"RESTART_VERIFY_TIMEOUT": "5", "ORCH_FLEET_LEASE": str(lease_path)},
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    observations = [o for o in _lease_observations(state_path) if o["lease"] is not None]
    assert observations, (
        f"no systemctl call observed a lease on disk; the sweep must hold one "
        f"for its whole run. observations={_lease_observations(state_path)!r} "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    for obs in observations:
        lease = obs["lease"]
        assert set(lease) == {"pid", "started_ts", "current_unit"}, (
            f"lease body must carry exactly pid/started_ts/current_unit; got {lease!r}"
        )
        assert isinstance(lease["pid"], int) and lease["pid"] > 0, (
            f"pid must be a positive int; got {lease['pid']!r}"
        )
        assert obs["pid_cmdline"] is not None and "restart-all-orchestrators.sh" in obs["pid_cmdline"], (
            f"the lease pid {lease['pid']} must be the sweep's own process; "
            f"/proc said {obs['pid_cmdline']!r}"
        )
        assert isinstance(lease["started_ts"], (int, float)), (
            f"started_ts must be numeric; got {lease['started_ts']!r}"
        )
        assert 0 <= obs["observed_at"] - lease["started_ts"] < 300, (
            f"started_ts {lease['started_ts']!r} is not a plausible epoch for a "
            f"sweep observed at {obs['observed_at']!r}"
        )


def test_lease_current_unit_advances_in_ordered_units_order(tmp_path):
    """(b) `current_unit` names the unit being restarted RIGHT NOW.

    This is the field the liveness probe scopes its suppression on, so a lease
    that named only "some sweep is running" would force a blanket liveness
    disable -- which I5 forbids. Two units, with SELF_UNIT among them, also
    pins the deferred-self ordering: ordered_units puts everything except
    SELF_UNIT first in enumeration order and appends SELF_UNIT last, so
    current_unit must walk [UNIT_S, UNIT_R] even though list-units reported
    [UNIT_R, UNIT_S].
    """
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path,
        running_units=[UNIT_R, UNIT_S],
        units={UNIT_R: {"scenario": "fresh"}, UNIT_S: {"scenario": "fresh"}},
    )

    result = _run_script(
        bin_dir, state_path, fleet_dir,
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_FLEET_LEASE": str(lease_path),
            "SELF_UNIT": UNIT_R,
        },
    )

    assert result.returncode == 0, (
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    observations = [o for o in _lease_observations(state_path) if o["lease"] is not None]
    # Dedup CONSECUTIVE repeats only: each unit is the subject of several
    # systemctl calls, and what is under test is the order of the transitions,
    # not how many calls each unit happened to make.
    walk = []
    for obs in observations:
        value = obs["lease"]["current_unit"]
        if not walk or walk[-1] != value:
            walk.append(value)
    assert walk == ["", UNIT_S, UNIT_R], (
        f"current_unit must start empty (the lease is acquired before any unit "
        f"is enumerated), then follow ordered_units with SELF_UNIT={UNIT_R} "
        f"last; got {walk!r} from observations={observations!r}"
    )
    # The gate runs BEFORE the restart, so a unit deferred for its whole busy
    # grace is still correctly named as current -- pinned by the fact that the
    # unit's very first observed call already sees its own name.
    first_for_self = next(
        o for o in observations if o["args"][:2] == ["restart", UNIT_R]
    )
    assert first_for_self["lease"]["current_unit"] == UNIT_R, (
        f"the lease must already name {UNIT_R} by the time it is restarted; "
        f"got {first_for_self!r}"
    )


def test_sigterm_mid_sweep_releases_the_lease(tmp_path):
    """(g) A SIGTERMed sweep releases its lease.

    The script had NO trap before this task, and an untrapped SIGTERM kills
    the shell WITHOUT running an EXIT trap -- so this fails against a naive
    `trap lease_release EXIT` alone. Operators stop a sweep this way
    (`systemctl --user stop`, a killed transient unit), and a lease left
    behind by one suppresses every redeploy tier until the max-age bound
    expires.
    """
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    # Busy heartbeat + a grace far longer than this test: the sweep parks in
    # drain_gate's defer loop, which is what gives us a sweep to signal.
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=False, ts_epoch=time.time())

    with _sweep_in_background(
        bin_dir, state_path, fleet_dir, lease_path, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_RESTART_FORCE_FIRE_AFTER_SECS": str(
                wait_proof_grace_secs(load_scaled_grace(
                    10, cap_secs=WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS,
                ))
            ),
            "ORCH_DRAIN_POLL_INTERVAL_SECS": "1",
        },
    ) as (proc, pgid):
        assert lease_path.exists()
        # The GROUP, so the foreground `sleep` dies too: bash defers a trap
        # until the running foreground command returns, so signalling the
        # shell alone would stall the release for a whole poll interval.
        os.killpg(pgid, signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=30)

    assert not lease_path.exists(), (
        f"a SIGTERMed sweep must release its lease; {lease_path} still holds "
        f"{lease_path.read_text()!r}. stdout={stdout!r} stderr={stderr!r}"
    )


def test_sigkill_mid_sweep_leaves_the_lease_behind_by_design(tmp_path):
    """(h) SIGKILL strands the lease -- BY DESIGN, and the reason for the bound.

    Not a defect and not a gap to be closed: SIGKILL is uncatchable, so no
    amount of trapping can make the producer clean up after one. This test
    exists so that a future reader finding a stranded lease reads it as the
    ANTICIPATED case rather than a bug, and so the reader-side max-age bound
    (ORCH_FLEET_LEASE_MAX_AGE_SECS) can never be deleted as redundant: it is
    the ONLY thing standing between a SIGKILLed sweep and a wedged fleet.
    """
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    # Fault injection, not the remedy: widens the acquire->advance window so a
    # regression to snapshotting on the lease's first appearance fails the
    # current_unit precondition below.
    acquire_to_advance_latency_secs = 0.5
    _install_spawn_latency(bin_dir, acquire_to_advance_latency_secs)
    _write_heartbeat(fleet_dir, UNIT_R, merge_idle=False, ts_epoch=time.time())
    trace_path = tmp_path / "drain-poll-trace.tsv"

    with _sweep_in_background(
        bin_dir, state_path, fleet_dir, lease_path, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_RESTART_FORCE_FIRE_AFTER_SECS": str(
                wait_proof_grace_secs(load_scaled_grace(
                    10, cap_secs=WAIT_PROOF_SPAWN_TIMEOUT_CAP_SECS,
                ))
            ),
            "ORCH_DRAIN_POLL_INTERVAL_SECS": "1",
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
        },
    ) as (proc, pgid):
        # The sweep rewrites the lease once per unit before its gate parks; once
        # parked on UNIT_R it rewrites nothing more in the lease until its grace ends.
        _await_gate_poll(proc, trace_path, ("busy", UNIT_R))
        held = lease_path.read_bytes()
        assert json.loads(held)["current_unit"] == UNIT_R, (
            f"the snapshot must be the lease the sweep holds while parked on "
            f"{UNIT_R}; a snapshot of an earlier write is a moving target the "
            f"sweep may still overwrite before the kill. held={held!r}"
        )
        os.killpg(pgid, signal.SIGKILL)
        proc.communicate(timeout=30)
        assert wait_pid_gone(proc.pid), "the SIGKILLed sweep must actually be gone"

    assert lease_path.exists(), (
        "SIGKILL is uncatchable, so the lease MUST still be here -- if this "
        "ever starts passing by removal, something other than the script is "
        "deleting leases, and the reader-side max-age bound is being asked to "
        "cover a case it was never given"
    )
    assert lease_path.read_bytes() == held, (
        "the stranded lease must be byte-equal to what the sweep held"
    )


def test_every_exit_after_acquisition_is_covered_by_the_release_trap():
    """(f)+(j) Trap COVERAGE, asserted structurally -- the only way it can be.

    MEASURED, not assumed (2026-09-21): drain_gate's `_drain_validate_verdict`
    defensive `exit 1` is unreachable from outside the script, so it cannot be
    driven by a behavioural test at all. drain_check_verdict whitelists its own
    subprocess's output through a `case idle|busy|stale|absent` and coerces
    anything else to "absent", and drain_await_fresh sets _DRAIN_VERDICT only
    from that function -- so no heartbeat, no drain_check.py behaviour and no
    PATH shim can produce an unrecognised verdict. Driving the script with a
    `python3` on PATH that printed `bogus-verdict` and exited 0 produced
    `heartbeat absent after 0s grace` and exit 0, never the `BUG(task 3852)`
    abort. The branch is a backstop against a future IN-script refactor, which
    is precisely the change this test protects the lease against.

    So the checkable invariant is coverage rather than any one path: the EXIT
    trap is installed before execution can reach ANY function body, hence
    before every `exit` inside one. Two structural facts carry that:

    * the trap is installed before `mapfile -t running_units`, the first
      top-level statement after the definitions -- so no function has yet been
      CALLED, however early its `exit` sits in the file; and
    * the only `exit` textually before the trap is the argument-parse one,
      which is also (j): a rejected argument must leave NO lease, because
      acquisition happens after parsing.
    """
    lines = SCRIPT.read_text().splitlines()

    def _sole_index(pattern, what):
        hits = [i for i, line in enumerate(lines) if re.search(pattern, line)]
        assert len(hits) == 1, (
            f"expected exactly one {what} line matching {pattern!r}; got "
            f"{[(i + 1, lines[i]) for i in hits]!r}"
        )
        return hits[0]

    trap_at = _sole_index(r"^trap release_sweep_state EXIT$", "EXIT-trap install")
    acquire_at = _sole_index(r"^lease_acquire$", "top-level lease_acquire call")
    enumerate_at = _sole_index(r"^mapfile -t running_units", "unit-enumeration")

    assert trap_at < acquire_at, (
        "the trap must be installed BEFORE the lease is acquired: an exit "
        "between the two is then harmless (rm -f is idempotent), whereas the "
        "reverse order strands a lease on any failure inside lease_acquire"
    )
    assert acquire_at < enumerate_at, (
        "the lease must be held for the whole sweep, so it is acquired before "
        "any unit is enumerated"
    )
    assert trap_at < enumerate_at, (
        "the trap must be installed before the first top-level statement that "
        "calls a function -- otherwise an `exit` inside a function body (e.g. "
        "_drain_validate_verdict's defensive abort) escapes the release"
    )

    pre_trap_exits = [
        (i + 1, lines[i]) for i, line in enumerate(lines[:trap_at])
        if re.match(r"^\s*exit \d+\s*$", line)
    ]
    assert len(pre_trap_exits) == 1, (
        f"exactly one exit may precede the trap -- the argument-parse "
        f"rejection, which must write no lease; got {pre_trap_exits!r}"
    )
    reject_at = _sole_index(r"unexpected argument", "argument-rejection")
    assert reject_at < trap_at < acquire_at, (
        f"the argument rejection (line {reject_at + 1}) must stay ahead of the "
        f"trap and the acquisition, so an unknown argument never writes a lease"
    )


# ---------------------------------------------------------------------------
# task 5371: the two-stage fleet drain, per unit since task 7297. When the sweep
# reaches a unit it writes that unit's drain request (Stage A), then drain_gate
# awaits its in-flight merge verifies (Stage B) rather than burning the busy
# grace and killing them.
# ---------------------------------------------------------------------------

# The spec's own example epoch; `_install_fixed_epoch` makes the sweep stamp it.
_REQUESTED_TS = 1_791_240_000
_INVOCATION_R = "caaef715c93445dbb0c1cc608a9f4ef8"
_INVOCATION_S = "0123456789abcdef0123456789abcdef"


def _verifying_entry(*, deadline_in):
    now = time.time()
    return {
        "task_id": "5371", "host": "local", "kind": "verify",
        "started_ts": now - 60, "deadline_ts": now + deadline_in,
    }


def _hb_drain(verifies, *, halted=True, refused=None):
    """`_write_heartbeat` overrides for a task-5371 producer that has seen this
    sweep's request (its requested_ts is the `_install_fixed_epoch` one).
    merge_idle stays False: the queue is never empty on the units this is for."""
    return {
        "merge_idle": False,
        "drain": {
            "requested_ts": _REQUESTED_TS,
            "admission_halted": halted,
            "refused": refused,
        },
        "verifies_in_flight": verifies,
    }


def _drain_observations(state):
    """The drain requests held at each `restart` call, in restart order."""
    return [
        (o["args"][1], o["requests"])
        for o in state["drain_request_observations"]
        if o["args"][:1] == ["restart"]
    ]


# drain_check.py judges heartbeat freshness and an in-flight verify's deadline on the
# wall clock, so both sit where no sweep's wall-clock length can change a verdict.
_WALL_CLOCK_HORIZON_SECS = 3600


def _assert_each_unit_holds_only_its_own_request_at_its_restart(
    tmp_path, *, spawn_latency_secs=None,
) -> int:
    """Returns how many interpreter starts the sweep made."""
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path,
        running_units=[UNIT_R, UNIT_S],
        units={
            UNIT_R: {"scenario": "fresh", "InvocationID": _INVOCATION_R},
            UNIT_S: {"scenario": "fresh", "InvocationID": _INVOCATION_S},
        },
    )
    _install_fixed_epoch(bin_dir, _REQUESTED_TS)
    if spawn_latency_secs is not None:
        _install_spawn_latency(bin_dir, spawn_latency_secs)
    for unit in (UNIT_R, UNIT_S):
        _write_heartbeat(fleet_dir, unit, **_HB_IDLE)

    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path, "--drain",
        env={
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_FLEET_LEASE": str(lease_path),
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
            "ORCH_DRAIN_FRESH_WINDOW_SECS": str(_WALL_CLOCK_HORIZON_SECS),
        },
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    state = _load_state(state_path)
    polls = read_drain_poll_trace(trace_path)
    sweep_pid = next(
        o["lease"]["pid"] for o in state["lease_observations"] if o["lease"] is not None
    )

    def expected(unit, invocation_id):
        return {
            "unit": unit,
            "invocation_id": invocation_id,
            "sweep_pid": sweep_pid,
            "requested_ts": _REQUESTED_TS,
        }

    assert _drain_observations(state) == [
        (UNIT_R, {f"{UNIT_R}.drain.json": expected(UNIT_R, _INVOCATION_R)}),
        (UNIT_S, {f"{UNIT_S}.drain.json": expected(UNIT_S, _INVOCATION_S)}),
    ], (
        "each unit's request must be written when the sweep reaches it and "
        "removed right after its own restart"
    )
    for _, held in _drain_observations(state):
        for body in held.values():
            assert [type(body[k]) for k in ("unit", "invocation_id", "sweep_pid", "requested_ts")] == [
                str, str, int, int,
            ], body
    assert not list(fleet_dir.glob("*.drain.json")), "the sweep must leave no request behind"
    assert polls == [("idle", UNIT_R), ("idle", UNIT_S)], (
        f"each unit's gate must poll once and take the idle fast path; ledger={polls!r}"
    )
    return len(state["calls"]) + len(polls)


def test_a_units_request_is_written_only_when_the_sweep_reaches_it(tmp_path):
    """The request is the contract orchestrator.fleet_drain reads: exactly the
    keys unit/invocation_id/sweep_pid/requested_ts, as str/str/int/int, at
    <fleet_dir>/<unit>.drain.json -- written when the sweep reaches that unit,
    so at each restart the sweep holds that unit's request and no other
    (task 7297: a unit later in the order keeps admitting merges meanwhile).

    The units hold legacy (pre-5371) heartbeats, so the gate ignores the
    requests and only their presence is under test.
    """
    _assert_each_unit_holds_only_its_own_request_at_its_restart(tmp_path)


# Delays every interpreter start so their sleeps alone outlast a whole-run bound the size of _SWEEP_STALL_TIMEOUT_SECS.
_STARVED_REQUEST_SWEEP_SPAWN_LATENCY_SECS = 2.5


@pytest.mark.timing(
    reason="the stall bound is under test: a progressing sweep with starved interpreter starts must not trip it",
)
def test_the_request_sweep_completes_when_every_interpreter_start_is_starved(tmp_path):
    """The offline-lane red of task 12612 (pass 20261203T122250-d41eba) made
    deterministic. The sweep is correct and keeps making progress, so it must
    complete however slow its interpreter starts are."""
    starts = _assert_each_unit_holds_only_its_own_request_at_its_restart(
        tmp_path, spawn_latency_secs=_STARVED_REQUEST_SWEEP_SPAWN_LATENCY_SECS,
    )
    assert starts * _STARVED_REQUEST_SWEEP_SPAWN_LATENCY_SECS > _SWEEP_STALL_TIMEOUT_SECS, (
        f"{starts} starved interpreter starts sleep only "
        f"{starts * _STARVED_REQUEST_SWEEP_SPAWN_LATENCY_SECS}s in all, inside the "
        f"{_SWEEP_STALL_TIMEOUT_SECS}s stall bound, so a whole-run bound of that size "
        "would not have killed this sweep either and this guard proves nothing; raise "
        "_STARVED_REQUEST_SWEEP_SPAWN_LATENCY_SECS"
    )


UNIT_SELF = synthetic_unit("dark-factory")


@contextlib.contextmanager
def _drain_requests_seen_at_gate_poll(fleet_dir, trace_path, poll):
    """Yield a list that receives the names of the drain requests on disk at
    the moment the gate's ledger first records `poll`, a (verdict, unit) pair.

    The ledger is appended after the poll read the heartbeat and before the
    gate acts on it, so the snapshot is taken while the sweep is still in that
    unit's gate -- see _rewrites_on_gate_polls for why the ledger, not a clock.
    """
    seen = []
    stop = threading.Event()

    def _watch():
        while not stop.is_set():
            if poll in read_drain_poll_trace(trace_path, complete_only=True):
                seen.append(sorted(p.name for p in Path(fleet_dir).glob("*.drain.json")))
                return
            stop.wait(_REWRITE_WATCH_INTERVAL_SECS)

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()
    try:
        yield seen
    finally:
        stop.set()
        watcher.join(timeout=5)


def _three_unit_drain_sweep(tmp_path, heartbeats):
    """Fake systemctl over [UNIT_R, UNIT_S, UNIT_SELF] with SELF_UNIT=UNIT_SELF,
    the sweep order of the 2026-10-20 incident (reify, a later project,
    dark-factory last). `heartbeats` maps each unit to `_write_heartbeat`
    overrides. Returns (bin_dir, state_path, fleet_dir, trace_path, env)."""
    fleet_dir = tmp_path / "fleet"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    units = [UNIT_R, UNIT_S, UNIT_SELF]
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=units,
        units={unit: {"scenario": "fresh"} for unit in units},
    )
    _install_fixed_epoch(bin_dir, _REQUESTED_TS)
    for unit in units:
        _write_heartbeat(fleet_dir, unit, **heartbeats[unit])
    env = {
        "SELF_UNIT": UNIT_SELF,
        "RESTART_VERIFY_TIMEOUT": "5",
        "ORCH_DRAIN_POLL_INTERVAL_SECS": str(_DRAIN_POLL_INTERVAL_SECS),
        "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
    }
    return bin_dir, state_path, fleet_dir, trace_path, env


def _assert_only_the_awaited_unit_is_halted(tmp_path, *, spawn_latency_secs=None) -> float:
    """Returns how long the sweep itself ran, in seconds."""
    awaited_polls = 3
    bin_dir, state_path, fleet_dir, trace_path, env = _three_unit_drain_sweep(
        tmp_path,
        {
            UNIT_R: _hb_drain([_verifying_entry(deadline_in=3600)]),
            UNIT_S: _hb_drain([]),
            UNIT_SELF: _hb_drain([]),
        },
    )
    if spawn_latency_secs is not None:
        _install_spawn_latency(bin_dir, spawn_latency_secs)

    with (
        _drain_requests_seen_at_gate_poll(
            fleet_dir, trace_path, ("verifying", UNIT_R),
        ) as seen_while_awaiting,
        _rewrites_on_gate_polls(
            fleet_dir, UNIT_R, trace_path,
            [_Rewrite(after="verifying", to=_hb_drain([]), polls=awaited_polls)],
        ),
    ):
        started = time.monotonic()
        result = _run_sweep_while_progressing(
            bin_dir, state_path, fleet_dir, trace_path, "--drain", env=env,
        )
        sweep_secs = time.monotonic() - started

    polls = read_drain_poll_trace(trace_path)
    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert polls == (
        [("verifying", UNIT_R)] * (len(polls) - 3)
        + [("idle", UNIT_R), ("idle", UNIT_S), ("idle", UNIT_SELF)]
    ) and len(polls) - 3 >= awaited_polls, (
        f"the sweep must await {UNIT_R}'s verify, then find the later units "
        f"drained at their first poll. {context}"
    )
    assert seen_while_awaiting == [[f"{UNIT_R}.drain.json"]], (
        f"while the sweep awaits {UNIT_R}, only {UNIT_R}'s request may exist; "
        f"got {seen_while_awaiting!r}. {context}"
    )
    held_at_each_restart = [
        (unit, sorted(held)) for unit, held in _drain_observations(_load_state(state_path))
    ]
    assert held_at_each_restart == [
        (unit, [f"{unit}.drain.json"]) for unit in (UNIT_R, UNIT_S, UNIT_SELF)
    ], f"each unit must hold exactly its own request at its restart. {context}"
    assert not list(fleet_dir.glob("*.drain.json")), (
        f"the sweep must release every request it wrote. {context}"
    )
    return sweep_secs


def test_a_later_units_admission_is_not_halted_while_an_earlier_units_verify_is_awaited(
    tmp_path,
):
    """Task 7297, the 2026-10-20 incident: the sweep waited 8009 s on reify's
    verify while dark-factory, later in the order, sat with its merge admission
    halted the whole time. Now a unit's request -- what halts its admission --
    exists only from the moment the sweep reaches it until its restart."""
    _assert_only_the_awaited_unit_is_halted(tmp_path)


_STARVED_SPAWN_LATENCY_SECS = 0.75


def test_the_awaited_verify_sweep_completes_when_every_interpreter_start_is_starved(tmp_path):
    sweep_secs = _assert_only_the_awaited_unit_is_halted(
        tmp_path, spawn_latency_secs=_STARVED_SPAWN_LATENCY_SECS,
    )
    assert sweep_secs > _SWEEP_STALL_TIMEOUT_SECS, (
        f"the starved sweep finished in {sweep_secs:.2f}s, inside the "
        f"{_SWEEP_STALL_TIMEOUT_SECS}s stall bound, so a whole-run bound of that size "
        "would not have killed it either and this guard proves nothing; raise "
        "_STARVED_SPAWN_LATENCY_SECS"
    )


_STALL_PIN_TIMEOUT_SECS = 3


def _assert_a_repolling_sweep_is_reported_as_stalled(tmp_path, *, first_poll_latency_secs=None):
    bin_dir, state_path, fleet_dir, trace_path, env = _three_unit_drain_sweep(
        tmp_path,
        {
            UNIT_R: _hb_drain([_verifying_entry(deadline_in=3600)]),
            UNIT_S: _hb_drain([]),
            UNIT_SELF: _hb_drain([]),
        },
    )
    env["ORCH_DRAIN_VERIFY_MAX_WAIT_SECS"] = "60"
    if first_poll_latency_secs is not None:
        _install_spawn_latency(bin_dir, first_poll_latency_secs, until_first_poll_in=trace_path)

    with pytest.raises(subprocess.TimeoutExpired) as exc_info:
        _run_sweep_while_progressing(
            bin_dir, state_path, fleet_dir, trace_path, "--drain", env=env,
            stall_timeout=_STALL_PIN_TIMEOUT_SECS,
            stall_clock=functools.partial(_OwnTimeSinceFirstPoll, trace_path=trace_path),
        )

    polls = read_drain_poll_trace(trace_path)
    calls = [
        [arg for arg in call if arg != "--user"] for call in _load_state(state_path)["calls"]
    ]
    assert exc_info.value.timeout == _STALL_PIN_TIMEOUT_SECS
    assert polls, (
        "the stall fired before the gate's first poll: the sweep spent over "
        f"{_PRE_POLL_OWN_TIME_BUDGET_SECS}s of its own time without reaching it, so this "
        "run never reached the repolling it pins"
    )
    assert all(p == ("verifying", UNIT_R) for p in polls), polls
    assert not [call for call in calls if call[:1] == ["restart"]], calls


def test_a_sweep_that_only_repolls_the_same_verdict_is_reported_as_stalled(tmp_path):
    _assert_a_repolling_sweep_is_reported_as_stalled(tmp_path)


def test_a_repolling_sweep_is_reported_as_stalled_however_long_its_first_poll_takes(tmp_path):
    _assert_a_repolling_sweep_is_reported_as_stalled(
        tmp_path, first_poll_latency_secs=_STALL_PIN_TIMEOUT_SECS + 1,
    )


def _assert_each_units_cap_counts_from_its_own_request(
    tmp_path, *, spawn_latency_secs=None,
) -> tuple[float, int]:
    """Returns how long the sweep itself ran, in seconds, and how many PATH-resolved
    python3 starts it made (fake systemctl calls plus drain_check.py polls), the
    starts _install_spawn_latency delays."""
    cap_secs = 3
    polls_per_cap = math.ceil(cap_secs / _DRAIN_POLL_INTERVAL_SECS) + 1
    bin_dir, state_path, fleet_dir, trace_path, env = _three_unit_drain_sweep(
        tmp_path,
        {
            UNIT_R: _hb_drain([_verifying_entry(deadline_in=_WALL_CLOCK_HORIZON_SECS)]),
            UNIT_S: _hb_drain([_verifying_entry(deadline_in=_WALL_CLOCK_HORIZON_SECS)]),
            UNIT_SELF: _hb_drain([]),
        },
    )
    _put_sweep_on_virtual_clock(bin_dir, tmp_path, env)
    if spawn_latency_secs is not None:
        _install_spawn_latency(bin_dir, spawn_latency_secs)
    env["ORCH_DRAIN_VERIFY_MAX_WAIT_SECS"] = str(cap_secs)

    started = time.monotonic()
    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path, "--drain", env=env,
    )
    sweep_secs = time.monotonic() - started

    polls = read_drain_poll_trace(trace_path)
    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    for unit in (UNIT_R, UNIT_S):
        assert (
            f"force-restarting {unit}: drain verify-wait cap of {cap_secs}s exceeded"
            in result.stdout
        ), context
    assert polls == (
        [("verifying", UNIT_R)] * polls_per_cap
        + [("verifying", UNIT_S)] * polls_per_cap
        + [("idle", UNIT_SELF)]
    ), (
        f"each unit must be polled once per {_DRAIN_POLL_INTERVAL_SECS}s virtual poll interval "
        f"of its own {cap_secs}s cap and once more when that cap is spent: fewer polls for "
        f"{UNIT_S} mean its cap's clock was already running before its request. {context}"
    )
    assert "sweep-wide drain verify-wait ceiling" not in result.stdout, (
        f"the per-unit cap, not the sweep-wide ceiling, must restart the units. {context}"
    )
    return sweep_secs, len(_load_state(state_path)["calls"]) + len(polls)


def test_each_units_verify_wait_cap_counts_from_its_own_request(tmp_path):
    """Two units whose verifies never end: each is force-restarted by the cap,
    and the second gets the cap's full wait from ITS request rather than
    whatever is left of a sweep-wide clock the first unit already used up.
    Runs on the script's virtual clock (script_virtual_clock), so each poll is one
    second of the cap."""
    _assert_each_units_cap_counts_from_its_own_request(tmp_path)


# Delays every interpreter start so their sleeps alone outlast a whole-run bound the size of
# _SWEEP_STALL_TIMEOUT_SECS, while one unit's polls across its cap, the longest stretch without progress, stay inside it.
_STARVED_CAP_SPAWN_LATENCY_SECS = 2


@pytest.mark.timing(
    reason=(
        "interpreter-start latency is under test: a starved but progressing sweep must "
        "reach the same ledger and must not trip the stall bound"
    ),
)
def test_the_per_unit_verify_wait_cap_holds_when_every_interpreter_start_is_starved(tmp_path):
    """The offline-lane red of task 12613 (pass 20261203T122250-d41eba) made
    deterministic: each unit's cap must not depend on how long interpreter starts take."""
    sweep_secs, starts = _assert_each_units_cap_counts_from_its_own_request(
        tmp_path, spawn_latency_secs=_STARVED_CAP_SPAWN_LATENCY_SECS,
    )
    assert sweep_secs >= starts * _STARVED_CAP_SPAWN_LATENCY_SECS, (
        f"the sweep made {starts} interpreter starts (fake systemctl calls plus drain_check.py "
        f"polls) in {sweep_secs:.2f}s, under {_STARVED_CAP_SPAWN_LATENCY_SECS}s each: the "
        "latency shim did not delay them, so this test is not starved and proves nothing"
    )
    assert starts * _STARVED_CAP_SPAWN_LATENCY_SECS > _SWEEP_STALL_TIMEOUT_SECS, (
        f"{starts} starved interpreter starts sleep only "
        f"{starts * _STARVED_CAP_SPAWN_LATENCY_SECS}s in all, inside the "
        f"{_SWEEP_STALL_TIMEOUT_SECS}s stall bound, so a whole-run bound of that size "
        "would not have killed this sweep either and this guard proves nothing; raise "
        "_STARVED_CAP_SPAWN_LATENCY_SECS"
    )


def test_the_orchestrator_honours_the_request_this_script_writes(tmp_path):
    """Cross-tier pin: the writer here and orchestrator.fleet_drain's reader
    cannot import each other, so this is where a drift between them goes red.
    The request the sweep wrote must read as well-formed, at the path the
    reader derives, and be honoured by the incarnation it names."""
    from orchestrator.fleet_drain import (
        DrainIdentity,
        DrainRequest,
        drain_request_path,
        evaluate_drain_request,
        read_drain_request,
    )

    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R],
        units={UNIT_R: {"scenario": "fresh", "InvocationID": _INVOCATION_R}},
    )
    _install_fixed_epoch(bin_dir, _REQUESTED_TS)
    _write_heartbeat(fleet_dir, UNIT_R, **_HB_IDLE)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain", env={"RESTART_VERIFY_TIMEOUT": "5"},
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    [(_, held)] = _drain_observations(_load_state(state_path))
    [(name, body)] = held.items()
    assert name == drain_request_path(fleet_dir, UNIT_R).name
    copy = tmp_path / name
    copy.write_text(json.dumps(body), encoding="utf-8")
    read = read_drain_request(copy)
    assert isinstance(read, DrainRequest), read
    verdict = evaluate_drain_request(
        read,
        DrainIdentity(unit=UNIT_R, invocation_id=_INVOCATION_R, max_age_secs=14400.0),
        now=_REQUESTED_TS + 1,
        pid_alive=lambda pid: True,
    )
    assert verdict is not None and verdict.honoured, verdict


def test_an_empty_invocation_id_still_writes_a_request(tmp_path):
    """The unit then refuses it (invocation_mismatch) and falls back to the
    merge-idle gate, visibly -- rather than the sweep silently skipping it."""
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R],
        units={UNIT_R: {"scenario": "fresh", "InvocationID": ""}},
    )
    _install_fixed_epoch(bin_dir, _REQUESTED_TS)
    _write_heartbeat(fleet_dir, UNIT_R, **_HB_IDLE)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain", env={"RESTART_VERIFY_TIMEOUT": "5"},
    )

    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    [(_, held)] = _drain_observations(_load_state(state_path))
    assert held[f"{UNIT_R}.drain.json"]["invocation_id"] == ""


def test_a_verifying_unit_is_awaited_without_the_busy_grace_until_it_drains(tmp_path):
    """verifying withholds the restart until the heartbeat flips to idle.

    ORCH_RESTART_FORCE_FIRE_AFTER_SECS=0 is the proof the busy grace does not
    apply here: on a `busy` verdict that knob force-fires at once.
    """
    result, state, polls = _run_busy_unit_through(
        tmp_path,
        [_Rewrite(after="verifying", to=_hb_drain([]), polls=2)],
        stall_timeout=_SWEEP_STALL_TIMEOUT_SECS,
        initial=_hb_drain([_verifying_entry(deadline_in=3600)]),
        fixed_epoch=_REQUESTED_TS,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS="0",
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert polls[:2] == [("verifying", UNIT_R)] * 2, context
    assert polls == [("verifying", UNIT_R)] * (len(polls) - 1) + [("idle", UNIT_R)], context
    assert result.stdout.count(f"awaiting in-flight merge verify on {UNIT_R}") == 1, context
    assert f"resuming restart of {UNIT_R}: drained" in result.stdout, context
    assert "deferring" not in result.stdout and "force-restarting" not in result.stdout, context
    assert ["--user", "restart", UNIT_R] in state["calls"], context


def test_an_overdue_unit_is_force_restarted_at_once(tmp_path):
    result, state, polls = _run_busy_unit_through(
        tmp_path, [], stall_timeout=_SWEEP_STALL_TIMEOUT_SECS,
        initial=_hb_drain([_verifying_entry(deadline_in=-10)]),
        fixed_epoch=_REQUESTED_TS,
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert polls == [("overdue", UNIT_R)], context
    assert (
        f"force-restarting {UNIT_R}: in-flight merge verify past its own timeout"
        in result.stdout
    ), context
    assert ["--user", "restart", UNIT_R] in state["calls"], context


def test_a_refused_request_falls_back_to_the_merge_idle_gate_and_force_fires(tmp_path):
    result, state, polls = _run_busy_unit_through(
        tmp_path, [], stall_timeout=_SWEEP_STALL_TIMEOUT_SECS,
        initial=_hb_drain([], halted=False, refused="invocation_mismatch"),
        fixed_epoch=_REQUESTED_TS,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS="0",
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert polls == [("refused", UNIT_R), ("busy", UNIT_R)], (
        f"after a refusal the unit is read by merge_idle alone. {context}"
    )
    assert (
        f"drain request not honoured by {UNIT_R}; falling back to the merge-idle gate"
        in result.stdout
    ), context
    assert f"deferring restart of {UNIT_R}: mid-merge" in result.stdout, context
    assert f"force-restarting {UNIT_R}: mid-merge grace of 0s exceeded" in result.stdout, context
    assert ["--user", "restart", UNIT_R] in state["calls"], context


def test_a_refused_but_merge_idle_unit_restarts_without_a_defer(tmp_path):
    """The fallback is to the merge-idle gate itself, not to `busy`: a unit
    that refused the request and is idle by the old measure restarts at once."""
    result, state, polls = _run_busy_unit_through(
        tmp_path, [], stall_timeout=_SWEEP_STALL_TIMEOUT_SECS,
        initial={**_hb_drain([], halted=False, refused="sweep_dead"), "merge_idle": True},
        fixed_epoch=_REQUESTED_TS,
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert polls == [("refused", UNIT_R), ("idle", UNIT_R)], context
    assert "deferring" not in result.stdout, context
    assert ["--user", "restart", UNIT_R] in state["calls"], context


def test_the_verify_wait_cap_force_restarts_a_unit_still_verifying(tmp_path):
    result, state, polls = _run_busy_unit_through(
        tmp_path, [], stall_timeout=30,
        initial=_hb_drain([_verifying_entry(deadline_in=3600)]),
        fixed_epoch=_REQUESTED_TS,
        ORCH_DRAIN_VERIFY_MAX_WAIT_SECS="2",
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert len(polls) >= 1 and all(p == ("verifying", UNIT_R) for p in polls), context
    assert (
        f"force-restarting {UNIT_R}: drain verify-wait cap of 2s exceeded" in result.stdout
    ), context
    assert ["--user", "restart", UNIT_R] in state["calls"], context


def test_a_legacy_heartbeat_under_drain_behaves_exactly_as_before(tmp_path):
    """A unit still on pre-5371 code cannot see the request: the busy gate and
    its force-fire are unchanged, and none of the new lines or verdicts appear."""
    result, state, polls = _run_busy_unit_through(
        tmp_path, [], stall_timeout=_SWEEP_STALL_TIMEOUT_SECS,
        fixed_epoch=_REQUESTED_TS,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS="0",
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    assert polls == [("busy", UNIT_R)], context
    assert f"deferring restart of {UNIT_R}: mid-merge" in result.stdout, context
    assert f"force-restarting {UNIT_R}: mid-merge grace of 0s exceeded" in result.stdout, context
    assert "awaiting" not in result.stdout and "not honoured" not in result.stdout, context
    assert ["--user", "restart", UNIT_R] in state["calls"], context


_CEILING_TRIP_LINE = re.compile(
    r"^sweep-wide drain verify-wait ceiling of (?P<ceiling>\d+)s spent after "
    r"(?P<elapsed>\d+)s, at (?P<unit>\S+); this and later units are "
    r"force-restarted at their first acknowledged poll$",
    re.MULTILINE,
)


def _ceiling_trips(stdout):
    return [m.groupdict() for m in _CEILING_TRIP_LINE.finditer(stdout)]


def _put_sweep_on_virtual_clock(bin_dir, tmp_path, env) -> VirtualClock:
    """Puts every deadline the script reads through monotonic_secs on a virtual
    clock, and drain_check.py's wall-clock freshness window an hour out. A caller
    seeding a verifying entry passes deadline_in=_WALL_CLOCK_HORIZON_SECS."""
    clock = install_virtual_clock(bin_dir, tmp_path / "virtual-clock")
    env.update(clock.env)
    env["ORCH_DRAIN_FRESH_WINDOW_SECS"] = str(_WALL_CLOCK_HORIZON_SECS)
    return clock


def test_the_sweep_wide_ceiling_counts_from_sweep_start_and_force_restarts_the_rest(tmp_path):
    """Task 7297: one ceiling, counted from sweep start, bounds verify-awaiting
    across the whole sweep so it ends inside the fleet lease. UNIT_R spends
    most of it; the ceiling trips while UNIT_S is verifying -- long before
    UNIT_S's own cap, and after fewer polls than a clock restarted at UNIT_S
    would allow; UNIT_SELF still gets its request and is restarted at its first
    acknowledged poll instead of awaited.

    Runs on the script's virtual clock (script_virtual_clock): the gate's
    deadlines advance only through its own poll sleeps, and UNIT_R's drained
    heartbeat lands inside the sleep that reaches its second, so each poll is
    exactly one second of the ceiling. drain_check.py still classifies on the
    wall clock, so the heartbeats' freshness window and their verifies' own
    deadlines are put an hour out, where no run's wall-clock length can change
    a verdict."""
    ceiling_secs = 8
    unit_r_polls = ceiling_secs * 5 // 8
    bin_dir, state_path, fleet_dir, trace_path, env = _three_unit_drain_sweep(
        tmp_path,
        {
            unit: _hb_drain([_verifying_entry(deadline_in=_WALL_CLOCK_HORIZON_SECS)])
            for unit in (UNIT_R, UNIT_S, UNIT_SELF)
        },
    )
    clock = _put_sweep_on_virtual_clock(bin_dir, tmp_path, env)
    staged_dir = tmp_path / "staged"
    _write_heartbeat(staged_dir, UNIT_R, **_hb_drain([]))
    clock.replace_at(unit_r_polls, staged_dir / f"{UNIT_R}.json", fleet_dir / f"{UNIT_R}.json")
    env["ORCH_DRAIN_VERIFY_MAX_WAIT_SECS"] = "600"
    env["ORCH_DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS"] = str(ceiling_secs)

    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path, "--drain", env=env,
    )

    polls = read_drain_poll_trace(trace_path)
    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    out = result.stdout
    assert polls == (
        [("verifying", UNIT_R)] * unit_r_polls
        + [("idle", UNIT_R)]
        + [("verifying", UNIT_S)] * (ceiling_secs - unit_r_polls + 1)
        + [("verifying", UNIT_SELF)]
    ), (
        f"{UNIT_R} spent {unit_r_polls}s of the {ceiling_secs}s ceiling, so "
        f"{UNIT_S} may be polled only for what is left of it: more polls mean "
        f"the ceiling's clock restarted at {UNIT_S}. {context}"
    )
    assert _ceiling_trips(out) == [
        {"ceiling": str(ceiling_secs), "elapsed": str(ceiling_secs), "unit": UNIT_S},
    ], f"the ceiling must be announced exactly once, at {UNIT_S}, the poll it is spent. {context}"
    assert f"force-restarting {UNIT_S}: sweep-wide drain verify-wait ceiling spent" in out, context
    assert f"force-restarting {UNIT_SELF}: sweep-wide drain verify-wait ceiling spent" in out, context
    assert f"resuming restart of {UNIT_R}: drained" in out, context
    assert "drain verify-wait cap of" not in out, (
        f"no unit may reach its own per-unit cap. {context}"
    )
    assert f"awaiting in-flight merge verify on {UNIT_SELF}" not in out, context
    held_at_each_restart = [
        (unit, sorted(held)) for unit, held in _drain_observations(_load_state(state_path))
    ]
    assert held_at_each_restart == [
        (unit, [f"{unit}.drain.json"]) for unit in (UNIT_R, UNIT_S, UNIT_SELF)
    ], f"every unit, after the ceiling too, must hold its own request at its restart. {context}"


def _assert_a_ceiling_spent_between_units_is_announced_at_the_next_units_entry(
    tmp_path, *, spawn_latency_secs=None,
) -> tuple[float, int]:
    """Returns how long the sweep itself ran, in seconds, and how many PATH-resolved
    python3 starts it made (fake systemctl calls plus drain_check.py polls), the
    starts _install_spawn_latency delays."""
    ceiling_secs = 2
    busy_grace_secs = ceiling_secs + 2
    bin_dir, state_path, fleet_dir, trace_path, env = _three_unit_drain_sweep(
        tmp_path,
        {
            UNIT_R: {"merge_idle": False, "drain": None, "verifies_in_flight": []},
            UNIT_S: _hb_drain([_verifying_entry(deadline_in=_WALL_CLOCK_HORIZON_SECS)]),
            UNIT_SELF: _hb_drain([]),
        },
    )
    _put_sweep_on_virtual_clock(bin_dir, tmp_path, env)
    if spawn_latency_secs is not None:
        _install_spawn_latency(bin_dir, spawn_latency_secs)
    env["ORCH_DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS"] = str(ceiling_secs)
    env["ORCH_RESTART_FORCE_FIRE_AFTER_SECS"] = str(busy_grace_secs)

    started = time.monotonic()
    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path, "--drain", env=env,
    )
    sweep_secs = time.monotonic() - started

    polls = read_drain_poll_trace(trace_path)
    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    out = result.stdout
    assert polls == (
        [("busy", UNIT_R)] * (busy_grace_secs + 1) + [("verifying", UNIT_S), ("idle", UNIT_SELF)]
    ), (
        f"{UNIT_R} must be polled once per second of its {busy_grace_secs}s busy grace and "
        f"once more when it is spent: the {ceiling_secs}s ceiling expires inside that grace "
        f"without cutting it short. {context}"
    )
    assert f"force-restarting {UNIT_R}: mid-merge grace of {busy_grace_secs}s exceeded" in out, context
    assert _ceiling_trips(out) == [
        {"ceiling": str(ceiling_secs), "elapsed": str(busy_grace_secs), "unit": UNIT_S},
    ], (
        f"the ceiling must be announced once, on {UNIT_S}'s entry, when {UNIT_R}'s "
        f"{busy_grace_secs}s busy grace has run out. {context}"
    )
    trip_at = out.index("sweep-wide drain verify-wait ceiling of")
    assert out.index(f"Restarting {UNIT_R}") < trip_at < out.index(
        f"requested a merge-admission drain on {UNIT_S}"
    ), context
    assert f"force-restarting {UNIT_S}: sweep-wide drain verify-wait ceiling spent" in out, context
    assert f"awaiting in-flight merge verify on {UNIT_S}" not in out, context
    state = _load_state(state_path)
    held_at_each_restart = [
        (unit, sorted(held)) for unit, held in _drain_observations(state)
    ]
    assert held_at_each_restart == [
        (unit, [f"{unit}.drain.json"]) for unit in (UNIT_R, UNIT_S, UNIT_SELF)
    ], context
    return sweep_secs, len(state["calls"]) + len(polls)


def test_a_ceiling_spent_between_units_is_announced_at_the_next_units_entry(tmp_path):
    """The ceiling can expire while no verify is awaited: here during UNIT_R's
    busy defer (an unacknowledged request, whose busy grace the ceiling
    does not cut). UNIT_S then announces it on entry, still gets its request,
    and is force-restarted at its first acknowledged poll.

    Runs on the script's virtual clock (script_virtual_clock): the gate's
    deadlines advance only through its own poll sleeps, so each poll is exactly
    one second of the busy grace and of the ceiling. drain_check.py's wall-clock
    inputs, heartbeat freshness and UNIT_S's verify deadline, are put an hour out."""
    _assert_a_ceiling_spent_between_units_is_announced_at_the_next_units_entry(tmp_path)


@pytest.mark.timing(
    reason=(
        "interpreter-start latency is under test: a starved but progressing sweep must "
        "reach the same ledger and must not trip the stall bound"
    ),
)
def test_a_ceiling_spent_between_units_is_announced_when_every_interpreter_start_is_starved(
    tmp_path,
):
    """The offline-lane red of task 12611 (pass 20261203T122250-d41eba) made
    deterministic: the ledger must not depend on how long interpreter starts take."""
    sweep_secs, starts = _assert_a_ceiling_spent_between_units_is_announced_at_the_next_units_entry(
        tmp_path, spawn_latency_secs=_STARVED_SPAWN_LATENCY_SECS,
    )
    assert sweep_secs >= starts * _STARVED_SPAWN_LATENCY_SECS, (
        f"the sweep made {starts} interpreter starts (fake systemctl calls plus drain_check.py "
        f"polls) in {sweep_secs:.2f}s, under {_STARVED_SPAWN_LATENCY_SECS}s each: the latency "
        "shim did not delay them, so this test is not starved and proves nothing"
    )


def _restart_calls(state_path):
    return [
        call for call in _load_state(state_path)["calls"]
        if [arg for arg in call if arg != "--user"][:1] == ["restart"]
    ]


def _assert_the_script_named_the_clock(stderr, clock_path, context):
    """A line of the script's own naming the clock, not bash's diagnostic for
    a redirection from a missing file, which names it too."""
    own_lines = [
        line for line in stderr.splitlines()
        if str(clock_path) in line and "No such file" not in line
    ]
    assert own_lines, f"the script must itself name the clock it refused. {context}"


def _install_clock_that_breaks_at_the_first_sleep(bin_dir, clock_path):
    """A clock reading 100, and a `sleep` that returns at once having made the
    clock unreadable, so the sweep's first wait finds its clock gone."""
    clock_path.write_text("100\n")
    shim = bin_dir / "sleep"
    shim.write_text(f"#!/bin/sh\nprintf 'garbage\\n' > {shlex.quote(str(clock_path))}\n")
    shim.chmod(0o755)


@pytest.mark.parametrize(
    "reading",
    [None, "", "abc\n", ".5 1\n", "08 1\n"],
    ids=["missing", "empty", "non-numeric", "fractional-only", "leading-zero"],
)
def test_an_unreadable_monotonic_clock_aborts_the_sweep_before_any_restart(tmp_path, reading):
    """Every deadline is measured on the clock ORCH_RESTART_MONOTONIC_CLOCK
    names, so one whose first field is not a decimal count of whole seconds
    stops the sweep loudly before it restarts anything, and the EXIT trap
    still releases the lease. A leading zero counts as unreadable: bash
    arithmetic would read it as octal."""
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    clock_path = tmp_path / "monotonic-clock"
    if reading is not None:
        clock_path.write_text(reading)
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, **_HB_IDLE)

    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path,
        env={
            "ORCH_RESTART_MONOTONIC_CLOCK": str(clock_path),
            "ORCH_FLEET_LEASE": str(lease_path),
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
            "RESTART_VERIFY_TIMEOUT": "5",
        },
    )

    context = f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode != 0, context
    _assert_the_script_named_the_clock(result.stderr, clock_path, context)
    assert _restart_calls(state_path) == [], context
    assert not lease_path.exists(), context


def test_a_clock_that_goes_unreadable_while_a_restart_is_verified_ends_the_sweep(tmp_path):
    """A unit that never comes up fresh is re-probed until its verify deadline,
    so a clock that stops reading mid-verify must end that wait, not leave it
    with no deadline at all."""
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    clock_path = tmp_path / "monotonic-clock"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "stale"}},
    )
    _install_clock_that_breaks_at_the_first_sleep(bin_dir, clock_path)

    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path,
        env={
            "ORCH_RESTART_MONOTONIC_CLOCK": str(clock_path),
            "ORCH_FLEET_LEASE": str(lease_path),
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
            "RESTART_VERIFY_TIMEOUT": "5",
        },
    )

    context = f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode != 0, context
    _assert_the_script_named_the_clock(result.stderr, clock_path, context)
    assert [call[-1] for call in _restart_calls(state_path)] == [UNIT_R], context
    assert not lease_path.exists(), context


def _heartbeat_awaited_as(verdict):
    """Built when the test runs: a verify entry's deadline is absolute, so one
    built at collection reads overdue in a session longer than its window."""
    if verdict == "busy":
        return _HB_BUSY
    return _hb_drain([_verifying_entry(deadline_in=3600)])


@pytest.mark.parametrize("verdict", ["busy", "verifying"], ids=["busy", "verifying"])
def test_a_clock_that_goes_unreadable_mid_drain_wait_ends_the_sweep_before_the_restart(
    tmp_path, verdict,
):
    """The busy grace, the per-unit verify cap and the sweep-wide ceiling are
    all measured on the clock, so a clock that stops reading while a unit is
    awaited must end the sweep at the next poll, before that unit is
    restarted, rather than leave the wait with no deadline."""
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    trace_path = tmp_path / "drain-poll-trace.tsv"
    clock_path = tmp_path / "monotonic-clock"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "fresh"}},
    )
    _install_fixed_epoch(bin_dir, _REQUESTED_TS)
    _install_clock_that_breaks_at_the_first_sleep(bin_dir, clock_path)
    _write_heartbeat(fleet_dir, UNIT_R, **_heartbeat_awaited_as(verdict))

    result = _run_sweep_while_progressing(
        bin_dir, state_path, fleet_dir, trace_path, "--drain",
        env={
            "ORCH_RESTART_MONOTONIC_CLOCK": str(clock_path),
            "ORCH_FLEET_LEASE": str(lease_path),
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
            "RESTART_VERIFY_TIMEOUT": "5",
        },
    )

    polls = read_drain_poll_trace(trace_path)
    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode != 0, context
    assert polls == [(verdict, UNIT_R)] * 2, (
        f"the sweep must end at the first poll after the clock broke. {context}"
    )
    _assert_the_script_named_the_clock(result.stderr, clock_path, context)
    assert _restart_calls(state_path) == [], context
    assert not lease_path.exists(), context
    assert not list(fleet_dir.glob("*.drain.json")), context


def test_a_failed_restart_still_removes_that_units_request(tmp_path):
    fleet_dir = tmp_path / "fleet"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R], units={UNIT_R: {"scenario": "stale"}},
    )
    _write_heartbeat(fleet_dir, UNIT_R, **_HB_IDLE)

    result = _run_script(
        bin_dir, state_path, fleet_dir, "--drain",
        env={"RESTART_VERIFY_TIMEOUT": "1", "RESTART_VERIFY_GRACE_SECS": "1"},
    )

    assert result.returncode == 1, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert not list(fleet_dir.glob("*.drain.json")), (
        f"removal follows restart_and_verify whether or not it verified; "
        f"stdout={result.stdout!r}"
    )


def test_sigterm_mid_sweep_removes_its_own_requests_and_leaves_another_sweeps(tmp_path):
    """The EXIT trap removes every request carrying this sweep's pid, and none
    carrying another's -- the same guard lease_release applies to the lease.

    The foreign request names UNIT_S, a unit this sweep has not reached yet
    when it is signalled: it never wrote a request of its own there (task
    7297), so the other sweep's must survive untouched."""
    fleet_dir = tmp_path / "fleet"
    lease_path = tmp_path / "lease.json"
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, running_units=[UNIT_R, UNIT_S],
        units={UNIT_R: {"scenario": "fresh"}, UNIT_S: {"scenario": "fresh"}},
    )
    _install_fixed_epoch(bin_dir, _REQUESTED_TS)
    # Parked on a verify that never ends, so there is a sweep to signal.
    _write_heartbeat(fleet_dir, UNIT_R, **_hb_drain([_verifying_entry(deadline_in=3600)]))
    foreign = fleet_dir / f"{UNIT_S}.drain.json"
    foreign_body = {
        "unit": UNIT_S, "invocation_id": _INVOCATION_S,
        "sweep_pid": 1, "requested_ts": _REQUESTED_TS,
    }
    foreign.write_text(json.dumps(foreign_body))
    own = fleet_dir / f"{UNIT_R}.drain.json"
    trace_path = tmp_path / "drain-poll-trace.tsv"

    with _sweep_in_background(
        bin_dir, state_path, fleet_dir, lease_path, "--drain",
        env={
            "SELF_UNIT": UNIT_S,
            "RESTART_VERIFY_TIMEOUT": "5",
            "ORCH_DRAIN_POLL_INTERVAL_SECS": "1",
            "ORCH_DRAIN_POLL_TRACE_FILE": str(trace_path),
        },
    ) as (proc, pgid):
        _await_gate_poll(proc, trace_path, ("verifying", UNIT_R))
        os.killpg(pgid, signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=30)

    assert not own.exists(), (
        f"a SIGTERMed sweep must remove its own request. stdout={stdout!r} stderr={stderr!r}"
    )
    assert json.loads(foreign.read_text()) == foreign_body, (
        "another sweep's request (a different sweep_pid) must be left alone"
    )
    assert f"{foreign.name} in place" in stderr, stderr


def test_a_unit_that_acknowledges_the_request_mid_defer_moves_from_busy_to_verifying_to_idle(
    tmp_path,
):
    """An unacknowledged request reads busy (the unit has not yet halted
    admission), which defers; the later verdicts are announced once each, as
    the verdict changes, and the busy grace stops applying once verifying."""
    stall_timeout = _SWEEP_STALL_TIMEOUT_SECS
    result, state, polls = _run_busy_unit_through(
        tmp_path,
        [
            _Rewrite(after="busy", to=_hb_drain([_verifying_entry(deadline_in=3600)])),
            _Rewrite(after="verifying", to=_hb_drain([])),
        ],
        stall_timeout=stall_timeout,
        initial={"merge_idle": False, "drain": None, "verifies_in_flight": []},
        fixed_epoch=_REQUESTED_TS,
        ORCH_RESTART_FORCE_FIRE_AFTER_SECS=str(wait_proof_grace_secs(stall_timeout)),
    )

    context = f"ledger={polls!r} stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.returncode == 0, context
    verdicts = [verdict for verdict, _ in polls]
    assert verdicts[0] == "busy" and verdicts[-1] == "idle" and "verifying" in verdicts, context
    assert verdicts == sorted(verdicts, key=["busy", "verifying", "idle"].index), (
        f"verdicts must only advance busy -> verifying -> idle. {context}"
    )
    out = result.stdout
    assert out.count("deferring restart of") == 1, context
    assert out.count("awaiting in-flight merge verify on") == 1, context
    assert out.count("resuming restart of") == 1, context
    assert out.index("deferring") < out.index("awaiting") < out.index("resuming"), context
    assert ["--user", "restart", UNIT_R] in state["calls"], context
