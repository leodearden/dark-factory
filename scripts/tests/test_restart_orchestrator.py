"""Tests for restart-orchestrator.sh — drives the script via subprocess
against a fake `systemctl` shimmed onto PATH.

The fake `systemctl` is a small Python script written into a temp `bin/`
dir (prepended to PATH) at test time; it records every invocation (minus
the constant `--user` flag) into a JSON state file and answers `show`
from that same file, so the real script never touches a real systemd. The
fake answers for a SYNTHETIC unit that the fixture itself supplies to the
script via ORCH_RESTART_UNIT, so no real unit name is ever put in front of
whatever `systemctl` resolves to.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

# Importable because scripts/tests/conftest.py appends REPO_ROOT to sys.path.
# Functions only -- importing one of that module's FIXTURES into a test module
# would bind a module-scoped copy that shadows the conftest's session-scoped one.
from df_pytest_isolation import assert_synthetic_units, synthetic_unit

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = Path(__file__).parent.parent / "restart-orchestrator.sh"
# SYNTHETIC (task 3950), replacing the real `orchestrator-dark-factory.service`
# this used to be. Task 3799 audited this fake-systemctl family and left this
# harness alone because the name flowed SCRIPT -> fake -> assertion: the
# script's SERVICE constant hardcoded the real unit, so a synthetic name here
# would only have made the assertions fail while closing nothing. Task 3950
# made that constant env-overridable (ORCH_RESTART_UNIT), inverting the flow to
# FIXTURE -> script -> fake -> assertion, which is what lets `_run_script` hand
# the PATH-shimmed fake an inert name. The stem names what the fixture stands
# in for, so every assertion below still reads as being about the dark-factory
# orchestrator.
#
# THE PRODUCTION-DEFAULT CONTRACT THIS CONSTANT USED TO CARRY now lives in
# tests/scripts/test_orchestrator_watchdog.py::test_restart_orchestrator_unit_default_matches_across_tiers
# -- go there to find what pins the REAL unit name. Nothing in this file
# asserts it any more, by design.
UNIT = synthetic_unit("dark-factory")

FAKE_SYSTEMCTL_SRC = '''#!/usr/bin/env python3
"""Fake `systemctl` for testing restart-orchestrator.sh.

Records every invocation (minus `--user`) into a JSON state file at
$FAKE_SYSTEMCTL_STATE and answers `show`/`restart` from that file's
fields. When state["scenario"] == "fresh", a `restart` call bumps
MainPID/ActiveState/ActiveEnterTimestampMonotonic to simulate the
service coming back up. When state["scenario"] == "bumped_but_failed",
a `restart` call bumps MainPID/ActiveEnterTimestampMonotonic (as if a
new process started) but reports ActiveState="failed" -- simulating a
unit that respawned into a crash loop rather than a clean start. Any
other scenario leaves the fields unchanged (simulating a stale/failed
restart).
"""
import json
import os
import sys

STATE_PATH = os.environ["FAKE_SYSTEMCTL_STATE"]


def _load():
    with open(STATE_PATH) as f:
        return json.load(f)


def _save(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f)


def main(argv):
    args = [a for a in argv[1:] if a != "--user"]
    if not args:
        return 1
    verb, rest = args[0], args[1:]

    fields = None
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "-p":
            fields = rest[i + 1]
            i += 2
        elif tok.startswith("--property="):
            fields = tok.split("=", 1)[1]
            i += 1
        else:
            i += 1  # unit name or unrecognized flag -- not needed by the fake

    state = _load()
    state.setdefault("calls", []).append(argv[1:])

    if verb == "restart":
        scenario = state.get("scenario")
        if scenario == "fresh":
            state["MainPID"] = state.get("MainPID", 1000) + 1
            state["ActiveState"] = "active"
            state["ActiveEnterTimestampMonotonic"] = (
                state.get("ActiveEnterTimestampMonotonic", 0) + 5_000_000
            )
            state["ActiveEnterTimestamp"] = "restarted"
        elif scenario == "bumped_but_failed":
            state["MainPID"] = state.get("MainPID", 1000) + 1
            state["ActiveState"] = "failed"
            state["ActiveEnterTimestampMonotonic"] = (
                state.get("ActiveEnterTimestampMonotonic", 0) + 5_000_000
            )
            state["ActiveEnterTimestamp"] = "restarted"
        _save(state)
        return 0

    if verb == "show":
        current = {
            "MainPID": str(state.get("MainPID", 0)),
            "ActiveState": state.get("ActiveState", "active"),
            "ActiveEnterTimestamp": state.get("ActiveEnterTimestamp", "baseline"),
            "ActiveEnterTimestampMonotonic": str(state.get("ActiveEnterTimestampMonotonic", 0)),
        }
        keys = fields.split(",") if fields else list(current.keys())
        for k in keys:
            print(f"{k}={current.get(k, '')}")
        _save(state)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_systemctl(tmp_path, *, scenario="stale", main_pid=1234):
    """Write a fake `systemctl` into <tmp_path>/bin/ + its backing state file.

    scenario="fresh" makes a `restart` call bump MainPID/ActiveState/
    ActiveEnterTimestampMonotonic (simulating a successful restart);
    scenario="stale" (default) leaves them unchanged (simulating a
    failed/no-op restart).

    Returns (bin_dir, state_path).
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "systemctl"
    fake.write_text(FAKE_SYSTEMCTL_SRC)
    fake.chmod(0o755)

    state_path = tmp_path / "systemctl_state.json"
    state_path.write_text(json.dumps({
        "MainPID": main_pid,
        "ActiveState": "active",
        "ActiveEnterTimestamp": "baseline",
        "ActiveEnterTimestampMonotonic": 1_000_000,
        "scenario": scenario,
        "calls": [],
    }))
    return bin_dir, state_path


def _run_script(bin_dir, state_path, *extra_args, env=None, unit=UNIT):
    """Run restart-orchestrator.sh with the fake systemctl on PATH.

    THE PATH-SHIMMING SEAM for this harness, and so where the synthetic-unit
    guard lives (rather than in `_make_fake_systemctl`, as in the other three
    members of this family): the fake discards the unit token, so the name
    never reaches the factory -- it reaches the real bash subprocess through
    ORCH_RESTART_UNIT, set here.

    TWO CHECKS, NOT ONE, because there are two routes to the variable and they
    guard different properties. The pre-flight check on `unit` runs before the
    env dict exists, so a rejected keyword call shims nothing and spawns
    nothing. But `env=` merges LAST (deliberately -- see below), so a caller
    passing env={"ORCH_RESTART_UNIT": ...} bypasses the keyword entirely; the
    second check reads the EFFECTIVE value out of `full_env` immediately before
    the spawn, which is the only place both routes have converged. Checking
    only the keyword would ship the guard and a documented way around it.
    """
    # FIRST, before the env is built or PATH is shimmed, so a rejected call
    # shims nothing.
    assert_synthetic_units(
        [unit], where="scripts/tests/test_restart_orchestrator.py::_run_script"
    )
    full_env = dict(os.environ)
    full_env["PATH"] = f"{bin_dir}{os.pathsep}{full_env['PATH']}"
    full_env["FAKE_SYSTEMCTL_STATE"] = str(state_path)
    full_env["ORCH_RESTART_UNIT"] = unit
    # `env=` LAST so a per-test override still wins -- the convention every
    # spawner in this family follows.
    if env:
        full_env.update(env)
    # SECOND, on the EFFECTIVE value: `env=` can overwrite ORCH_RESTART_UNIT
    # after the pre-flight check, and only this one sits between every route
    # and the subprocess.
    assert_synthetic_units(
        [full_env["ORCH_RESTART_UNIT"]],
        where=(
            "scripts/tests/test_restart_orchestrator.py::_run_script "
            "(effective ORCH_RESTART_UNIT, after the env= merge)"
        ),
    )
    return subprocess.run(
        ["bash", str(SCRIPT), *extra_args],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _load_state(state_path):
    return json.loads(state_path.read_text())


# ---------------------------------------------------------------------------
# step-1: RED -- script must invoke `systemctl --user restart <unit>`
# ---------------------------------------------------------------------------

def test_invokes_systemctl_restart_on_correct_unit(tmp_path):
    """The script must call `systemctl --user restart <its target unit>`.

    That target is now the synthetic `UNIT` the fixture supplied via
    ORCH_RESTART_UNIT, so this pins the script's restart WIRING, not the
    production unit name -- for the latter see
    tests/scripts/test_orchestrator_watchdog.py::test_restart_orchestrator_unit_default_matches_across_tiers.
    """
    bin_dir, state_path = _make_fake_systemctl(tmp_path)

    _run_script(bin_dir, state_path, env={"RESTART_VERIFY_TIMEOUT": "1"})

    state = _load_state(state_path)
    assert ["--user", "restart", UNIT] in state["calls"], (
        f"Expected a `systemctl --user restart {UNIT}` call; "
        f"got calls={state['calls']!r}"
    )


# ---------------------------------------------------------------------------
# Fixture-unit-name containment (task 3799, extended to this harness by 3950).
#
# The mirrors of this test live in scripts/tests/test_restart_all_orchestrators.py
# as test_fake_systemctl_rejects_a_real_unit_name and in
# tests/scripts/test_orchestrator_watchdog.py as
# test_boundary_fake_systemctl_rejects_a_real_unit_name. Copies rather than a
# shared test because scripts/tests/ and tests/scripts/ cannot import each
# other's test modules, so each root must prove its OWN seam validates. What
# they share is the rule itself -- df_pytest_isolation.assert_synthetic_units.
# ---------------------------------------------------------------------------


def test_run_script_rejects_a_real_unit_name(tmp_path):
    """`_run_script` must refuse a genuinely installed unit name.

    THE SEAM IS `_run_script` HERE, NOT THE FAKE FACTORY -- a deliberate
    divergence from the other three harnesses in this family, which check in
    their `_make_fake_systemctl`. This fake is unit-AGNOSTIC by construction:
    it parses argv and discards the unit token outright (see the `# unit name
    or unrecognized flag -- not needed by the fake` branch above), so the name
    never reaches `_make_fake_systemctl` at all. It reaches the real bash
    subprocess through ORCH_RESTART_UNIT, which `_run_script` sets -- in the
    same function that puts the fake's bin_dir on PATH. Checking the factory
    here would guard a value the factory never sees.

    THE HAZARD, verbatim from the family: the fake shadows `systemctl` only
    for as long as its tmpdir sits on PATH. A poll loop that outlives the test
    -- task 3798 measured orphans surviving 27.8 HOURS, well past pytest's
    tmpdir GC -- resolves /usr/bin/systemctl instead and issues a REAL restart
    of whatever unit name it was handed. `orchestrator-dark-factory.service`
    is INSTALLED on this box, so that worst case is a real restart of the live
    orchestrator. One mitigating bound is specific to THIS script: it is
    entirely FOREGROUND -- its verify loop runs in the script's own process,
    with no `&` -- so no poll loop of its own can outlive the test. The guard
    stands anyway; the bound is a property of today's script, not a contract.

    pytest.raises(pytest.fail.Exception) rather than AssertionError --
    pytest.fail raises Failed, a BaseException, deliberately so a fixture's
    own `except Exception` cannot swallow it.
    """
    bin_dir, state_path = _make_fake_systemctl(tmp_path)

    with pytest.raises(pytest.fail.Exception) as excinfo:
        _run_script(bin_dir, state_path, unit="orchestrator-dark-factory.service")
    message = str(excinfo.value)
    assert "orchestrator-dark-factory.service" in message, message
    assert "_run_script" in message, message
    # The no-side-effect property the pre-flight placement exists FOR, asserted
    # rather than merely claimed: were the check ever moved below the spawn,
    # the message assertions above would still pass while the real bash script
    # had already run against a real unit name. `_make_fake_systemctl` seeded
    # `calls` empty, so anything here means a subprocess ran.
    assert _load_state(state_path)["calls"] == [], (
        "a rejected call must spawn nothing -- the guard belongs BEFORE the "
        f"subprocess. got calls={_load_state(state_path)['calls']!r}"
    )


def test_run_script_rejects_a_real_unit_name_via_env(tmp_path):
    """The `env=` route must be guarded too, not just the `unit=` keyword.

    `_run_script` merges `env=` LAST so a per-test override still wins, and
    `test_target_unit_is_env_overridable` below relies on exactly that --
    which makes env={"ORCH_RESTART_UNIT": ...} a SANCTIONED route, not a
    hypothetical one. It bypasses the `unit` keyword entirely, so the
    pre-flight check cannot see it; only the effective-value check, read out
    of `full_env` immediately before the spawn, stands between it and the
    PATH-shimmed fake. Guarding one route and documenting the other would ship
    the hazard this whole family exists to close.

    The shim IS built by the time this fires (the caller constructed it), so
    the property asserted is the spawn-nothing one, not the write-nothing one.
    """
    bin_dir, state_path = _make_fake_systemctl(tmp_path)

    with pytest.raises(pytest.fail.Exception) as excinfo:
        _run_script(
            bin_dir,
            state_path,
            env={"ORCH_RESTART_UNIT": "orchestrator-dark-factory.service"},
        )
    message = str(excinfo.value)
    assert "orchestrator-dark-factory.service" in message, message
    assert "_run_script" in message, message
    # Names the SECOND check specifically, so a reader of the failure knows
    # which of the two seams fired -- and so this test cannot pass by
    # accidentally tripping the pre-flight one.
    assert "effective" in message, message
    assert _load_state(state_path)["calls"] == [], (
        "a rejected call must spawn nothing. got "
        f"calls={_load_state(state_path)['calls']!r}"
    )


# ---------------------------------------------------------------------------
# task 3950: the target unit must be env-overridable
# ---------------------------------------------------------------------------

def test_target_unit_is_env_overridable(tmp_path):
    """`ORCH_RESTART_UNIT` must RETARGET the script, not merely add a call.

    THE HAZARD, in the terms this fake-systemctl family established: the fake
    shadows `systemctl` only for as long as its tmpdir sits on PATH. A unit
    name that outlives that window resolves /usr/bin/systemctl instead and
    issues a REAL restart of whatever unit the script names --
    `orchestrator-dark-factory.service` is INSTALLED on this box, so that
    worst case is a real restart of the live orchestrator. The fixture can
    only hand the script an inert synthetic name if the script's target is
    overridable in the first place, which is what this test pins.

    The override must RETARGET: a script that read the variable but still also
    called the hardcoded default would leave the real unit exposed, so the
    second assertion is as load-bearing as the first.

    A SECOND, DISTINCT synthetic name -- not the module's `UNIT` -- because
    `_run_script` now sets ORCH_RESTART_UNIT to `UNIT` by default. Asserting
    the override with that same value would pass vacuously whether or not the
    script consults the variable at all. A different name proves both that the
    variable is genuinely read AND that a per-call `env=` still beats
    `_run_script`'s own default.
    """
    bin_dir, state_path = _make_fake_systemctl(tmp_path, scenario="fresh")

    override = synthetic_unit("dark-factory-override")
    assert override != UNIT, "the override must differ from the harness default"
    _run_script(
        bin_dir,
        state_path,
        env={"ORCH_RESTART_UNIT": override, "RESTART_VERIFY_TIMEOUT": "5"},
    )

    calls = _load_state(state_path)["calls"]

    # THE RETARGET CONTRACT, ASSERTED AS A PROPERTY rather than as "some named
    # literal is absent". Naming `orchestrator-dark-factory.service` here would
    # rot silently: if the script's production default were ever retargeted at
    # a different unit, a check for the old name would keep passing while a
    # reads-the-var-AND-ALSO-restarts-its-default regression sailed through. It
    # would also read as a substring test while `x in call` is element equality
    # over an argv list, so a unit embedded in a compound token would escape.
    # "the override is the ONLY unit named anywhere" has neither weakness and
    # is the contract the test's name actually claims.
    restarts = [call for call in calls if "restart" in call]
    assert restarts == [["--user", "restart", override]], (
        f"ORCH_RESTART_UNIT must RETARGET the restart at {override!r} and at "
        f"nothing else -- exactly one restart call, naming only the override. "
        f"got restarts={restarts!r} out of calls={calls!r}"
    )
    named_units = {tok for call in calls for tok in call if tok.endswith(".service")}
    assert named_units == {override}, (
        f"every systemctl call (the verify-loop `show` polls included) must "
        f"name the override {override!r} and no other unit; got "
        f"{sorted(named_units)!r} from calls={calls!r}"
    )


# ---------------------------------------------------------------------------
# step-3: RED -- fresh MainPID after restart must be verified and reported
# ---------------------------------------------------------------------------

def test_prints_new_main_pid_on_fresh_restart(tmp_path):
    """A restart that comes back with a fresh MainPID exits 0 and names it."""
    bin_dir, state_path = _make_fake_systemctl(tmp_path, scenario="fresh", main_pid=1234)

    result = _run_script(bin_dir, state_path, env={"RESTART_VERIFY_TIMEOUT": "5"})

    assert result.returncode == 0, (
        f"Expected exit 0 on a fresh restart; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    new_pid = _load_state(state_path)["MainPID"]
    assert new_pid != 1234, "fake systemctl did not bump MainPID -- test setup is broken"
    assert str(new_pid) in result.stdout, (
        f"Expected the new MainPID ({new_pid}) in stdout; got: {result.stdout!r}"
    )


# ---------------------------------------------------------------------------
# step-5: RED -- a restart that never comes back fresh must exit non-zero
# ---------------------------------------------------------------------------

def test_exits_nonzero_when_restart_does_not_bring_back_fresh_pid(tmp_path):
    """A restart that leaves MainPID unchanged (stale/failed) exits non-zero."""
    bin_dir, state_path = _make_fake_systemctl(tmp_path, scenario="stale", main_pid=1234)

    result = _run_script(bin_dir, state_path, env={"RESTART_VERIFY_TIMEOUT": "1"})

    assert result.returncode != 0, (
        f"Expected non-zero exit when the restart never comes back fresh; got 0\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "stale" in (result.stdout + result.stderr).lower(), (
        f"Expected a stale/failed-restart error message; got "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )


# ---------------------------------------------------------------------------
# step-7: RED -- a stray --drain argument must be accepted, not rejected
# ---------------------------------------------------------------------------

def test_drain_flag_is_accepted_and_ignored(tmp_path):
    """`--drain` is accepted-and-ignored; the restart+verify flow still runs."""
    bin_dir, state_path = _make_fake_systemctl(tmp_path, scenario="fresh", main_pid=1234)

    result = _run_script(bin_dir, state_path, "--drain", env={"RESTART_VERIFY_TIMEOUT": "5"})

    assert result.returncode == 0, (
        f"Expected --drain to be accepted (exit 0); got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT] in state["calls"], (
        f"Expected the restart+verify flow to still run with --drain; "
        f"got calls={state['calls']!r}"
    )


# ---------------------------------------------------------------------------
# amendment: unrecognized arguments must be rejected before any systemctl call
# ---------------------------------------------------------------------------

def test_rejects_unknown_argument(tmp_path):
    """An unrecognized argument exits non-zero and the script never proceeds
    to restart -- guards the `*)` branch's `exit 1` against regressions that
    would silently widen the accepted-argument set."""
    bin_dir, state_path = _make_fake_systemctl(tmp_path)

    result = _run_script(bin_dir, state_path, "--bogus", env={"RESTART_VERIFY_TIMEOUT": "1"})

    assert result.returncode != 0, (
        f"Expected non-zero exit on an unrecognized argument; got 0\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    state = _load_state(state_path)
    assert ["--user", "restart", UNIT] not in state["calls"], (
        f"Expected no restart call to be recorded when rejecting an unknown "
        f"argument; got calls={state['calls']!r}"
    )


# ---------------------------------------------------------------------------
# amendment: a fresh PID in a non-active unit state must still fail verify
# ---------------------------------------------------------------------------

def test_exits_nonzero_when_restart_bumps_pid_but_unit_not_active(tmp_path):
    """A restart that bumps MainPID/timestamp but lands in a non-active
    ActiveState (e.g. crash-looped into 'failed') must be treated as a
    failed restart -- guards the ActiveState=='active' conjunct against
    regressions that would key freshness off MainPID/timestamp alone."""
    bin_dir, state_path = _make_fake_systemctl(
        tmp_path, scenario="bumped_but_failed", main_pid=1234
    )

    result = _run_script(bin_dir, state_path, env={"RESTART_VERIFY_TIMEOUT": "1"})

    assert result.returncode != 0, (
        f"Expected non-zero exit when ActiveState is not 'active' even "
        f"though MainPID/timestamp advanced; got 0\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "stale" in (result.stdout + result.stderr).lower(), (
        f"Expected a stale/failed-restart error message; got "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
