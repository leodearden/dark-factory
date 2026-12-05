"""Behavioural coverage for setup-host.sh's `producer | grep -q PAT` probes.

WHY THESE EXIST. `producer | grep -q PAT` reports the PRODUCER's exit status
under `set -o pipefail`, not grep's verdict, so an `if` guarding on it can take
the else branch on output that plainly CONTAINS the pattern. Two ways that
happens, both covered below per site:

  (a) the producer emits the match and then exits non-zero for its own reasons
      (a probe whose status reflects the whole run, not the one line asked
      about) — `pipefail` hands the `if` that non-zero and the match is lost;
  (b) SIGPIPE — `grep -q` exits the instant it matches and closes the read end,
      so a producer still writing dies of signal 13, the pipeline returns 141,
      and the `if` again reads "no match" from a matching reply.

Both are read through the REAL shipped text: each test slices its section out
of scripts/setup-host.sh by code anchors and runs it against PATH stubs, so a
test asserts on what the script DOES, never on how the fix is spelled.

The companion source-level sweep that forbids the construct itself is
test_quiet_grep_sweep.py::test_never_pipes_a_producer_into_grep_q.
"""

from __future__ import annotations

import pytest
from setup_host_sections import (
    run_section,
    slice_section,
    slice_shell_function,
    stub_bin_dir,
    write_stub,
)
from shell_sections import (
    SILENT_FAILURE,
    clean_match,
    dispatch_stub_body,
    match_then_bulk,
    match_then_nonzero,
)

pytestmark = pytest.mark.medium

# --- section 2: the FalkorDB "wait for healthy" loop -----------------------
# Both anchors are CODE (not comment prose), are unique in the file, and
# survive the fix, which matters because the same anchors must slice the
# unfixed text and the fixed text.
_SECTION_2_START = 'scripts/falkordb_aof_gate.py" --compose-file "$COMPOSE_FILE"'
_SECTION_2_END = "\ndone\n"


def _stub_bin(tmp_path):
    """The stub dir `run_section` will reuse, pre-loaded with a no-op `sleep`.

    `stub_bin_dir` is the harness's own accessor for the directory it prepends
    to PATH, so stubs written here land where `run_section` looks without this
    module re-deriving its path. The `sleep` stub is what keeps the
    30-iteration timeout case instant.
    """
    stub_bin = stub_bin_dir(tmp_path)
    write_stub(stub_bin, "sleep", "exit 0\n")
    return stub_bin


def _run_probe(
    tmp_path,
    section_text,
    *,
    stub_name: str,
    stub_body: str,
    env_extra=None,
):
    """Run *section_text* in a tmp tree, with one scripted PATH stub.

    One scaffold for every probe site: build the stub dir, write the site's
    stub, hand `run_section` a tmp repo root. Sites differ only in the slice
    they pass, the stub they script, and whether they need $COMPOSE_FILE — so
    a new probe site is a wrapper, not another copy of this.
    """
    write_stub(_stub_bin(tmp_path), stub_name, stub_body)
    repo_root = tmp_path / "repo"
    repo_root.mkdir(exist_ok=True)
    return run_section(
        tmp_path,
        section_text,
        repo_root=repo_root,
        unit_dir=tmp_path / "units",
        env_extra=env_extra,
    )


def _compose_env(tmp_path):
    """The slices read $COMPOSE_FILE and the harness preamble does not set it.

    Under `set -u` an undefined one aborts the section before it probes
    anything. Same channel the existing parity sweeps use for $UV_PATH.
    """
    return {"COMPOSE_FILE": str(tmp_path / "docker-compose.yml")}


def _docker_stub_body(exec_body):
    """A `docker` stub body whose `... exec ...` invocation runs *exec_body*.

    The `up -d` invocation falls to the catch-all and exits 0 silently; only
    the exec branch is under test.
    """
    return dispatch_stub_body((('*" exec "*', exec_body),))


def _falkordb_probe(start, end):
    """A FalkorDB section, with the real `falkordb_pings` definition prepended.

    Both FalkorDB sites call that helper, and it is defined up beside the
    logging shims — outside either slice, so a bare slice would die at exit
    127. `slice_shell_function` lifts the SHIPPED definition, so these tests
    still assert on the script's own probe rather than on a copy the harness
    wrote for itself.
    """
    return slice_shell_function("falkordb_pings") + slice_section(start, end)


def _run_section_2(tmp_path, exec_body):
    """Slice the section-2 wait loop and run it against a scripted docker.

    `python3` and `docker` record their argv: section 2 brings the stores up
    through scripts/falkordb_aof_gate.py, which has its own suite.
    """
    write_stub(stub_bin_dir(tmp_path), "python3", f'printf "%s\\n" "$*" >> "{tmp_path}/python3.argv"\n')
    return _run_probe(
        tmp_path,
        _falkordb_probe(_SECTION_2_START, _SECTION_2_END),
        stub_name="docker",
        stub_body=f'printf "%s\\n" "$*" >> "{tmp_path}/docker.argv"\n' + _docker_stub_body(exec_body),
        env_extra=_compose_env(tmp_path),
    )


def test_section_2_brings_the_stores_up_only_through_the_aof_gate(tmp_path):
    _run_section_2(tmp_path, clean_match("PONG"))

    gate_calls = (tmp_path / "python3.argv").read_text().splitlines()
    assert len(gate_calls) == 1
    assert gate_calls[0].endswith(f"scripts/falkordb_aof_gate.py --compose-file {tmp_path / 'docker-compose.yml'}")
    docker_calls = (tmp_path / "docker.argv").read_text().splitlines()
    assert not [call for call in docker_calls if " up " in f" {call} "], docker_calls


def test_section_2_reports_healthy_when_the_producer_exits_nonzero_after_the_reply(
    tmp_path,
):
    """A ping that ANSWERED PONG is healthy, whatever else the producer's status says.

    `docker compose exec` reports on the exec run as a whole; redis-cli having
    answered is a fact about the OUTPUT. Reading the verdict from the pipeline's
    status conflates the two and reports a live FalkorDB as never healthy.
    """
    result = _run_section_2(tmp_path, match_then_nonzero("PONG"))

    combined = result.stdout + result.stderr
    assert "OK FalkorDB healthy" in combined, combined
    assert "FAIL FalkorDB did not become healthy" not in combined, combined


def test_section_2_reports_healthy_when_the_producer_is_sigpiped_after_the_reply(
    tmp_path,
):
    """A producer still writing when grep matches dies of SIGPIPE; PONG was still said.

    `grep -q` closes the read end on its first match, so the producer takes
    signal 13, `pipefail` turns that into 141, and the `if` reads "not healthy"
    off a reply that began with PONG.
    """
    result = _run_section_2(tmp_path, match_then_bulk("PONG"))

    combined = result.stdout + result.stderr
    assert "OK FalkorDB healthy" in combined, combined
    assert "FAIL FalkorDB did not become healthy" not in combined, combined


def test_section_2_still_times_out_when_the_producer_says_nothing(tmp_path):
    """No reply is still not-healthy — and the section must NOT abort getting there.

    The guard on the fix: a capture written as a bare `out="$(producer)"` makes
    the assignment a simple command, so `set -e` kills the whole bootstrap the
    moment docker is unavailable, where the old pipeline merely took the else
    branch. `returncode == 0` is what pins that difference.
    """
    result = _run_section_2(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "FAIL FalkorDB did not become healthy in 30s" in combined, combined
    assert "OK FalkorDB healthy" not in combined, combined


def test_section_2_reports_healthy_on_a_clean_reply(tmp_path):
    """Characterization: the ordinary path answers PONG and exits 0."""
    result = _run_section_2(tmp_path, clean_match("PONG"))

    combined = result.stdout + result.stderr
    assert "OK FalkorDB healthy" in combined, combined
    assert "FAIL FalkorDB did not become healthy" not in combined, combined


# --- section 12: the FalkorDB health check ---------------------------------
# The twin of the section-2 wait loop, minus the retry. Both anchors are code,
# unique, and survive the fix.
_SECTION_12_START = 'info "Health checks"'
_SECTION_12_END = "\nfi\n"


def _run_section_12(tmp_path, exec_body):
    """Slice the section-12 FalkorDB health check and run it."""
    return _run_probe(
        tmp_path,
        _falkordb_probe(_SECTION_12_START, _SECTION_12_END),
        stub_name="docker",
        stub_body=_docker_stub_body(exec_body),
        env_extra=_compose_env(tmp_path),
    )


def test_section_12_reports_pong_when_the_producer_exits_nonzero_after_the_reply(
    tmp_path,
):
    """A health check that got PONG says PONG, whatever the producer's status was."""
    result = _run_section_12(tmp_path, match_then_nonzero("PONG"))

    combined = result.stdout + result.stderr
    assert "OK FalkorDB: PONG" in combined, combined
    assert "FAIL FalkorDB: not responding" not in combined, combined


def test_section_12_reports_pong_when_the_producer_is_sigpiped_after_the_reply(
    tmp_path,
):
    """The SIGPIPE misread, at the health check rather than the wait loop."""
    result = _run_section_12(tmp_path, match_then_bulk("PONG"))

    combined = result.stdout + result.stderr
    assert "OK FalkorDB: PONG" in combined, combined
    assert "FAIL FalkorDB: not responding" not in combined, combined


def test_section_12_reports_not_responding_when_the_producer_says_nothing(tmp_path):
    """Guard: a silent producer is still not-responding, reached without aborting."""
    result = _run_section_12(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "FAIL FalkorDB: not responding" in combined, combined
    assert "OK FalkorDB: PONG" not in combined, combined
