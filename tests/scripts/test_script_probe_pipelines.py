"""Behavioural coverage for `producer | grep -q PAT` probes.

The sections cover scripts/export-data.sh, scripts/import-data.sh and
scripts/verify-migration.sh. The sibling suite
test_setup_host_probe_pipelines.py does the same job for scripts/setup-host.sh;
the two share one slicer and one probe scaffold, both in
tests/scripts/shell_sections.py.

The companion source-level sweep that forbids the construct itself is
test_quiet_grep_sweep.py::test_never_pipes_a_producer_into_grep_q.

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

EVERY ONE OF THESE SITES SITS INSIDE AN `if`, so the failure mode is a WRONG
ANSWER, not an abort: export-data.sh decides a running FalkorDB is not running
and skips the AOF flush, import-data.sh decides live containers need no stopping
and then reports a healthy FalkorDB as not responding, verify-migration.sh
fails a good migration on a FalkorDB that answered PONG. Nothing crashes and
nothing is logged as a failure — the scripts just quietly do the wrong thing,
which is why these need behavioural tests rather than a lint.

Read through the REAL shipped text: each test slices its section out of the
script by CODE anchors and runs it against PATH stubs, so a test asserts on
what the script DOES, never on how the fix is spelled. The anchors were all
verified to survive the fix, which matters because the same anchors must slice
the unfixed text and the fixed text.
"""

from __future__ import annotations

import os
import pathlib

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
from shell_sections import (
    REPO_ROOT,
    SILENT_FAILURE,
    clean_match,
    dispatch_stub_body,
    match_then_bulk,
    match_then_nonzero,
    run_with_preamble,
    slice_section,
    slice_shell_function,
    stub_bin_dir,
    write_stub,
)

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

EXPORT_DATA_PATH = REPO_ROOT / "scripts" / "export-data.sh"
IMPORT_DATA_PATH = REPO_ROOT / "scripts" / "import-data.sh"
VERIFY_MIGRATION_PATH = REPO_ROOT / "scripts" / "verify-migration.sh"


# --- the shared scaffold ----------------------------------------------------
# export-data.sh and import-data.sh share `set -euo pipefail`, the same four
# logging shims (their lines 11-14) and the same $REPO_ROOT / $COMPOSE_FILE
# bindings, so one preamble serves every site in both.

# The four logging shims, reduced to PLAIN TEXT so assertions can match on
# prefixes without ANSI escapes. `fail` must still `exit 1` — the shipped one
# does, and a slice that reaches it must die the way the script would.
#
# Deliberately NOT a str.format() template: these bodies are bash brace groups,
# and every `{ printf ... }` in them would be read as a replacement field.
_PREAMBLE = (
    "set -euo pipefail\n"
    "info()  { printf '==> %s\\n' \"$*\"; }\n"
    "ok()    { printf 'OK %s\\n' \"$*\"; }\n"
    "warn()  { printf 'WARN %s\\n' \"$*\"; }\n"
    "fail()  { printf 'FAIL %s\\n' \"$*\"; exit 1; }\n"
)


def _preamble(tmp_path: pathlib.Path) -> str:
    """`_PREAMBLE` plus the two variables the slices read, pointed into tmp_path.

    Under `set -u` an unset $COMPOSE_FILE aborts a slice before it probes
    anything — a green-looking run that never reached the `if` under test.
    Bound here rather than passed through `env_extra` because both are
    script-owned variables, not environment knobs.
    """
    return _PREAMBLE + (
        f'REPO_ROOT="{tmp_path}"\n'
        f'COMPOSE_FILE="{tmp_path / "docker-compose.yml"}"\n'
    )


def _run_probe(tmp_path, section_text, *, docker_body):
    """Run *section_text* in a tmp tree against a scripted `docker`.

    One scaffold for every probe site in both scripts: three PATH stubs plus
    the shared preamble. Sites differ only in the slice they pass and the
    docker branch they script — so a new site is a wrapper, not another copy
    of this.

      `sleep`     — a no-op, which is what keeps the 30-iteration timeout
                    cases instant.
      `systemctl` — exits 0, so import-data.sh's section-1 slice can run its
                    `is-active` / `stop` calls without touching the host.
      `docker`    — the scripted producer, the thing actually under test.
    """
    stub_bin = stub_bin_dir(tmp_path)
    write_stub(stub_bin, "sleep", "exit 0\n")
    write_stub(stub_bin, "systemctl", "exit 0\n")
    write_stub(stub_bin, "docker", docker_body)
    return run_with_preamble(tmp_path, _preamble(tmp_path), section_text)


def _nonmatching_output(reply):
    """Producer SUCCEEDS, saying something that does not contain the token.

    The second negative direction, and the one that actually happens in
    production: `docker compose ps --status running` exits 0 listing only
    qdrant because falkordb is genuinely down, or redis-cli answers an error
    string instead of PONG. Distinct from `SILENT_FAILURE` in the path it
    takes through the fixed code, not merely in its wording — the producer
    exits 0, so the capture's `|| true` never fires and the `[[ ]]` decides on
    real content rather than on the empty string left behind by a failure.
    Nothing pinned that direction before, so every site's negative branch was
    reachable only via a producer that had failed.

    Body-identical to `clean_match` by construction (print, exit 0) and
    deliberately kept as its own name: what distinguishes the two scenarios is
    the argument, and a call site reading `clean_match("qdrant")` would say
    the opposite of what it means.
    """
    return clean_match(reply)


# What each pair of sites sees when the thing it asks about is honestly absent.
# The listings sites are told about qdrant — a real sibling service in the same
# compose file, up while falkordb is not — and the ping sites get redis-cli's
# error shape. Neither string contains the token its site looks for, which is
# the whole content of the scenario.
_LISTING_WITHOUT_FALKORDB = "qdrant"
_REPLY_WITHOUT_PONG = "ERR unknown command"


# --- export-data.sh section 3: the FalkorDB AOF export ---------------------
# Both anchors are CODE (not comment prose), are unique in the file, and
# survive the fix.
#
# NO LINE COUNT IS CLAIMED FOR ANY SLICE IN THIS FILE, and that is the same
# objection the slicer's own docstring raises against pinned line numbers. The
# three counts that used to sit in these three comments were all WRONG as
# landed — the export block was called 18 lines when the commit that wrote the
# claim had itself grown the block to 45 — because a count is invalidated by
# any reflow of the region it describes and nothing checks it. The anchors
# below plus `slice_section`'s self-naming AssertionError already carry the
# claim that matters: the slice covers the site under test, or the test dies
# loudly.
_EXPORT_FALKORDB_START = 'info "Exporting FalkorDB"'
_EXPORT_FALKORDB_END = "\nfi\n"
_EXPORT_COPY_MARKER = "EXPORT-COPY"
_NOT_RUNNING = "WARN FalkorDB container not running"


def _fake_export_copy(tmp_path, rc):
    """Install a stand-in for scripts/falkordb_export_copy.py under the slice's $REPO_ROOT.

    It parses bash's arguments with the REAL helper's `parse_args`, so an
    argument renamed on one side and not the other fails here, then prints
    `_EXPORT_COPY_MARKER` with the parsed compose file and dest and exits *rc*.
    The real scripts dir goes in at sys.path[0] because a script's own
    directory, which holds this stand-in under the same name, is searched first
    otherwise. On success it creates the dest, as the real helper does.
    """
    scripts = tmp_path / "scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "falkordb_export_copy.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r})\n"
        "import falkordb_export_copy\n"
        "args = falkordb_export_copy.parse_args(sys.argv[1:])\n"
        f"if {rc} == 0:\n"
        "    args.dest.mkdir(parents=True, exist_ok=True)\n"
        f"print(f'{_EXPORT_COPY_MARKER} compose={{args.compose_file}} dest={{args.dest}}')\n"
        f"sys.exit({rc})\n",
        encoding="utf-8",
    )


def _run_export_falkordb(tmp_path, ps_body, *, helper_rc=0):
    """Slice export-data.sh's section-3 block and run it against a scripted docker.

    The `ps --status running` branch carries the scenario; the copy itself is
    the stand-in helper. $EXPORT_DIR is bound ahead of the slice because the
    section reads it under `set -u`.
    """
    _fake_export_copy(tmp_path, helper_rc)
    section = f'EXPORT_DIR="{tmp_path / "export"}"\n' + slice_section(
        EXPORT_DATA_PATH, _EXPORT_FALKORDB_START, _EXPORT_FALKORDB_END
    )
    return _run_probe(
        tmp_path,
        section,
        docker_body=dispatch_stub_body((('*" ps "*', ps_body),)),
    )


def test_export_flushes_falkordb_when_the_listing_exits_nonzero(tmp_path):
    """A listing that NAMED falkordb means the container is running, whatever its status.

    `docker compose ps` reports on the whole compose invocation; the container
    appearing in the listing is a fact about the OUTPUT. Conflating the two
    skips the AOF flush on a live database and copies its data dir as it is —
    a manifest older than dump.rdb, which import-data.sh refuses, and a copy
    racing the live server's writes.
    """
    result = _run_export_falkordb(tmp_path, match_then_nonzero("falkordb"))

    combined = result.stdout + result.stderr
    assert _EXPORT_COPY_MARKER in combined, combined
    assert _NOT_RUNNING not in combined, combined


def test_export_flushes_falkordb_when_the_listing_is_sigpiped(tmp_path):
    """A producer still writing when grep matches dies of SIGPIPE; falkordb was still listed.

    `grep -q` closes the read end on its first match, so the producer takes
    signal 13, `pipefail` turns that into 141, and the `if` reads "not running"
    off a listing that began with the container's own name.
    """
    result = _run_export_falkordb(tmp_path, match_then_bulk("falkordb"))

    combined = result.stdout + result.stderr
    assert _EXPORT_COPY_MARKER in combined, combined
    assert _NOT_RUNNING not in combined, combined


def test_export_skips_the_flush_when_the_listing_says_nothing(tmp_path):
    """A silent listing is still "not running" — and the section must NOT abort getting there.

    The guard on the fix. A capture written as a bare `_running="$(producer)"`
    makes the assignment a SIMPLE COMMAND, so `set -e` kills the whole export
    the moment docker is unavailable, where the old pipeline merely took the
    else branch. `returncode == 0` is the only assertion in this file that
    distinguishes the correct fix from that plausible-looking regression.
    """
    result = _run_export_falkordb(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_RUNNING in combined, combined
    assert _EXPORT_COPY_MARKER not in combined, combined


def test_export_skips_the_flush_when_the_listing_omits_falkordb(tmp_path):
    """A healthy listing that simply does not name falkordb is a real "not running".

    The production negative: `docker compose ps --status running` exits 0
    having listed only qdrant. The section must take the else branch on it, and
    must reach that verdict without aborting — the same `returncode == 0` claim
    the silent-producer guard makes, on the path where `|| true` is NOT what
    supplies the empty capture.
    """
    result = _run_export_falkordb(
        tmp_path, _nonmatching_output(_LISTING_WITHOUT_FALKORDB)
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_RUNNING in combined, combined
    assert _EXPORT_COPY_MARKER not in combined, combined


def test_export_flushes_falkordb_on_a_clean_listing(tmp_path):
    """Characterization: the ordinary path lists falkordb and exits 0."""
    result = _run_export_falkordb(tmp_path, clean_match("falkordb"))

    combined = result.stdout + result.stderr
    assert _EXPORT_COPY_MARKER in combined, combined
    assert _NOT_RUNNING not in combined, combined


def test_export_hands_a_running_falkordb_to_the_copy_helper(tmp_path):
    result = _run_export_falkordb(tmp_path, clean_match("falkordb"))

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    dest = tmp_path / "export" / "fused-memory-data" / "falkordb"
    assert (
        f"{_EXPORT_COPY_MARKER} compose={tmp_path / 'docker-compose.yml'} dest={dest}"
        in combined
    ), combined
    assert "OK FalkorDB" in combined, combined


def test_export_fails_when_the_copy_helper_fails(tmp_path):
    """An export import-data.sh would refuse is not a migration artifact, so it stops here."""
    result = _run_export_falkordb(tmp_path, clean_match("falkordb"), helper_rc=1)

    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    fail_lines = [line for line in combined.splitlines() if line.startswith("FAIL")]
    assert fail_lines and "systemctl --user start fused-memory" in fail_lines[0], combined
    assert "OK FalkorDB" not in combined, combined


def test_export_copies_a_stopped_falkordb_data_dir_as_it_is(tmp_path):
    """At rest nothing races the copy, so the whole data dir goes, mtimes kept for import's rule."""
    source = tmp_path / "fused-memory" / "data" / "falkordb"
    _falkordb_files(source, dump_mtime=_NEW, manifest_mtime=_OLD)

    result = _run_export_falkordb(
        tmp_path, _nonmatching_output(_LISTING_WITHOUT_FALKORDB)
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_RUNNING in combined, combined
    assert _EXPORT_COPY_MARKER not in combined, combined
    dest = tmp_path / "export" / "fused-memory-data" / "falkordb"
    for name in ("dump.rdb", "appendonlydir/appendonly.aof.manifest"):
        assert (dest / name).read_text() == (source / name).read_text(), name
        assert (dest / name).stat().st_mtime == (source / name).stat().st_mtime, name


# --- import-data.sh section 1: stopping the backing stores ------------------
# The byte-identical `ps --status running | grep -q falkordb` construct fixed
# above, in a different executable.
#
# `end_after` IS REQUIRED HERE, and this was MEASURED rather than assumed:
# without it the slice ends at the `fi` closing the PRECEDING
# `systemctl --user is-active fused-memory` block and never reaches the docker
# site at all — a slice of the wrong region that runs cleanly and produces a
# vacuously green test. That is precisely the hazard slice_section's third
# anchor exists for. All three anchors occur exactly once, on non-comment
# lines, and survive the fix.
_IMPORT_STOP_START = 'info "Stopping services"'
_IMPORT_STOP_END = "\nfi\n"
_IMPORT_STOP_END_AFTER = 'ok "FalkorDB + Qdrant containers stopped"'

_STOPPED = "OK FalkorDB + Qdrant containers stopped"


def _run_import_stop(tmp_path, ps_body):
    """Slice import-data.sh's section-1 block and run it against a scripted docker.

    The slice also runs `systemctl --user is-active` and `systemctl --user stop`;
    the harness's PATH `systemctl` stub exits 0, so that branch is taken and is
    harmless. The `compose ... stop falkordb qdrant` call falls to the docker
    stub's catch-all — only the listing is under test.
    """
    return _run_probe(
        tmp_path,
        slice_section(
            IMPORT_DATA_PATH,
            _IMPORT_STOP_START,
            _IMPORT_STOP_END,
            end_after=_IMPORT_STOP_END_AFTER,
        ),
        docker_body=dispatch_stub_body((('*" ps "*', ps_body),)),
    )


def test_import_stops_the_containers_when_the_listing_exits_nonzero(tmp_path):
    """A listing that NAMED falkordb means there are containers to stop.

    Misreading it leaves FalkorDB and Qdrant RUNNING while the next sections
    replace the data trees underneath them — the import's whole reason for
    stopping them first.
    """
    result = _run_import_stop(tmp_path, match_then_nonzero("falkordb"))

    combined = result.stdout + result.stderr
    assert _STOPPED in combined, combined


def test_import_stops_the_containers_when_the_listing_is_sigpiped(tmp_path):
    """Same misread via SIGPIPE: `grep -q` closes the pipe, the producer dies, 141."""
    result = _run_import_stop(tmp_path, match_then_bulk("falkordb"))

    combined = result.stdout + result.stderr
    assert _STOPPED in combined, combined


def test_import_stops_nothing_when_the_listing_says_nothing(tmp_path):
    """A silent listing means nothing to stop — reached WITHOUT aborting.

    The honest verdict for a producer that said nothing, and the guard against
    the bare-assignment spelling: `returncode == 0` pins that the fix must not
    turn an unavailable docker into a `set -e` abort of the whole import.
    """
    result = _run_import_stop(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _STOPPED not in combined, combined


def test_import_stops_nothing_when_the_listing_omits_falkordb(tmp_path):
    """A healthy listing naming only qdrant means there is nothing of ours to stop."""
    result = _run_import_stop(
        tmp_path, _nonmatching_output(_LISTING_WITHOUT_FALKORDB)
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _STOPPED not in combined, combined


def test_import_stops_the_containers_on_a_clean_listing(tmp_path):
    """Characterization: the ordinary path lists falkordb and exits 0."""
    result = _run_import_stop(tmp_path, clean_match("falkordb"))

    combined = result.stdout + result.stderr
    assert _STOPPED in combined, combined


# --- import-data.sh section 7: the FalkorDB "wait for healthy" loop ---------
# Anchor occurs exactly once on a non-comment line and survives the fix. The
# same anchor shape task 4204 used for setup-host.sh's section-2 wait loop,
# which this block is a literal copy of.
_IMPORT_WAIT_START = 'docker compose -f "$COMPOSE_FILE" up -d falkordb qdrant'
_IMPORT_WAIT_END = "\ndone\n"

_HEALTHY = "OK FalkorDB healthy"
_NOT_HEALTHY = "WARN FalkorDB did not become healthy in 30s"


def _falkordb_probe(start, end, *, end_after=None):
    """An import-data.sh section, with the real `falkordb_pings` prepended.

    Both `redis-cli ping` sites call that helper, and it is defined up beside
    the logging shims — OUTSIDE either slice, so a bare slice would die at exit
    127. `slice_shell_function` lifts the SHIPPED definition, so these tests
    still assert on the script's own probe rather than on a copy the harness
    wrote for itself; and it fails LOUDLY if the helper is ever renamed, rather
    than leaving the suite green against a probe the script no longer has.
    """
    return slice_shell_function(IMPORT_DATA_PATH, "falkordb_pings") + slice_section(
        IMPORT_DATA_PATH, start, end, end_after=end_after
    )


def _run_import_wait(tmp_path, exec_body):
    """Slice import-data.sh's section-7 wait loop and run it against a scripted docker.

    The `up -d` invocation falls to the stub's catch-all and exits 0 silently;
    only the `redis-cli ping` exec branch is under test. The no-op `sleep` stub
    is what makes the 30-iteration timeout case instant.
    """
    return _run_probe(
        tmp_path,
        _falkordb_probe(_IMPORT_WAIT_START, _IMPORT_WAIT_END),
        docker_body=dispatch_stub_body((('*" exec "*', exec_body),)),
    )


def test_import_wait_reports_healthy_when_the_ping_exits_nonzero(tmp_path):
    """A ping that ANSWERED PONG is healthy, whatever else the producer's status says.

    `docker compose exec` reports on the exec run as a whole; redis-cli having
    answered is a fact about the OUTPUT. Reading the verdict from the
    pipeline's status conflates the two and polls a live FalkorDB for thirty
    seconds before declaring it never came up.
    """
    result = _run_import_wait(tmp_path, match_then_nonzero("PONG"))

    combined = result.stdout + result.stderr
    assert _HEALTHY in combined, combined
    assert _NOT_HEALTHY not in combined, combined


def test_import_wait_reports_healthy_when_the_ping_is_sigpiped(tmp_path):
    """A producer still writing when grep matches dies of SIGPIPE; PONG was still said."""
    result = _run_import_wait(tmp_path, match_then_bulk("PONG"))

    combined = result.stdout + result.stderr
    assert _HEALTHY in combined, combined
    assert _NOT_HEALTHY not in combined, combined


def test_import_wait_times_out_when_the_ping_says_nothing(tmp_path):
    """No reply is still not-healthy — and the loop must reach that verdict without aborting."""
    result = _run_import_wait(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_HEALTHY in combined, combined
    assert _HEALTHY not in combined, combined


def test_import_wait_times_out_when_the_ping_answers_something_else(tmp_path):
    """A redis-cli that ANSWERED, but not PONG, is not healthy either.

    `docker compose exec` succeeds and the reply is an error string — the shape
    a container that is up but not yet serving actually produces. The loop must
    keep waiting and time out, not read "it replied" as "it is healthy".
    """
    result = _run_import_wait(tmp_path, _nonmatching_output(_REPLY_WITHOUT_PONG))

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_HEALTHY in combined, combined
    assert _HEALTHY not in combined, combined


def test_import_wait_reports_healthy_on_a_clean_ping(tmp_path):
    """Characterization: the ordinary path answers PONG and exits 0."""
    result = _run_import_wait(tmp_path, clean_match("PONG"))

    combined = result.stdout + result.stderr
    assert _HEALTHY in combined, combined
    assert _NOT_HEALTHY not in combined, combined


# --- import-data.sh section 8: the FalkorDB health check --------------------
# `end_after` is required so the slice runs THROUGH the `else` arm to the
# block's own closing `fi` rather than stopping short at the `if`'s. Both
# anchors occur exactly once, on non-comment lines, and survive the fix.
_IMPORT_HEALTH_START = 'info "Health checks"'
_IMPORT_HEALTH_END = "\nfi\n"
_IMPORT_HEALTH_END_AFTER = 'warn "FalkorDB: not responding"'

# Matched on the PREFIX: the same stub answers the DBSIZE call inside the
# success arm, so the parenthesised count is whatever the scenario happened to
# print and is irrelevant to the verdict under test.
_PONG_OK = "OK FalkorDB: PONG"
_NOT_RESPONDING = "WARN FalkorDB: not responding"


def _run_import_health(tmp_path, exec_body):
    """Slice import-data.sh's section-8 health check and run it against a scripted docker."""
    return _run_probe(
        tmp_path,
        _falkordb_probe(
            _IMPORT_HEALTH_START,
            _IMPORT_HEALTH_END,
            end_after=_IMPORT_HEALTH_END_AFTER,
        ),
        docker_body=dispatch_stub_body((('*" exec "*', exec_body),)),
    )


def test_import_health_reports_pong_when_the_ping_exits_nonzero(tmp_path):
    """A FalkorDB that answered PONG is responding, whatever the exec's own status was.

    This is the LAST thing the import prints about FalkorDB, so a misread here
    is the operator's closing signal: a successful import reported as a
    database that never came back.
    """
    result = _run_import_health(tmp_path, match_then_nonzero("PONG"))

    combined = result.stdout + result.stderr
    assert _PONG_OK in combined, combined
    assert _NOT_RESPONDING not in combined, combined


def test_import_health_reports_pong_when_the_ping_is_sigpiped(tmp_path):
    """A producer still writing when grep matches dies of SIGPIPE; PONG was still said."""
    result = _run_import_health(tmp_path, match_then_bulk("PONG"))

    combined = result.stdout + result.stderr
    assert _PONG_OK in combined, combined
    assert _NOT_RESPONDING not in combined, combined


def test_import_health_reports_not_responding_when_the_ping_says_nothing(tmp_path):
    """No reply is genuinely not responding — reached WITHOUT aborting the import."""
    result = _run_import_health(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_RESPONDING in combined, combined
    assert _PONG_OK not in combined, combined


def test_import_health_reports_not_responding_when_the_ping_answers_something_else(
    tmp_path,
):
    """An error string is not a PONG — the import's closing signal must say so."""
    result = _run_import_health(tmp_path, _nonmatching_output(_REPLY_WITHOUT_PONG))

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_RESPONDING in combined, combined
    assert _PONG_OK not in combined, combined


def test_import_health_reports_pong_on_a_clean_ping(tmp_path):
    """Characterization: the ordinary path answers PONG and exits 0."""
    result = _run_import_health(tmp_path, clean_match("PONG"))

    combined = result.stdout + result.stderr
    assert _PONG_OK in combined, combined
    assert _NOT_RESPONDING not in combined, combined


# --- verify-migration.sh section 1: the FalkorDB checks ---------------------
# This script sets `-uo pipefail` WITHOUT -e, its `fail` only prints and its
# `check_fail` only counts, so it cannot share `_PREAMBLE`, whose `fail` exits.
#
# `end_after` IS REQUIRED, and was MEASURED: without it the slice stops at the
# column-0 `fi` closing the `command -v redis-cli` capture and never reaches
# either site. All three anchors are code, unique, and survive the fix.
_VERIFY_FALKORDB_START = 'info "FalkorDB checks"'
_VERIFY_FALKORDB_END = "\nfi\n"
_VERIFY_FALKORDB_END_AFTER = 'check_fail "FalkorDB not reachable on port 6379'

_VERIFY_PREAMBLE = (
    "set -uo pipefail\n"
    "info()  { printf '==> %s\\n' \"$*\"; }\n"
    "ok()    { printf 'OK %s\\n' \"$*\"; }\n"
    "warn()  { printf 'WARN %s\\n' \"$*\"; }\n"
    "fail()  { printf 'FAIL %s\\n' \"$*\"; }\n"
)

_PING_OK = "OK FalkorDB PING"
_NOT_REACHABLE = "FAIL FalkorDB not reachable on port 6379"
_CONTAINER_RUNNING = "OK FalkorDB container running"
_CONTAINER_NOT_FOUND = (
    "WARN FalkorDB port 6379 responds but container not found via docker ps"
)


def _verify_preamble(tmp_path):
    """`_VERIFY_PREAMBLE`, $COMPOSE_FILE, and the SHIPPED counters and check_* helpers.

    The not-reachable message interpolates $COMPOSE_FILE, so under `set -u` an
    unset one aborts. The helpers are sliced live, so every verdict below is
    the script's own `check_pass` / `check_fail` / `check_warn`.
    """
    return (
        _VERIFY_PREAMBLE
        + f'COMPOSE_FILE="{tmp_path / "docker-compose.yml"}"\n'
        + slice_section(VERIFY_MIGRATION_PATH, "CHECKS_PASSED=0", "check_warn() {")
    )


def _run_verify_falkordb(tmp_path, *, ping_body, ps_body):
    """Slice verify-migration.sh's section 1 and run it against scripted redis-cli and docker.

    A `redis-cli` on PATH sends `command -v redis-cli` down the direct branch;
    its DBSIZE answer is a constant, since only the PING verdict is under test.
    The docker glob is `"ps "*` because the argv `ps --format {{.Names}}` has
    no leading space for the export suite's `*" ps "*` to match.
    """
    stub_bin = stub_bin_dir(tmp_path)
    write_stub(
        stub_bin,
        "redis-cli",
        dispatch_stub_body((("*ping*", ping_body), ("*DBSIZE*", clean_match("5")))),
    )
    write_stub(stub_bin, "docker", dispatch_stub_body((('"ps "*', ps_body),)))
    return run_with_preamble(
        tmp_path,
        _verify_preamble(tmp_path),
        slice_section(
            VERIFY_MIGRATION_PATH,
            _VERIFY_FALKORDB_START,
            _VERIFY_FALKORDB_END,
            end_after=_VERIFY_FALKORDB_END_AFTER,
        ),
    )


def _run_verify_ping(tmp_path, ping_body):
    """The PING site under *ping_body*, with the docker listing held clean."""
    return _run_verify_falkordb(
        tmp_path, ping_body=ping_body, ps_body=clean_match("falkordb")
    )


def _run_verify_listing(tmp_path, ps_body):
    """The `docker ps` site under *ps_body*, with the PING held clean."""
    return _run_verify_falkordb(
        tmp_path, ping_body=clean_match("PONG"), ps_body=ps_body
    )


def test_verify_reports_ping_ok_when_the_reply_is_sigpiped(tmp_path):
    """A captured PONG re-fed through `echo | grep -q` is misread as unreachable.

    The capture holds the whole reply, but `echo` writes it into a pipe that
    `grep -q` closes on PONG; echo dies of SIGPIPE, `pipefail` makes that 141,
    and a good migration is verified as broken.
    """
    result = _run_verify_ping(tmp_path, match_then_bulk("PONG"))

    combined = result.stdout + result.stderr
    assert _PING_OK in combined, combined
    assert _NOT_REACHABLE not in combined, combined


def test_verify_reports_ping_ok_when_redis_cli_exits_nonzero_after_pong(tmp_path):
    """Characterization: the capture's `|| echo "FAIL"` appends a line, and PONG still counts."""
    result = _run_verify_ping(tmp_path, match_then_nonzero("PONG"))

    combined = result.stdout + result.stderr
    assert _PING_OK in combined, combined
    assert _NOT_REACHABLE not in combined, combined


def test_verify_reports_unreachable_when_the_ping_says_nothing(tmp_path):
    """A silent redis-cli is genuinely unreachable — reported, and the section runs to the end."""
    result = _run_verify_ping(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_REACHABLE in combined, combined
    assert _PING_OK not in combined, combined


def test_verify_reports_unreachable_when_the_ping_answers_something_else(tmp_path):
    """redis-cli's connection-refused message is not a PONG."""
    result = _run_verify_ping(
        tmp_path,
        _nonmatching_output(
            "Could not connect to Redis at 127.0.0.1:6379: Connection refused"
        ),
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _NOT_REACHABLE in combined, combined
    assert _PING_OK not in combined, combined


def test_verify_reports_ping_ok_on_a_clean_ping(tmp_path):
    """Characterization: the ordinary path answers PONG and exits 0."""
    result = _run_verify_ping(tmp_path, clean_match("PONG"))

    combined = result.stdout + result.stderr
    assert _PING_OK in combined, combined
    assert _NOT_REACHABLE not in combined, combined


def test_verify_sees_the_container_when_the_listing_exits_nonzero(tmp_path):
    """A `docker ps` listing that NAMED falkordb means the container is running, whatever its status.

    Misreading it warns the operator that a running FalkorDB container is
    missing, on a host where the migration succeeded.
    """
    result = _run_verify_listing(tmp_path, match_then_nonzero("falkordb"))

    combined = result.stdout + result.stderr
    assert _CONTAINER_RUNNING in combined, combined
    assert _CONTAINER_NOT_FOUND not in combined, combined


def test_verify_sees_the_container_when_the_listing_is_sigpiped(tmp_path):
    """Same misread via SIGPIPE: `grep -q` closes the pipe, the listing dies, 141."""
    result = _run_verify_listing(tmp_path, match_then_bulk("falkordb"))

    combined = result.stdout + result.stderr
    assert _CONTAINER_RUNNING in combined, combined
    assert _CONTAINER_NOT_FOUND not in combined, combined


def test_verify_warns_when_the_listing_says_nothing(tmp_path):
    """An unavailable docker warns, and must not abort the section.

    The script has no -e today; `returncode == 0` keeps an unavailable docker
    from ever becoming an abort should one be added.
    """
    result = _run_verify_listing(tmp_path, SILENT_FAILURE)

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _CONTAINER_NOT_FOUND in combined, combined
    assert _CONTAINER_RUNNING not in combined, combined


def test_verify_warns_when_the_listing_omits_falkordb(tmp_path):
    """A healthy listing naming only qdrant is a real "container not found"."""
    result = _run_verify_listing(
        tmp_path, _nonmatching_output(_LISTING_WITHOUT_FALKORDB)
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert _CONTAINER_NOT_FOUND in combined, combined
    assert _CONTAINER_RUNNING not in combined, combined


def test_verify_sees_the_container_on_a_clean_listing(tmp_path):
    """Characterization: the ordinary path lists falkordb and exits 0."""
    result = _run_verify_listing(tmp_path, clean_match("falkordb"))

    combined = result.stdout + result.stderr
    assert _CONTAINER_RUNNING in combined, combined
    assert _CONTAINER_NOT_FOUND not in combined, combined


# --- import-data.sh section 3: no import of a dump.rdb newer than its AOF (task 6330) ---
# A new falkordb container boots with appendonly yes and loads ONLY the AOF, so
# an exported dump.rdb with no AOF manifest, or one older than it, would come
# up stale or empty. The rule is judged on the EXPORT, before the overlay copy:
# judged on the destination, the destination's own newer manifest survives
# `cp -a` and accepts an RDB-only export whose graph is then silently ignored.
_IMPORT_RESTORE_START = 'FALKOR_EXPORT="$EXPORT_DIR/fused-memory-data/falkordb"'
_IMPORT_RESTORE_END_AFTER = 'warn "No FalkorDB data in export"'
_IMPORT_RESTORE_END = "\nfi\n"
_DECIDE_NEWEST = "Deciding which FalkorDB copy is newest"
_OLD, _NEW = 2_000_000_000, 2_000_000_100


def _falkordb_files(root, *, dump_mtime=None, manifest_mtime=None):
    (root / "appendonlydir").mkdir(parents=True)
    for name, mtime in (("dump.rdb", dump_mtime), ("appendonlydir/appendonly.aof.manifest", manifest_mtime)):
        if mtime is not None:
            (root / name).write_text(f"{name}@{mtime}")
            os.utime(root / name, (mtime, mtime))


def _run_import_restore(tmp_path, *, export=None, dest=None):
    export_dir = tmp_path / "export"
    falkor_export = export_dir / "fused-memory-data" / "falkordb"
    falkor_dest = tmp_path / "fused-memory" / "data" / "falkordb"
    _falkordb_files(falkor_export, **(export or {}))
    if dest is not None:
        _falkordb_files(falkor_dest, **dest)
    section = (
        f'EXPORT_DIR="{export_dir}"\n'
        + slice_section(
            IMPORT_DATA_PATH, _IMPORT_RESTORE_START, _IMPORT_RESTORE_END,
            end_after=_IMPORT_RESTORE_END_AFTER,
        )
        + 'echo "IMPORTED"\n'
    )
    return _run_probe(tmp_path, section, docker_body=dispatch_stub_body(())), falkor_dest


def test_import_refuses_an_exported_dump_rdb_with_no_aof_manifest(tmp_path):
    result, dest = _run_import_restore(tmp_path, export={"dump_mtime": _OLD})

    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert "FAIL" in combined and _DECIDE_NEWEST in combined
    assert "IMPORTED" not in combined and not (dest / "dump.rdb").exists()


def test_import_refuses_an_exported_dump_rdb_newer_than_its_aof_manifest(tmp_path):
    result, _ = _run_import_restore(tmp_path, export={"dump_mtime": _NEW, "manifest_mtime": _OLD})

    assert result.returncode == 1, result.stdout + result.stderr
    assert _DECIDE_NEWEST in result.stdout + result.stderr


def test_import_judges_the_export_not_a_destination_with_its_own_newer_manifest(tmp_path):
    result, dest = _run_import_restore(
        tmp_path, export={"dump_mtime": _OLD}, dest={"dump_mtime": _OLD + 50, "manifest_mtime": _NEW},
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert (dest / "dump.rdb").read_text() == f"dump.rdb@{_OLD + 50}"
    assert "IMPORTED" not in result.stdout


def test_import_copies_an_export_whose_aof_manifest_is_as_new_as_dump_rdb(tmp_path):
    result, dest = _run_import_restore(tmp_path, export={"dump_mtime": _OLD, "manifest_mtime": _OLD})

    assert result.returncode == 0 and "IMPORTED" in result.stdout, result.stdout + result.stderr
    assert (dest / "dump.rdb").exists() and (dest / "appendonlydir" / "appendonly.aof.manifest").exists()


def test_import_copies_an_export_with_no_dump_rdb(tmp_path):
    result, _ = _run_import_restore(tmp_path, export={"manifest_mtime": _OLD})

    assert result.returncode == 0 and "IMPORTED" in result.stdout, result.stdout + result.stderr
