"""Tests for scripts/check_fused_memory_unit_parity.py.

All drift-logic tests run against tmp_path fixtures — never the host's installed
unit — so the suite is portable across CI and dev machines that may lack
~/.config/systemd/user/fused-memory.service.

Module loading: scripts/ is not a package / not on sys.path, so we load
check_fused_memory_unit_parity.py via importlib.util.spec_from_file_location,
mirroring the pattern in tests/scripts/test_orchestrator_watchdog.py::_load_watchdog.
"""

import ast
import importlib.util
import os
import pathlib
import subprocess
import sys
import types

import pytest
import systemd_unit_parity
import yaml
from setup_host_sections import (
    enabled_units,
    install_recording_systemctl,
    run_section,
    slice_section,
    stub_bin_dir,
    systemctl_calls,
    usage_error_checker,
    write_checker,
    write_stub,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

REPO_ROOT = pathlib.Path(__file__).parents[2]
CHECKER_PATH = REPO_ROOT / "scripts" / "check_fused_memory_unit_parity.py"
TEMPLATE_PATH = REPO_ROOT / "scripts" / "fused-memory.service.template"

# The checker's own log tag, duplicated here only as a literal to strip from
# captured output (see _untagged). That the CHECKER still spells it this way is
# asserted against the module in test_main_every_emitted_line_carries_the_log_tag.
LOG_TAG = "fused_memory_unit_parity"


def _load_checker() -> types.ModuleType:
    """Load scripts/check_fused_memory_unit_parity.py by file path."""
    spec = importlib.util.spec_from_file_location(
        "check_fused_memory_unit_parity", CHECKER_PATH
    )
    assert spec is not None, f"Could not build spec from {CHECKER_PATH}"
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture(autouse=True)
def _systemctl_is_a_recording_stub(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve every `systemctl` in this module to the recording stub.

    main(--fix) shells out to `systemctl --user daemon-reload` through PATH;
    this keeps every test in the module off the host's real user manager and
    records each call for systemctl_calls(tmp_path).
    """
    monkeypatch.setenv(
        "PATH",
        f"{install_recording_systemctl(tmp_path)}{os.pathsep}{os.environ.get('PATH', '')}",
    )


# ---------------------------------------------------------------------------
# parse_unit_sections tests  (step-1 / step-2)
# ---------------------------------------------------------------------------

_SAMPLE_UNIT = """\
[Unit]
Description=Test Service
# this is a comment
; this too

[Service]
Type=simple
# commented-out line
Environment=FOO=bar
WatchdogSec=120

[Install]
WantedBy=default.target
"""


def test_parse_unit_sections_keys():
    """parse_unit_sections returns a dict keyed by section name."""
    mod = _load_checker()
    sections = mod.parse_unit_sections(_SAMPLE_UNIT)
    assert set(sections.keys()) == {"Unit", "Service", "Install"}


def test_parse_unit_sections_skips_comments_and_blanks():
    """Comment and blank lines are not included in section values."""
    mod = _load_checker()
    sections = mod.parse_unit_sections(_SAMPLE_UNIT)
    service = sections["Service"]
    assert not any(line.startswith("#") for line in service)
    assert not any(line.startswith(";") for line in service)
    assert "" not in service


def test_parse_unit_sections_service_directives():
    """Directives under [Service] are returned in sections['Service']."""
    mod = _load_checker()
    sections = mod.parse_unit_sections(_SAMPLE_UNIT)
    assert "Environment=FOO=bar" in sections["Service"]
    assert "WatchdogSec=120" in sections["Service"]
    # The commented-out line must NOT appear
    assert "# commented-out line" not in sections["Service"]


def test_parse_unit_sections_unit_directives():
    """Directives under [Unit] are returned in sections['Unit']."""
    mod = _load_checker()
    sections = mod.parse_unit_sections(_SAMPLE_UNIT)
    assert "Description=Test Service" in sections["Unit"]


# ---------------------------------------------------------------------------
# find_drift tests  (step-3 / step-4)
# ---------------------------------------------------------------------------

_CLEAN_UNIT = """\
[Unit]
Description=Clean Service

[Service]
Type=simple
Environment=MEM0_TELEMETRY=false
Environment=PATH=%h/.local/bin:%h/bin:%h/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WatchdogSec=120
ExecStartPre=/usr/bin/python3 /repo/scripts/falkordb_aof_gate.py --compose-file /repo/fused-memory/docker/docker-compose.yml
ExecStopPost=-/repo/scripts/stop-socket-unless-restarting.sh %n
Restart=on-failure
RestartSec=5
RestartSteps=4
TimeoutStartSec=300
KillMode=mixed
TimeoutStopSec=90

[Install]
WantedBy=default.target
"""

_MISSING_MEM0_UNIT = """\
[Unit]
Description=Drifted Service

[Service]
Type=simple
WatchdogSec=120

[Install]
WantedBy=default.target
"""

_COMMENTED_MEM0_UNIT = """\
[Unit]
Description=Commented Service

[Service]
Type=simple
# Environment=MEM0_TELEMETRY=false
WatchdogSec=120

[Install]
WantedBy=default.target
"""


def test_find_drift_returns_empty_for_clean_unit():
    """find_drift returns [] when all required directives are present."""
    mod = _load_checker()
    assert mod.find_drift(_CLEAN_UNIT) == []


def test_find_drift_detects_missing_mem0_telemetry():
    """find_drift returns ['Environment=MEM0_TELEMETRY=false'] when line is absent."""
    mod = _load_checker()
    drift = mod.find_drift(_MISSING_MEM0_UNIT)
    assert "Environment=MEM0_TELEMETRY=false" in drift


def test_find_drift_treats_commented_line_as_missing():
    """A commented-out directive still counts as missing (non-comment match required)."""
    mod = _load_checker()
    drift = mod.find_drift(_COMMENTED_MEM0_UNIT)
    assert "Environment=MEM0_TELEMETRY=false" in drift


def test_find_drift_does_not_report_present_watchdog():
    """WatchdogSec=120 present and uncommented is not flagged."""
    mod = _load_checker()
    drift = mod.find_drift(_CLEAN_UNIT)
    assert "WatchdogSec=120" not in drift


# ---------------------------------------------------------------------------
# find_drift tests: restart-relevant EXACT directives (A1)
# ---------------------------------------------------------------------------

_MISSING_RESTART_DIRECTIVES_UNIT = """\
[Unit]
Description=Drifted Service Missing Restart Directives

[Service]
Type=notify
Environment=MEM0_TELEMETRY=false
WatchdogSec=120
ExecStartPre=/usr/bin/python3 /repo/scripts/falkordb_aof_gate.py --compose-file /repo/fused-memory/docker/docker-compose.yml
ExecStopPost=-/repo/scripts/stop-socket-unless-restarting.sh %n

[Install]
WantedBy=default.target
"""

# The pre-fix restart shape: a backoff cap declared with a floor but no steps.
# systemd parses RestartMaxDelaySec=, logs "Service has RestartMaxDelaySec= but
# no RestartSteps= setting. Ignoring." at unit load, and discards the cap — so
# this unit's backoff never grows past RestartSec. Nothing in its text says so.
_MISSING_RESTART_STEPS_UNIT = """\
[Unit]
Description=Installed Fused Memory (cap declared, no steps)

[Service]
Type=notify
Environment=MEM0_TELEMETRY=false
WatchdogSec=120
ExecStartPre=/usr/bin/python3 /repo/scripts/falkordb_aof_gate.py --compose-file /repo/fused-memory/docker/docker-compose.yml
ExecStopPost=-/repo/scripts/stop-socket-unless-restarting.sh %n
Restart=on-failure
RestartSec=5
RestartMaxDelaySec=60
TimeoutStartSec=300
TimeoutStopSec=90

[Install]
WantedBy=default.target
"""

# A fully-populated [Service] except an injected divergence: TimeoutStopSec=45
# instead of the required TimeoutStopSec=90. Exact-match semantics mean a
# *different* value for the same key still counts as the required directive
# being absent.
_DIVERGENT_TIMEOUT_STOP_SEC_UNIT = """\
[Unit]
Description=Installed Fused Memory (divergent TimeoutStopSec)

[Service]
Type=notify
Environment=MEM0_TELEMETRY=false
WatchdogSec=120
ExecStartPre=/usr/bin/python3 /repo/scripts/falkordb_aof_gate.py --compose-file /repo/fused-memory/docker/docker-compose.yml
ExecStopPost=-/repo/scripts/stop-socket-unless-restarting.sh %n
Restart=on-failure
RestartSec=5
TimeoutStartSec=300
TimeoutStopSec=45

[Install]
WantedBy=default.target
"""


def test_find_drift_detects_missing_restart_directives():
    """find_drift flags all four restart-relevant directives when absent."""
    mod = _load_checker()
    drift = mod.find_drift(_MISSING_RESTART_DIRECTIVES_UNIT)
    assert "Restart=on-failure" in drift
    assert "RestartSec=5" in drift
    assert "TimeoutStartSec=300" in drift
    assert "TimeoutStopSec=90" in drift


def test_find_drift_detects_missing_restart_steps():
    """find_drift must flag a missing RestartSteps= on the INSTALLED host unit.

    Why the CHECKER has to know this directive, not just the template:
    scripts/setup-host.sh runs this checker against
    ~/.config/systemd/user/fused-memory.service, and --fix appends whatever it
    reports missing.  Fixing only scripts/fused-memory.service.template would
    leave the LIVE unit's RestartMaxDelaySec= inert — systemd parses the cap,
    warns, and discards it — while the drift check reported green.  That is the
    same silently-ignored-directive failure class this task exists to kill,
    merely relocated from the unit file to the installer.

    The fixture below is exactly the pre-fix shape: a cap declared with a floor
    and no steps to interpolate over.
    """
    mod = _load_checker()
    drift = mod.find_drift(_MISSING_RESTART_STEPS_UNIT)
    assert "RestartSteps=4" in drift, (
        "find_drift did not flag the absent RestartSteps=4 on a unit that "
        "declares RestartMaxDelaySec=60. setup-host.sh relies on this checker "
        "to carry the directive to the installed unit; without it the host's "
        "backoff cap stays inert while the drift check reports clean."
    )


def test_find_drift_detects_injected_timeout_stop_sec_divergence():
    """A divergent TimeoutStopSec value (45 vs required 90) is flagged as missing.

    Exact-match semantics: the required directive is the full string
    'TimeoutStopSec=90', so a unit carrying a *different* value for the same
    key still fails the check — the correct value is effectively absent.
    """
    mod = _load_checker()
    drift = mod.find_drift(_DIVERGENT_TIMEOUT_STOP_SEC_UNIT)
    assert "TimeoutStopSec=90" in drift


def test_find_drift_detects_missing_kill_mode():
    """An installed unit still on the default KillMode=control-group is drift (task 9493)."""
    mod = _load_checker()
    unit = _CLEAN_UNIT.replace("KillMode=mixed\n", "")
    assert mod.find_drift(unit) == ["KillMode=mixed"]


def test_find_drift_flags_a_control_group_kill_mode():
    """An explicit KillMode=control-group is drift too: membership is exact."""
    mod = _load_checker()
    unit = _CLEAN_UNIT.replace("KillMode=mixed", "KillMode=control-group")
    assert "KillMode=mixed" in mod.find_drift(unit)


def test_parity_checker_subprocess_exit_1_on_divergent_timeout_stop_sec(
    tmp_path: pathlib.Path,
):
    """The divergent-TimeoutStopSec unit yields exit code 1 through the real CLI.

    Mirrors test_parity_checker_callable_as_subprocess's subprocess-boundary
    pattern, but for the injected TimeoutStopSec divergence case (A1c).
    """
    divergent = _write_unit(tmp_path, _DIVERGENT_TIMEOUT_STOP_SEC_UNIT, name="divergent.service")
    result = subprocess.run(
        [sys.executable, str(CHECKER_PATH), "--installed", str(divergent)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, (
        f"Expected exit 1 for divergent TimeoutStopSec unit; got {result.returncode}. "
        f"stderr: {result.stderr}"
    )


# ---------------------------------------------------------------------------
# Template parity test  (step-5 / step-6)
# ---------------------------------------------------------------------------


def test_template_satisfies_required_directives():
    """The committed template itself must pass find_drift (no missing safety switches).

    This is RED until Environment=MEM0_TELEMETRY=false is added to the template
    (step-6), because the template currently lacks that line.
    """
    mod = _load_checker()
    template_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    drift = mod.find_drift(template_text)
    assert drift == [], (
        f"scripts/fused-memory.service.template is missing host-invariant safety "
        f"directives: {drift}. Add them to the template [Service] section."
    )


# ---------------------------------------------------------------------------
# fix_unit_text tests  (step-7 / step-8)
# ---------------------------------------------------------------------------

_DRIFTED_WITH_HOST_SPECIFIC = """\
[Unit]
Description=Installed Fused Memory

[Service]
Type=notify
WatchdogSec=120
ExecStartPre=/usr/bin/python3 /repo/scripts/falkordb_aof_gate.py --compose-file /repo/fused-memory/docker/docker-compose.yml
ExecStopPost=-/repo/scripts/stop-socket-unless-restarting.sh %n
Environment=DASHBOARD_KNOWN_PROJECT_ROOTS=/home/leo/src/dark-factory,/home/leo/src/other

[Install]
WantedBy=default.target
"""


def test_fix_unit_text_adds_every_missing_required_directive():
    """fix_unit_text appends each REQUIRED_SERVICE_DIRECTIVES entry [Service] lacks,
    so a newly required directive is covered without a test of its own."""
    mod = _load_checker()
    fixed = mod.fix_unit_text(_DRIFTED_WITH_HOST_SPECIFIC)
    service = mod.parse_unit_sections(fixed)["Service"]
    still_missing = [d for d in mod.REQUIRED_SERVICE_DIRECTIVES if d not in service]
    assert still_missing == []


def test_fix_unit_text_preserves_host_specific_line():
    """fix_unit_text must not remove the host-specific DASHBOARD_KNOWN_PROJECT_ROOTS."""
    mod = _load_checker()
    fixed = mod.fix_unit_text(_DRIFTED_WITH_HOST_SPECIFIC)
    assert (
        "Environment=DASHBOARD_KNOWN_PROJECT_ROOTS=/home/leo/src/dark-factory,/home/leo/src/other"
        in fixed
    )


def test_fix_unit_text_is_idempotent():
    """Applying fix_unit_text twice must not duplicate the appended directive."""
    mod = _load_checker()
    once = mod.fix_unit_text(_DRIFTED_WITH_HOST_SPECIFIC)
    twice = mod.fix_unit_text(once)
    assert once == twice


# ---------------------------------------------------------------------------
# find_drift / fix_unit_text tests: ExecStartPre presence (A2)
# ---------------------------------------------------------------------------

_ALL_EXACT_NO_EXECSTARTPRE_UNIT = """\
[Unit]
Description=All Exact Directives Present, No ExecStartPre

[Service]
Type=notify
Environment=MEM0_TELEMETRY=false
WatchdogSec=120
Restart=on-failure
RestartSec=5
RestartSteps=4
TimeoutStartSec=300
KillMode=mixed
TimeoutStopSec=90

[Install]
WantedBy=default.target
"""


def test_find_drift_flags_missing_execstartpre():
    """find_drift flags 'ExecStartPre=' as missing when no [Service] line has that prefix.

    RED until find_drift gains a required_prefixes parameter — today it only
    checks REQUIRED_SERVICE_DIRECTIVES via exact membership, so a unit that
    satisfies every exact directive but lacks any ExecStartPre= line is
    (incorrectly) reported as fully clean.
    """
    mod = _load_checker()
    drift = mod.find_drift(_ALL_EXACT_NO_EXECSTARTPRE_UNIT)
    assert "ExecStartPre=" in drift


def test_find_drift_does_not_flag_present_execstartpre():
    """find_drift does not flag 'ExecStartPre=' when a matching-prefix line is present."""
    mod = _load_checker()
    drift = mod.find_drift(_CLEAN_UNIT)
    assert "ExecStartPre=" not in drift


def test_fix_unit_text_never_synthesizes_bare_execstartpre():
    """fix_unit_text appends the missing EXACT directives but never a bare 'ExecStartPre=' line.

    A host-specific prefix value (e.g. carrying __REPO_ROOT__ or
    /home/leo/bin paths) cannot be synthesized by --fix — only its presence
    can be checked, never its correct value guessed. Exercised against a unit
    missing BOTH ExecStartPre and the exact directives.
    """
    mod = _load_checker()
    fixed = mod.fix_unit_text(_MISSING_MEM0_UNIT)
    sections = mod.parse_unit_sections(fixed)
    assert "Environment=MEM0_TELEMETRY=false" in sections["Service"]
    assert "Restart=on-failure" in sections["Service"]
    assert "RestartSec=5" in sections["Service"]
    assert "TimeoutStartSec=300" in sections["Service"]
    assert "TimeoutStopSec=90" in sections["Service"]
    assert not any(line.startswith("ExecStartPre=") for line in sections["Service"]), (
        "fix_unit_text must never synthesize an ExecStartPre= line (host-specific value)"
    )


# ---------------------------------------------------------------------------
# find_drift tests: the backing stores come up only through the AOF gate (task 6330)
# ---------------------------------------------------------------------------

_BARE_COMPOSE_UP_LINE = (
    "ExecStartPre=/usr/bin/docker compose -f /repo/fused-memory/docker/docker-compose.yml "
    "up -d falkordb qdrant"
)
_GATE_LINE = (
    "ExecStartPre=/usr/bin/python3 /repo/scripts/falkordb_aof_gate.py "
    "--compose-file /repo/fused-memory/docker/docker-compose.yml"
)
_BARE_COMPOSE_UP_UNIT = _CLEAN_UNIT.replace(_GATE_LINE, _BARE_COMPOSE_UP_LINE)
_GATE_PLUS_BARE_COMPOSE_UP_UNIT = _CLEAN_UNIT.replace(_GATE_LINE, f"{_GATE_LINE}\n{_BARE_COMPOSE_UP_LINE}")
_EMBEDDER_UP_ARGS = "up -d --pull=never --no-deps embedder"
_EMBEDDER_UP_LINE = (
    "ExecStartPre=-/usr/bin/timeout 10 /usr/bin/docker compose "
    f"-f /repo/fused-memory/docker/docker-compose.yml {_EMBEDDER_UP_ARGS}"
)
_COMPOSE_FILE = REPO_ROOT / "fused-memory" / "docker" / "docker-compose.yml"
# The compose keys that make `up <service>` start another service too.
_COMPOSE_DEPENDENCY_KEYS = ("depends_on", "links", "volumes_from")


def test_find_drift_flags_a_unit_that_brings_the_stores_up_without_the_aof_gate():
    mod = _load_checker()
    assert _GATE_LINE in _CLEAN_UNIT

    drift = mod.find_drift(_BARE_COMPOSE_UP_UNIT)

    assert drift == [mod.AOF_GATE_DRIFT, mod.BARE_COMPOSE_UP_DRIFT]


def test_find_drift_flags_a_bare_compose_up_beside_the_gate():
    mod = _load_checker()

    assert mod.find_drift(_GATE_PLUS_BARE_COMPOSE_UP_UNIT) == [mod.BARE_COMPOSE_UP_DRIFT]


def test_find_drift_accepts_an_embedder_only_compose_up_beside_the_gate():
    mod = _load_checker()

    unit = _CLEAN_UNIT.replace(_GATE_LINE, f"{_GATE_LINE}\n{_EMBEDDER_UP_LINE}")

    assert mod.find_drift(unit) == []


@pytest.mark.parametrize(
    "compose_up_args",
    ["up -d", "up -d embedder falkordb", "up -d qdrant", "up -d --pull never embedder"],
)
def test_find_drift_flags_any_compose_up_beyond_the_ungated_services(compose_up_args: str):
    mod = _load_checker()
    compose_up_line = _EMBEDDER_UP_LINE.replace(_EMBEDDER_UP_ARGS, compose_up_args)
    assert compose_up_line != _EMBEDDER_UP_LINE

    unit = _CLEAN_UNIT.replace(_GATE_LINE, f"{_GATE_LINE}\n{compose_up_line}")

    assert mod.find_drift(unit) == [mod.BARE_COMPOSE_UP_DRIFT]


def test_compose_up_bypasses_aof_gate_reads_only_ungated_services():
    mod = _load_checker()

    assert mod.compose_up_bypasses_aof_gate(_EMBEDDER_UP_LINE) is False
    assert mod.compose_up_bypasses_aof_gate(_BARE_COMPOSE_UP_LINE) is True
    assert mod.compose_up_bypasses_aof_gate(_GATE_LINE) is False


def test_every_ungated_compose_service_starts_alone():
    mod = _load_checker()
    services = yaml.safe_load(_COMPOSE_FILE.read_text(encoding="utf-8"))["services"]

    for name in mod.UNGATED_COMPOSE_SERVICES:
        service = services[name]
        assert not set(_COMPOSE_DEPENDENCY_KEYS) & service.keys(), (name, service)
        assert not str(service.get("network_mode", "")).startswith("service:"), (name, service)


def test_main_names_the_flagged_compose_up_line_and_the_services_read_from_it(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    mod = _load_checker()
    compose_up_line = _EMBEDDER_UP_LINE.replace(_EMBEDDER_UP_ARGS, "up -d --wait-timeout 30 embedder")
    installed = _write_unit(tmp_path, _CLEAN_UNIT.replace(_GATE_LINE, f"{_GATE_LINE}\n{compose_up_line}"))

    rc = mod.main(["--installed", str(installed)])

    assert rc == 1
    out = _untagged(capsys.readouterr().out)
    assert f"  - {mod.BARE_COMPOSE_UP_DRIFT}\n      {compose_up_line}\n" in out
    assert "      read as services: ['30', 'embedder']" in out


def test_fix_never_synthesizes_the_aof_gate_and_reports_it_as_residual_drift(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture,
):
    mod = _load_checker()
    installed = _write_unit(tmp_path, _BARE_COMPOSE_UP_UNIT)

    rc = mod.main(["--installed", str(installed), "--fix"])

    assert rc == 1
    assert installed.read_text(encoding="utf-8") == _BARE_COMPOSE_UP_UNIT
    combined = "".join(capsys.readouterr())
    assert mod.AOF_GATE_DRIFT in combined and mod.BARE_COMPOSE_UP_DRIFT in combined


# ---------------------------------------------------------------------------
# main(argv) CLI tests  (step-9 / step-10)
# ---------------------------------------------------------------------------


def _write_unit(tmp_path: pathlib.Path, content: str, name: str = "fused-memory.service") -> pathlib.Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_main_returns_0_on_parity(tmp_path: pathlib.Path):
    """main() returns 0 when the installed unit has all required directives."""
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    rc = mod.main(["--installed", str(installed)])
    assert rc == 0


def test_main_returns_1_on_drift(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture):
    """main() returns 1 and prints missing directives when the unit has drift."""
    mod = _load_checker()
    installed = _write_unit(tmp_path, _MISSING_MEM0_UNIT)
    rc = mod.main(["--installed", str(installed)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "MEM0_TELEMETRY" in captured.out or "MEM0_TELEMETRY" in captured.err


def test_main_returns_2_when_installed_absent(tmp_path: pathlib.Path):
    """main() returns 2 when the installed unit file does not exist."""
    mod = _load_checker()
    missing = tmp_path / "nonexistent.service"
    rc = mod.main(["--installed", str(missing)])
    assert rc == 2


def test_main_fix_rewrites_file(tmp_path: pathlib.Path):
    """main(--fix) rewrites the installed unit to add missing directives."""
    mod = _load_checker()
    installed = _write_unit(tmp_path, _DRIFTED_WITH_HOST_SPECIFIC)
    rc = mod.main(["--installed", str(installed), "--fix"])
    # After --fix the unit must have parity
    fixed_text = installed.read_text(encoding="utf-8")
    sections = mod.parse_unit_sections(fixed_text)
    assert "Environment=MEM0_TELEMETRY=false" in sections["Service"]
    assert rc == 0


def test_main_fix_calls_daemon_reload(tmp_path: pathlib.Path):
    """main(--fix) on a drifted unit issues exactly one `systemctl --user daemon-reload`.

    Observed at the process boundary through this module's recording
    `systemctl` stub, not by patching the checker.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _DRIFTED_WITH_HOST_SPECIFIC)
    mod.main(["--installed", str(installed), "--fix"])
    assert systemctl_calls(tmp_path) == [["--user", "daemon-reload"]]


def test_main_fix_survives_a_failing_daemon_reload_with_tagged_warning(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """A failing reload is reported, tagged line by line, and does not change the verdict.

    The stub's multi-line stderr is foreign text the checker interpolates into
    its warning, so every physical line of it must still carry the log tag.
    """
    mod = _load_checker()
    write_stub(
        stub_bin_dir(tmp_path),
        "systemctl",
        "printf 'first failure line\\nsecond failure line\\n' >&2\nexit 5\n",
    )
    installed = _write_unit(tmp_path, _DRIFTED_WITH_HOST_SPECIFIC)

    rc = mod.main(["--installed", str(installed), "--fix"])

    err = capsys.readouterr().err
    assert rc == 0, err
    err_lines = [line for line in err.splitlines() if line.strip()]
    assert all(line.startswith(f"[{mod.LOG_TAG}]") for line in err_lines), err
    assert any(
        "[warn] systemctl --user daemon-reload failed (exit 5)" in line
        for line in err_lines
    ), err
    assert any(line.endswith("second failure line") for line in err_lines), err


def test_main_fix_is_silent_when_systemctl_is_absent(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """With no `systemctl` on PATH, --fix still succeeds and says nothing about the reload."""
    mod = _load_checker()
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    installed = _write_unit(tmp_path, _DRIFTED_WITH_HOST_SPECIFIC)

    rc = mod.main(["--installed", str(installed), "--fix"])

    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "systemctl" not in captured.out + captured.err


# ---------------------------------------------------------------------------
# The DROP-IN layer  (step-1 / step-2)
# ---------------------------------------------------------------------------
#
# `systemctl --user edit` never modifies the unit file; it writes
# `<unit>.d/override.conf` beside it, and systemd merges that OVER the unit at
# load time. So this checker's whole-line membership test can find every
# required directive present while the EFFECTIVE configuration is not the one
# it just certified.
#
# This is the LAST drop-in-blind member of the check_*_unit_parity.py family:
# the dashboard, orchestrator and lms checkers all consult
# systemd_unit_parity.find_dropins already. Structural difference handled here:
# this checker takes `--installed <FILE>`, not `--installed-dir`, so the
# drop-in directory is derived from the file path as
# `installed.parent / f"{installed.name}.d"`.
#
# Nothing below touches ~/.config/systemd/user: every unit is written into a
# bare tmp_path and the drop-ins are planted beside it.

# A drop-in redeclaring ONE directive. Deliberately a directive the checker
# also requires (WatchdogSec), at a DIFFERENT value: that is the shape in
# which the unit file passes every check while the running service does not
# have the value the check certified.
_FM_DROPIN = "[Service]\nWatchdogSec=600\n"


def _plant_fm_dropin(
    installed: pathlib.Path, name: str, text: str
) -> pathlib.Path:
    """Write a drop-in under ``<installed>.d/``, beside the installed unit.

    Modelled on tests/scripts/test_check_lms_unit_parity.py::_plant_dropin, but
    keyed off the ``--installed`` FILE path rather than an installed-DIR,
    because that is this checker's CLI shape. The directory name systemd looks
    for is the unit's FILE NAME plus ``.d``, so it is built from
    ``installed.name`` and not from a hardcoded unit name — which keeps the
    helper usable with the suite's ``_write_unit(..., name=...)`` variants.
    """
    dropin_dir = installed.parent / f"{installed.name}.d"
    dropin_dir.mkdir(parents=True, exist_ok=True)
    dropin = dropin_dir / name
    dropin.write_text(text, encoding="utf-8")
    return dropin


def _untagged(out: str) -> str:
    """Strip the ``[fused_memory_unit_parity] `` prefix from every line.

    Needed because LOG_TAG contains the word "parity". Asserting that the
    checker did NOT claim parity has to look at what it SAID, not at how it
    labelled itself — a bare ``"parity" not in out`` is unsatisfiable on any
    line this checker emits, so it would assert nothing about the verdict.
    """
    return "\n".join(
        line.removeprefix(f"[{LOG_TAG}] ") for line in out.splitlines()
    )


def test_a_dropin_over_a_clean_unit_is_not_parity(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """A unit at full directive parity plus a drop-in must NOT report parity.

    This is the behavioural claim the workstream rests on. The unit FILE is at
    parity — find_drift has genuinely nothing to say — while the EFFECTIVE
    configuration is not, because systemd merges the drop-in over it at load
    time. Reporting `[ok] ... parity` here would be a green claim covering
    exactly the configuration that is not running.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    dropin = _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)

    # Precondition: the file layer genuinely has nothing to report, so the
    # exit 1 below can only be coming from the drop-in.
    assert mod.find_drift(_CLEAN_UNIT) == []

    rc = mod.main(["--installed", str(installed)])

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert rc == 1, out
    assert "[override]" in out
    assert str(dropin) in out
    # Checked against the UNTAGGED text: LOG_TAG is literally
    # "fused_memory_unit_parity", so a bare `"parity" not in out` can never
    # pass and would be testing the tag rather than the verdict.
    assert "[ok]" not in _untagged(out)
    assert "parity" not in _untagged(out)


def test_every_applying_fm_dropin_is_named_by_path(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """EVERY applying drop-in is named by path — not a count, not just the first.

    systemd merges all of them, so a report naming one leaves the operator
    fixing half the problem and re-running into the same red.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    first = _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)
    second = _plant_fm_dropin(
        installed, "20-limits.conf", "[Service]\nTimeoutStartSec=60\n"
    )

    rc = mod.main(["--installed", str(installed)])

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert rc == 1, out
    assert str(first) in out
    assert str(second) in out


def test_fm_dropin_report_is_worded_apart_from_drift(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """The [override] block is not phrased as a directive diff.

    Mirrors tests/scripts/test_check_lms_unit_parity.py::
    test_dropin_report_is_worded_apart_from_drift, for the same reason: the
    required directives all MATCHED, so an operator sent hunting for a
    directive diff that does not exist wastes the trip. The block must say what
    was actually not established — the EFFECTIVE configuration — and must name
    how to inspect the merged result.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)

    mod.main(["--installed", str(installed)])

    captured = capsys.readouterr()
    out = captured.out + captured.err
    override_lines = [line for line in out.splitlines() if "[override]" in line]
    assert override_lines, out

    override_text = "\n".join(override_lines)
    assert "EFFECTIVE" in override_text
    assert "systemctl --user cat" in override_text
    # The required directives DID all match, so nothing may be reported as a
    # missing-directive difference.
    assert "[drift]" not in out


def test_fm_override_report_carries_the_log_tag_on_every_physical_line(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """The multi-line [override] block leaves no untagged physical line.

    The LOG_TAG contract below is load-bearing for setup-host.sh's gate, which
    reads tag ABSENCE as "the checker did not run". A multi-line override block
    naming one path per line is exactly the shape that breaks a logger which
    prefixes once per call, so the contract is re-asserted on THIS path rather
    than assumed to carry over from the drift path.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)
    _plant_fm_dropin(installed, "20-limits.conf", "[Service]\nTimeoutStartSec=60\n")

    rc = mod.main(["--installed", str(installed)])

    captured = capsys.readouterr()
    assert rc == 1, f"{captured.out}\n{captured.err}"
    assert captured.out.strip(), "The checker must report something."
    for line in (captured.out + captured.err).splitlines():
        if not line.strip():
            continue
        assert line.startswith(f"[{mod.LOG_TAG}]"), f"Untagged output line: {line!r}"


def test_a_non_conf_file_in_the_dropin_dir_is_not_an_override(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """A stray non-``.conf`` file in the ``.d/`` dir is not an override.

    systemd only merges ``*.conf`` there, so counting an ``override.conf.bak``
    would report an override that has no effect at all — and an operator sent
    to remove a file systemd never read learns to distrust the report. Pins
    that the shared find_dropins' ``.conf``-only rule is what is in force here,
    rather than a bare "the directory exists" test.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    _plant_fm_dropin(installed, "override.conf.bak", _FM_DROPIN)

    rc = mod.main(["--installed", str(installed)])

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert rc == 0, out
    assert "[ok]" in out
    assert "parity" in out
    assert "[override]" not in out


# ---------------------------------------------------------------------------
# --fix must not launder an override into a green verdict  (step-3 / step-4)
# ---------------------------------------------------------------------------
#
# The sharper half of the drop-in workstream. --fix APPENDS missing directives
# and then reports; if it reported 0 while a drop-in silently overrode the
# values it had just written, the checker would have MANUFACTURED the
# reassurance — an operator watching it "repair" a unit whose effective
# configuration is still not the committed one.
#
# The three tests below also fix the shape of the remedy: repair what can be
# repaired, refuse to call the result parity, and never touch the drop-in.


def test_fix_does_not_report_success_while_an_override_applies(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """--fix repairs the unit, reports the override, and still returns 1.

    Both halves are the point. --fix legitimately appends the directives it
    can synthesize — refusing to repair because an override exists would make
    the drop-in block a repair, which it is not. And it must still decline to
    report success, because what it wrote is not what would run.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _DRIFTED_WITH_HOST_SPECIFIC)
    _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)

    # Precondition: WITHOUT the drop-in this exact input returns 0 — pinned by
    # ::test_main_fix_rewrites_file. So a 1 below is the drop-in's doing.
    assert "Environment=MEM0_TELEMETRY=false" in mod.find_drift(
        _DRIFTED_WITH_HOST_SPECIFIC
    )

    rc = mod.main(["--installed", str(installed), "--fix"])

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert rc == 1, out
    assert "[override]" in out

    # The fix still did its job: the missing directive is now in [Service].
    sections = mod.parse_unit_sections(installed.read_text(encoding="utf-8"))
    assert "Environment=MEM0_TELEMETRY=false" in sections["Service"]


def test_fix_on_a_clean_unit_with_an_override_still_returns_1(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """No directive drift + a drop-in + --fix => 1, and the unit file is untouched.

    There was nothing for --fix to append, and a drop-in is not something it
    may resolve: it lives in a DIFFERENT FILE, and this checker is read-only
    about those by design. So the unit file must come back byte-identical —
    "--fix ran" is not licence to rewrite a file that had nothing wrong with
    it — while the verdict is still not parity.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _CLEAN_UNIT)
    _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)
    before = installed.read_bytes()

    rc = mod.main(["--installed", str(installed), "--fix"])

    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert rc == 1, out
    assert "[override]" in out
    assert installed.read_bytes() == before


def test_fix_never_removes_a_dropin(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """Reporting an override never deletes it, even on the --fix path.

    Mirrors tests/scripts/test_check_lms_unit_parity.py::
    test_a_dropin_is_never_removed_by_the_checker and its recorded reason: the
    real observed drop-in was LOAD-BEARING (task 3750), so removing it would
    have broken exactly the thing the check exists to protect. Removal has a
    correct owner with preconditions
    (scripts/remove-lms-arm-worktree-dropin.sh); a general-purpose parity
    checker has no business re-implementing them. Fail loud, do not "fix".

    A regression guard that passes on arrival, kept because it is what forbids
    the tempting wrong way to green the two tests above.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _DRIFTED_WITH_HOST_SPECIFIC)
    dropin = _plant_fm_dropin(installed, "10-override.conf", _FM_DROPIN)
    before = dropin.read_bytes()

    rc = mod.main(["--installed", str(installed), "--fix"])
    capsys.readouterr()

    assert rc == 1
    assert dropin.is_file()
    assert dropin.read_bytes() == before
    assert dropin.parent.is_dir()


# ---------------------------------------------------------------------------
# LOG_TAG contract  (task 3909)
# ---------------------------------------------------------------------------
#
# Modelled on the sibling pin at
# tests/scripts/test_check_dashboard_unit_parity.py::test_main_every_emitted_line_carries_the_log_tag.
#
# setup-host.sh's fused-memory gate believes an exit status only when the
# checker's own bracketed tag is present in the captured output. That test is
# CONCLUSIVE rather than heuristic only if EVERY emitted line carries the tag —
# an untagged continuation line is a line the gate cannot attribute, and a
# report whose tag it cannot find reads to the gate as "it did not run".


def test_main_every_emitted_line_carries_the_log_tag(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """Every printed line is prefixed with the log tag, INCLUDING continuations.

    Driven down the MULTI-LINE drift path on purpose. This checker's drift
    report is ONE print carrying a joined `  - {directive}` list:

        [drift] <path>: missing required directives:
          - Restart=on-failure
          - RestartSec=5

    so a tag prefixed only to the first physical line would leave every
    continuation untagged — and the "absence of the tag is conclusive" claim
    setup-host.sh's gate rests on would be false on the one path an operator
    most needs to trust.
    """
    mod = _load_checker()
    assert mod.LOG_TAG == "fused_memory_unit_parity"

    # Missing FIVE required directives — comfortably past one, so the report is
    # unambiguously multi-line and the continuation lines are exercised.
    installed = _write_unit(tmp_path, _MISSING_RESTART_DIRECTIVES_UNIT)
    rc = mod.main(["--installed", str(installed)])
    captured = capsys.readouterr()

    assert rc == 1, f"{captured.out}\n{captured.err}"
    assert captured.out.strip(), "The checker must report something."
    for line in (captured.out + captured.err).splitlines():
        if not line.strip():
            continue
        assert line.startswith(f"[{mod.LOG_TAG}]"), f"Untagged output line: {line!r}"


def test_log_tags_every_physical_line_of_a_multi_line_message(
    capsys: pytest.CaptureFixture,
):
    """`_log` itself splits and tags, rather than prefixing the message once.

    Pinned on the helper directly, not only through main(), because the
    invariant is a property of the helper: this checker interpolates FOREIGN
    text into its output (a captured `exc.stderr.decode()` in daemon_reload),
    whose shape no test of main() can enumerate. Tagging per physical line is
    what makes the invariant hold for text the checker did not author.
    """
    mod = _load_checker()

    mod._log("first\nsecond")
    out = capsys.readouterr().out

    assert out.splitlines() == [
        f"[{mod.LOG_TAG}] first",
        f"[{mod.LOG_TAG}] second",
    ], out


# ---------------------------------------------------------------------------
# CLI --fix residual (un-synthesizable prefix) tests  (amendment)
# ---------------------------------------------------------------------------


def test_main_fix_returns_1_when_execstartpre_unsynthesizable(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture,
):
    """main(--fix) returns 1 (not a false 0) when a host-specific prefix directive remains.

    _MISSING_MEM0_UNIT lacks every exact directive AND any ExecStartPre= line.
    --fix appends the exact directives but cannot synthesize the host-specific
    ExecStartPre value, so parity is NOT reached. The CLI must report the
    residual drift and exit 1 — matching what a follow-up plain verify would
    return — instead of falsely signalling parity with exit 0.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _MISSING_MEM0_UNIT)
    rc = mod.main(["--installed", str(installed), "--fix"])
    assert rc == 1
    combined = "".join(capsys.readouterr())
    assert "ExecStartPre=" in combined, (
        "The residual, un-synthesizable directive must be named in the output."
    )


def test_main_fix_appended_count_excludes_unsynthesizable_prefix(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture,
):
    """The '[fixed] Appended N' count reflects only the EXACT directives appended.

    find_drift(_MISSING_MEM0_UNIT) returns the missing exact directives PLUS
    every required-prefix miss (ExecStartPre=, ExecStopPost=), but
    fix_unit_text only appends the exact directives. The reported count must
    therefore be the exact-directive count, never the inflated len(drift).
    """
    mod = _load_checker()
    full_drift = mod.find_drift(_MISSING_MEM0_UNIT)
    exact_only = mod.find_drift(_MISSING_MEM0_UNIT, required_prefixes=())
    assert len(full_drift) == len(exact_only) + len(mod.REQUIRED_SERVICE_DIRECTIVE_PREFIXES)
    installed = _write_unit(tmp_path, _MISSING_MEM0_UNIT)
    mod.main(["--installed", str(installed), "--fix"])
    out = capsys.readouterr().out
    assert f"Appended {len(exact_only)} directive" in out
    assert f"Appended {len(full_drift)} directive" not in out


# ---------------------------------------------------------------------------
# CLI subprocess test  (step-11 / step-12)
# ---------------------------------------------------------------------------


def test_parity_checker_callable_as_subprocess(tmp_path: pathlib.Path):
    """The checker is invokable as a standalone subprocess.

    Validates the actual CLI entry point (the interface that setup-host.sh and
    operators use) by running it against tmp_path fixtures and asserting on
    exit codes rather than on source-text substrings.

    - Clean unit  → exit 0
    - Drifted unit → exit 1 and prints the missing directive to stdout
    """
    clean = _write_unit(tmp_path, _CLEAN_UNIT, name="clean.service")
    result_clean = subprocess.run(
        [sys.executable, str(CHECKER_PATH), "--installed", str(clean)],
        capture_output=True,
        text=True,
    )
    assert result_clean.returncode == 0, (
        f"Expected exit 0 for clean unit; got {result_clean.returncode}. "
        f"stderr: {result_clean.stderr}"
    )

    drifted = _write_unit(tmp_path, _MISSING_MEM0_UNIT, name="drifted.service")
    result_drifted = subprocess.run(
        [sys.executable, str(CHECKER_PATH), "--installed", str(drifted)],
        capture_output=True,
        text=True,
    )
    assert result_drifted.returncode == 1, (
        f"Expected exit 1 for drifted unit; got {result_drifted.returncode}. "
        f"stderr: {result_drifted.stderr}"
    )
    assert "MEM0_TELEMETRY" in result_drifted.stdout, (
        "Expected drift output to name the missing directive on stdout."
    )


# ---------------------------------------------------------------------------
# The parity GATE in setup-host.sh is wired so it can actually stop something
# ---------------------------------------------------------------------------
#
# Everything above tests the CHECKER. This group tests its WIRING — the block
# in scripts/setup-host.sh that runs it and decides what its exit status meant.
#
# The defect these pin: that block believed a bare exit status, and 2 is
# overloaded three ways — the checker's benign "not installed on this host",
# `python3` refusing to open a missing script, and argparse rejecting an
# unknown flag. So renaming the checker or one of its flags made the installer
# print a reassuring "not installed ... (skipping parity check)" and move on: a
# gate reporting green because it never ran, which is the exact silent-drift
# failure the checker exists to catch, reproduced one level up in its own
# wiring.
#
# Nothing here touches ~/.config/systemd/user or real systemd: REPO_ROOT and
# UNIT_DIR are tmp_path trees and `systemctl` is a PATH stub that exits 0.

# Anchored on the block's hoisted `_fm_parity_script=` assignment — CODE, and
# unique to this site — not on the section comment above it. A comment anchor
# turns a reworded comment or a fixed typo into a red CI run for no behavioural
# change, and it is the same line the structural sweep in
# test_check_dashboard_unit_parity.py keys on, so both share one anchor.
_GATE_START = "_fm_parity_script="
_GATE_END = "\nfi\n"

# The status is believed only when the checker's own tag is present — the same
# test the dashboard, orchestrator and lms gates apply, which the checker's
# LOG_TAG (task 3909) made available on this side too. Not line-anchored and
# not a regex in the gate itself: setup-host.sh uses bash's own
# `[[ "$out" != *'[fused_memory_unit_parity]'* ]]` containment test.
# Containment is safe here where a bare `[ok]` alternation was not, because no
# imposter emits this string — measured on both, below.
#
# test_gate_tag_appears_on_every_real_exit_path_and_neither_collision is the
# contract pin keeping the tag from drifting out from under the gate.
_REPORT_TAG = "[fused_memory_unit_parity]"


def _gate_repo(
    tmp_path: pathlib.Path,
    *,
    checker_body: str | None = None,
    with_checker: bool = True,
) -> pathlib.Path:
    """A tmp repo root holding the template and (optionally) the checker.

    The checker is copied from the real repo so the gate drives the real one;
    only the TREE is fake. ``systemd_unit_parity.py`` is copied BESIDE it: the
    checker imports ``find_dropins`` from that sibling by bare module name,
    which resolves off ``sys.path[0]`` — the executed script's own directory —
    so the sibling must be in the SAME fake ``scripts/`` dir or every gate test
    dies at import with a ModuleNotFoundError that looks nothing like the
    wiring under test. Same reason, same spelling, as
    tests/scripts/test_check_orchestrator_unit_parity.py's installer harness.
    """
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    (repo / "scripts" / "fused-memory.service.template").write_text(
        TEMPLATE_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    if with_checker:
        write_checker(
            repo,
            CHECKER_PATH.name,
            body=checker_body,
            siblings=("systemd_unit_parity.py",),
        )
    return repo


def _gate_unit_dir(
    tmp_path: pathlib.Path, *, content: str | None = None
) -> pathlib.Path:
    """A tmp UNIT_DIR, optionally holding an installed fused-memory.service."""
    unit_dir = tmp_path / "installed"
    unit_dir.mkdir(parents=True, exist_ok=True)
    if content is not None:
        (unit_dir / "fused-memory.service").write_text(content, encoding="utf-8")
    return unit_dir


def _run_gate(
    tmp_path: pathlib.Path, repo: pathlib.Path, unit_dir: pathlib.Path
) -> subprocess.CompletedProcess:
    return run_section(
        tmp_path,
        slice_section(_GATE_START, _GATE_END),
        repo_root=repo,
        unit_dir=unit_dir,
    )


# The argparse-shaped stub: exit 2, usage-shaped stderr, and no report marker —
# what renaming a flag in a future refactor would actually produce. The real
# flag spellings are kept because their bracketed tokens ([-h], [--fix]) are
# precisely what a LOOSE bracket match would misread as a report; this gate now
# tests containment of its own [fused_memory_unit_parity] tag, which the stub
# never emits.
_USAGE_ERROR_CHECKER = usage_error_checker(
    CHECKER_PATH.name,
    "[-h] [--installed INSTALLED] [--template TEMPLATE] [--fix]",
    "--installed",
)


def test_gate_tag_appears_on_every_real_exit_path_and_neither_collision(
    tmp_path: pathlib.Path,
):
    """CONTRACT PIN: the TAG the gate depends on, on every path that produced it.

    The gate believes a status only when the checker's own
    [fused_memory_unit_parity] tag is in the captured output.
    test_main_every_emitted_line_carries_the_log_tag pins that the checker puts
    it on every line it emits; this pins the other half — that the three REAL
    exit paths each emit something, and that NEITHER exit-2 imposter does.
    Together they make the gate's inference sound in both directions.

    A future change to the checker's output then fails as a legible
    contract-test failure, instead of silently wedging the installer's gate
    into permanent "it did not run".

    stdout and stderr are MERGED throughout, because the [skip] line and the
    drift trailer go to stderr — which is also why the gate captures 2>&1.
    """
    template = TEMPLATE_PATH.read_text(encoding="utf-8")

    def _merged(argv: list[str]) -> tuple[int, str]:
        result = subprocess.run(
            [sys.executable, *argv],
            capture_output=True,
            text=True,
        )
        return result.returncode, result.stdout + result.stderr

    # exit 0 — a unit that carries every required directive.
    parity = _write_unit(tmp_path, template, name="parity.service")
    rc, out = _merged([str(CHECKER_PATH), "--installed", str(parity)])
    assert rc == 0, out
    assert _REPORT_TAG in out, f"exit 0 emitted no tagged report:\n{out}"

    # exit 1 — a required directive removed.
    drifted = _write_unit(tmp_path, _MISSING_MEM0_UNIT, name="drifted.service")
    rc, out = _merged([str(CHECKER_PATH), "--installed", str(drifted)])
    assert rc == 1, out
    assert _REPORT_TAG in out, f"exit 1 emitted no tagged report:\n{out}"

    # exit 2 — the installed unit is absent.
    rc, out = _merged(
        [str(CHECKER_PATH), "--installed", str(tmp_path / "nonexistent.service")]
    )
    assert rc == 2, out
    assert _REPORT_TAG in out, f"exit 2 emitted no tagged report:\n{out}"

    # COLLISION 1 — argparse usage error also exits 2. Its output carries
    # bracketed tokens ([-h], [--fix]) and names the script, but neither is the
    # tag: `usage: check_fused_memory_unit_parity.py` carries no brackets around
    # the name, and the flag spellings are not it.
    rc, out = _merged([str(CHECKER_PATH), "--bogus"])
    assert rc == 2, out
    assert _REPORT_TAG not in out, (
        f"An argparse usage error must NOT look like a report:\n{out}"
    )

    # COLLISION 2 — python3 refusing to open a renamed/moved script also exits
    # 2. Its message carries `[Errno 2]` and the bare (bracket-free) path.
    rc, out = _merged([str(tmp_path / "check_fused_memory_unit_parity_RENAMED.py")])
    assert rc == 2, out
    assert _REPORT_TAG not in out, (
        f"A missing script must NOT look like a report:\n{out}"
    )


def test_gate_missing_checker_does_not_read_as_not_installed(
    tmp_path: pathlib.Path,
):
    """EXIT-CODE COLLISION: `python3 <missing script>` also exits 2.

    2 is the checker's benign "not installed on this host". If the checker were
    renamed or moved, python3's own 2 would land in that same branch and the
    gate would report the reassuring "skipping parity check" — telling the
    operator a check was skipped for a benign reason when in fact no check ran
    at all.
    """
    repo = _gate_repo(tmp_path, with_checker=False)
    unit_dir = _gate_unit_dir(
        tmp_path, content=TEMPLATE_PATH.read_text(encoding="utf-8")
    )

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, (
        "The gate is non-fatal — fail() only printfs, so it must not abort the "
        f"health-check section.\n{result.stdout}\n{result.stderr}"
    )
    assert "not installed at" not in result.stdout, (
        "A missing checker was reported as the benign 'not installed on this "
        f"host'.\n{result.stdout}"
    )
    assert "FAIL " in result.stdout, (
        f"A gate that did not run must say so loudly.\n{result.stdout}"
    )


def test_gate_usage_error_does_not_read_as_not_installed(tmp_path: pathlib.Path):
    """SAME COLLISION, second source: argparse exits 2 on any usage error.

    Simulated with a stub checker exiting 2 with argparse-shaped stderr and no
    report marker — what renaming a flag in a future refactor would produce.
    The marker, not the exit code, is what makes a status believable.
    """
    repo = _gate_repo(tmp_path, checker_body=_USAGE_ERROR_CHECKER)
    unit_dir = _gate_unit_dir(
        tmp_path, content=TEMPLATE_PATH.read_text(encoding="utf-8")
    )

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "not installed at" not in result.stdout, result.stdout
    assert "FAIL " in result.stdout, (
        f"A gate that did not run must say so loudly.\n{result.stdout}"
    )


# A checker that RAN and reported in the legacy marker vocabulary, exiting 0,
# but emits no tag — what reshaping or replacing the checker would produce.
# The bare `[ok]` is deliberate: it is precisely what the gate used to believe.
_UNTAGGED_OK_CHECKER = (
    "import sys\n"
    "print('[ok] parity — all required directives present.')\n"
    "sys.exit(0)\n"
)


def test_gate_untagged_report_is_not_believed(tmp_path: pathlib.Path):
    """A checker reporting WITHOUT the tag gets no verdict, even exiting 0.

    The failure this closes is not a renamed script or a rejected flag — both
    already covered — but a checker that was RESHAPED or REPLACED. Exit 0 plus
    a plausible-looking report is the most believable possible input, and it is
    still not evidence about this host unless the tag says which script
    produced it. The old marker alternation believed exactly this stub.
    """
    repo = _gate_repo(tmp_path, checker_body=_UNTAGGED_OK_CHECKER)
    unit_dir = _gate_unit_dir(
        tmp_path, content=TEMPLATE_PATH.read_text(encoding="utf-8")
    )

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "FAIL " in result.stdout, (
        f"An untagged report must not be believed.\n{result.stdout}"
    )
    assert "OK " not in result.stdout, (
        f"An untagged exit 0 was reported as a verdict.\n{result.stdout}"
    )
    assert "parity with template" not in result.stdout, result.stdout


def test_gate_reports_parity_when_the_installed_unit_matches(
    tmp_path: pathlib.Path,
):
    """Happy path — the fix must not degenerate into 'always report failure'."""
    repo = _gate_repo(tmp_path)
    unit_dir = _gate_unit_dir(
        tmp_path, content=TEMPLATE_PATH.read_text(encoding="utf-8")
    )

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "OK " in result.stdout, result.stdout
    assert "parity with template" in result.stdout, result.stdout
    assert "FAIL " not in result.stdout, result.stdout


def test_gate_reports_drift_when_a_required_directive_is_missing(
    tmp_path: pathlib.Path,
):
    """Real drift stays a DRIFT warning naming --fix — not a "did not run" fail."""
    repo = _gate_repo(tmp_path)
    unit_dir = _gate_unit_dir(tmp_path, content=_MISSING_MEM0_UNIT)

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "DRIFT detected" in result.stdout, result.stdout
    assert "--fix" in result.stdout, result.stdout
    assert "FAIL " not in result.stdout, (
        f"Drift is a real verdict from a gate that RAN.\n{result.stdout}"
    )


def test_gate_reports_skip_when_the_unit_is_genuinely_not_installed(
    tmp_path: pathlib.Path,
):
    """The benign branch must survive: a real exit 2 still reads as 'not installed'."""
    repo = _gate_repo(tmp_path)
    unit_dir = _gate_unit_dir(tmp_path)  # no fused-memory.service written

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "not installed at" in result.stdout, result.stdout
    assert "FAIL " not in result.stdout, (
        f"A genuine 'not installed' is a real verdict.\n{result.stdout}"
    )


def test_gate_reports_an_override_as_needing_manual_removal(
    tmp_path: pathlib.Path,
):
    """A drop-in override reaches the operator as needing MANUAL removal.

    The checker reports an override on exit 1, which the shared
    `_parity_verdict` classifier maps to the same `finding` token as drift. The
    gate's arm therefore has to cover both, and the two remedies are different:
    --fix appends directives to the unit FILE and can neither synthesize nor
    resolve an override living in a different one. An arm that names only
    `--fix` sends the operator to a command that cannot help, and — worse —
    implies the state is repairable when it is not.

    The false green this closes is the fourth assertion: before the checker
    consulted drop-ins at all, this exact host state produced
    `OK ... parity with template`.
    """
    repo = _gate_repo(tmp_path)
    unit_dir = _gate_unit_dir(
        tmp_path, content=TEMPLATE_PATH.read_text(encoding="utf-8")
    )
    dropin_dir = unit_dir / "fused-memory.service.d"
    dropin_dir.mkdir(parents=True, exist_ok=True)
    (dropin_dir / "10-override.conf").write_text(_FM_DROPIN, encoding="utf-8")

    result = _run_gate(tmp_path, repo, unit_dir)

    # (i) A post-install health check with nothing installing after it must
    # never `fail` — see the gate's own comment.
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "FAIL " not in result.stdout, (
        f"An override is a real verdict from a gate that RAN.\n{result.stdout}"
    )

    # (ii) The checker's own report is printed before classification, so the
    # operator can see WHICH file overrides the unit.
    assert "[fused_memory_unit_parity]" in result.stdout, result.stdout
    assert "[override]" in result.stdout, result.stdout
    assert str(dropin_dir / "10-override.conf") in result.stdout, result.stdout

    # (iii) The `finding` arm ran, and it says manual removal — not that --fix
    # resolves this.
    assert "WARN " in result.stdout, result.stdout
    warn_text = "\n".join(
        line for line in result.stdout.splitlines() if line.startswith("WARN ")
    )
    assert "manual removal" in warn_text, warn_text

    # (iv) The false green.
    assert "OK " not in result.stdout, result.stdout
    assert "parity with template" not in result.stdout, result.stdout


def test_gate_still_names_fix_for_plain_directive_drift(tmp_path: pathlib.Path):
    """Rewording the arm for overrides must stay ADDITIVE for plain drift.

    Not redundant with ::test_gate_reports_drift_when_a_required_directive_is_
    missing above. That test predates the override arm and asserts the tokens
    incidentally; this one states explicitly that they are a CONSTRAINT on the
    rewording, so an edit that drops `DRIFT detected` or `--fix` while widening
    the arm fails here with a reason attached rather than in a neighbouring
    test with none.

    The unit is drop-in free on purpose: this is the arm's OTHER input, and
    --fix genuinely is the remedy for it.

    What the pin does NOT say: that `DRIFT detected` must be the arm's whole
    headline. It is now a disjunction — "DRIFT detected or unverifiable state"
    — because the same arm also fires for a drop-in override, where nothing
    drifted and --fix cannot help; the two remedies are named UNDER their own
    conditions on the lines below it. The assertions here are TOKEN presence,
    which is the part that must survive any such rewording: an operator whose
    unit is genuinely missing a directive must still be told the word for what
    happened and the command that repairs it.
    """
    repo = _gate_repo(tmp_path)
    unit_dir = _gate_unit_dir(tmp_path, content=_MISSING_MEM0_UNIT)
    assert not (unit_dir / "fused-memory.service.d").exists()

    result = _run_gate(tmp_path, repo, unit_dir)

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "DRIFT detected" in result.stdout, result.stdout
    assert "--fix" in result.stdout, result.stdout


# ---------------------------------------------------------------------------
# ACCEPTANCE 3 — the checker, INCLUDING --fix, cannot undo the preservation
# (step-7)
# ---------------------------------------------------------------------------
# Task 4796 made setup-host.sh render this unit through
# scripts/render_systemd_unit.py so a host's extra
# DASHBOARD_KNOWN_PROJECT_ROOTS entries survive a re-provision. The obvious
# question is whether THIS checker then undoes it on the next run.
#
# It does not, and the reason is structural rather than incidental: the
# Environment= part of REQUIRED_SERVICE_DIRECTIVES is ENV_POLICY's required
# projection, EnvPolicy rejects a row that is both host-local and required (B5,
# plans/review-all-s25-scripts-instruments-prd.md D5), and fix_unit_text only
# APPENDS missing members of `required` — "Never removes or reorders any
# existing line". So (i) and (ii) below pass the moment they are written. They
# are REGRESSION GUARDS over a latent property, and (iii) is what makes B5
# load-bearing rather than decorative: it demonstrates that the hazard is real.
#
# THE HAZARD. Require `Environment=DASHBOARD_KNOWN_PROJECT_ROOTS=<repo_root>`
# and, on a correctly-preserved MULTI-root host, find_drift's exact WHOLE-LINE
# membership reports it missing — so --fix appends the single-root line after
# the last [Service] line, where systemd's LAST-WINS silently beats the
# preserved value. On the unit that governs reconciliation, and invisibly: the
# checker then exits 0.

_PRESERVED_NAME = "DASHBOARD_KNOWN_PROJECT_ROOTS"

# The nine project roots measured on this host, the value the old truncating
# `sed ... > "$UNIT_DIR/fused-memory.service"` collapsed to one on every
# re-run. Spelled here rather than imported from
# tests/scripts/test_render_systemd_unit.py: a test module importing another
# test module makes collection order load-bearing, and this is fixture data
# whose only contract is "more than one root, realistically shaped".
_MULTI_ROOTS = ",".join(
    f"/home/leo/src/{name}"
    for name in (
        "dark-factory",
        "reify",
        "autopilot-video",
        "autotrade",
        "know-live",
        "solar-challenge",
        "mission-control",
        "solar-challenge-platform",
        "pump-web-ui",
    )
)

_FM_REPO_ROOT = "/home/leo/src/dark-factory"
_FM_UV_PATH = "/home/leo/.local/bin/uv"


def _render_fused_unit(repo_root: str = _FM_REPO_ROOT) -> str:
    """The committed template rendered — through the REAL renderer's substitution."""
    import render_systemd_unit

    return render_systemd_unit.render_template(
        TEMPLATE_PATH.read_text(encoding="utf-8"),
        repo_root=repo_root,
        uv_path=_FM_UV_PATH,
    )


def _multi_root_unit(repo_root: str = _FM_REPO_ROOT) -> str:
    """A correctly-configured host's installed unit: rendered, then nine roots in.

    Built BY RENDERING rather than hand-written, so the fixture cannot drift
    into a shape the real installer would never produce — the multi-root line's
    real shape is the whole subject here.
    """
    text = _render_fused_unit(repo_root)
    single = f"Environment={_PRESERVED_NAME}={repo_root}"
    assert single in text, f"fixture anchor {single!r} not found in the rendered template"
    return text.replace(single, f"Environment={_PRESERVED_NAME}={_MULTI_ROOTS}")


def _known_roots_lines(text: str) -> list[str]:
    prefix = f"Environment={_PRESERVED_NAME}="
    return [line for line in text.splitlines() if line.strip().startswith(prefix)]


def test_checker_and_fix_leave_a_multi_root_unit_untouched(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
):
    """(i) BEHAVIOURAL: a correctly-preserved host sees neither drift nor a correction.

    Run BOTH ways against the same fixture, because they fail differently:
    a plain run that reported drift would send the operator to `--fix`, and a
    `--fix` run that rewrote or appended would re-clobber the value the
    installer had just preserved.
    """
    mod = _load_checker()
    installed = _write_unit(tmp_path, _multi_root_unit())
    before = installed.read_bytes()

    assert mod.main(["--installed", str(installed), "--template", str(TEMPLATE_PATH)]) == 0
    out = capsys.readouterr().out
    assert "[ok]" in out and "parity" in out, out

    assert (
        mod.main(
            ["--installed", str(installed), "--template", str(TEMPLATE_PATH), "--fix"]
        )
        == 0
    )
    capsys.readouterr()

    after = installed.read_text(encoding="utf-8")
    assert _known_roots_lines(after) == _known_roots_lines(
        _multi_root_unit()
    ), "--fix changed the preserved line"
    assert _MULTI_ROOTS in after, "--fix dropped this host's extra project roots"
    assert installed.read_bytes() == before, "--fix rewrote a unit that was at parity"
    assert mod.find_drift(after) == [], mod.find_drift(after)


def test_required_environment_directives_are_the_policy_projection():
    """(ii) The required Environment= lines are ENV_POLICY's fused-memory projection.

    So a host-local name cannot be among them: EnvPolicy rejects that row at
    import (B5), and (iii) shows why it must.
    """
    mod = _load_checker()
    required_env = [d for d in mod.REQUIRED_SERVICE_DIRECTIVES if d.startswith("Environment=")]

    assert required_env
    assert required_env == list(
        systemd_unit_parity.ENV_POLICY.required_directives(
            systemd_unit_parity.UnitFamily.FUSED_MEMORY
        )
    )


def test_a_required_known_project_roots_line_would_reclobber():
    """(iii) THE DEMONSTRATION that makes B5 load-bearing rather than decorative.

    An invariant nobody can see the point of gets deleted as pedantry. This runs
    the forbidden configuration and shows the damage.

    The hypothetical extension is passed through fix_unit_text's EXISTING
    `required` parameter rather than by mutating the module constant: monkeypatching
    a module-level tuple would leak into whatever ran next in the same process,
    and the parameter is the supported way to ask "what would this list do?".
    """
    mod = _load_checker()
    unit = _multi_root_unit()
    assert len(_known_roots_lines(unit)) == 1, "fixture should start with one line"

    single_root_line = f"Environment={_PRESERVED_NAME}={_FM_REPO_ROOT}"
    fixed = mod.fix_unit_text(
        unit,
        required=(*mod.REQUIRED_SERVICE_DIRECTIVES, single_root_line),
    )

    lines = _known_roots_lines(fixed)
    assert len(lines) == 2, (
        f"expected the hypothetical required line to be APPENDED alongside the "
        f"host's, found {len(lines)}: {lines}"
    )
    assert lines[0].strip() == f"Environment={_PRESERVED_NAME}={_MULTI_ROOTS}", lines
    assert lines[-1].strip() == single_root_line, (
        "the appended single-root line is not LAST, which is the only reason "
        f"this is a silent clobber under systemd's last-wins: {lines}"
    )

    # And the checker would then report the clobbered unit as being at parity,
    # which is what makes the loss invisible rather than merely bad.
    assert mod.find_drift(fixed, (*mod.REQUIRED_SERVICE_DIRECTIVES, single_root_line)) == []


# The SECOND anchor for the invariant above, and the reason it exists.
#
# B5 keeps every host-local ENV_POLICY row off the required list, and the
# renderer preserves exactly those rows. That is one END of the coupling. The
# other end — the one that makes a clobber DAMAGING rather than merely untidy,
# and one the table cannot know — is that fused_memory/models/scope.py reads the
# variable as reconciliation's project-root scope, and
# reconciliation/harness.py raises UnknownProjectError for anything outside it.
#
# Make the variable's row not host-local while scope.py still reads it and B5
# has nothing to reject: the table constructs, and the hazard is wide open again
# under a passing suite. So the invariant is pinned from BOTH ends.
#
# The VALUE lives in shared/src/shared/project_layout.py::KNOWN_PROJECT_ROOTS_ENV
# (task 6715), which scope.py imports. shared IS installed in the
# `uv run --project shared` environment tests/scripts/ runs under, so the value
# is read by import. scope.py is still read by `ast`, NOT by import, and that is
# measured rather than stylistic: `uv run --project shared python -c 'import
# fused_memory'` raises ModuleNotFoundError (scripts/orchestrator.yaml's
# test_command), so an import-based guard would fail at COLLECTION with an
# error bearing no resemblance to the invariant under test.

_SCOPE_PATH = (
    REPO_ROOT / "fused-memory" / "src" / "fused_memory" / "models" / "scope.py"
)


def _scope_imports_known_project_roots_env_from_shared() -> bool:
    """Whether scope.py binds ``KNOWN_PROJECT_ROOTS_ENV`` from ``shared.project_layout``."""
    tree = ast.parse(_SCOPE_PATH.read_text(encoding="utf-8"))
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "shared.project_layout"
        and any(
            alias.name == "KNOWN_PROJECT_ROOTS_ENV" and alias.asname is None
            for alias in node.names
        )
        for node in tree.body
    )


def _scope_known_project_roots_env() -> str | None:
    """The env-var name scope.py reads as reconciliation's project-root scope.

    Returns None unless scope.py still imports ``KNOWN_PROJECT_ROOTS_ENV`` from
    ``shared.project_layout`` and that is a non-empty str. Callers must treat
    None as a FAILURE rather than as "nothing to check": a rename or a move has
    to fail loudly here, not pass vacuously. That vacuity is the exact failure
    mode this guard exists to close.
    """
    if not _scope_imports_known_project_roots_env_from_shared():
        return None
    from shared.project_layout import KNOWN_PROJECT_ROOTS_ENV

    if isinstance(KNOWN_PROJECT_ROOTS_ENV, str) and KNOWN_PROJECT_ROOTS_ENV:
        return KNOWN_PROJECT_ROOTS_ENV
    return None


def test_scope_known_project_roots_env_is_readable_from_source():
    """The ast read finds a non-empty str, so the two guards below cannot go vacuous.

    Asserted separately from the invariants it feeds because the failure modes
    are different and want different messages: this one says "the helper can no
    longer see the constant", the two below say "the constant is now in a place
    it must not be".
    """
    name = _scope_known_project_roots_env()
    assert isinstance(name, str) and name, (
        f"{_SCOPE_PATH} no longer imports KNOWN_PROJECT_ROOTS_ENV from "
        "shared.project_layout, or that constant is no longer a non-empty str. "
        "Without it the two guards below silently stop checking anything — "
        "repair the read rather than deleting them, and do NOT switch to "
        "importing fused_memory: it is not installed in the "
        "`uv run --project shared` environment this suite runs under."
    )


def test_scope_known_project_roots_env_is_disjoint_from_required_service_directives():
    """The CONSUMER's variable name is not on this checker's required list.

    Anchors B5 on the module that actually reads the variable, so it keeps
    meaning something even if the variable's ENV_POLICY row changes. Same
    hazard, stated from the other end: put this name on the required list and

      1. find_drift tests EXACT WHOLE-LINE membership, so on a host whose value
         differs from the committed one the required line reads as MISSING;
      2. --fix appends it after the LAST [Service] line;
      3. systemd applies Environment= in file order with LAST-WINS, so the
         appended line BEATS the host's;
      4. the checker reports parity and exits 0.

    The projects dropped from the set stop being known to reconciliation, and
    nothing reports it.
    """
    name = _scope_known_project_roots_env()
    assert isinstance(name, str) and name

    mod = _load_checker()
    required_env_vars = {
        directive[len("Environment=") :].split("=", 1)[0]
        for directive in mod.REQUIRED_SERVICE_DIRECTIVES
        if directive.startswith("Environment=")
        and "=" in directive[len("Environment=") :]
    }

    assert name not in required_env_vars, (
        f"{name} is read by {_SCOPE_PATH}::KNOWN_PROJECT_ROOTS_ENV as "
        "reconciliation's project-root scope AND exact-matched by "
        "REQUIRED_SERVICE_DIRECTIVES. On a host whose value differs from the "
        "committed one, find_drift reports the required line as missing, --fix "
        "APPENDS it after the last [Service] line, systemd's last-wins "
        "silently beats the host's value, and the checker then exits 0 — so "
        "projects silently stop being known to reconciliation "
        "(reconciliation/harness.py raises UnknownProjectError for a project "
        "outside the set). See "
        "test_a_required_known_project_roots_line_would_reclobber for the "
        "demonstration. The remedy for a host-local value is the renderer's "
        "preserve set, not this list."
    )


def test_scope_known_project_roots_env_is_actually_preserved_by_the_renderer():
    """The JOIN between the two anchors: the renderer still preserves what scope.py reads.

    This is what makes B5 non-vacuous for this variable. If its ENV_POLICY row
    stopped being host-local while scope.py went on reading it, B5 would have
    nothing to reject, and the hazard would be reopened under a passing suite.
    That state is precisely what goes red here.
    """
    import render_systemd_unit

    name = _scope_known_project_roots_env()
    assert isinstance(name, str) and name

    preserved = {
        preserved_name
        for spec in render_systemd_unit.UNITS.values()
        for preserved_name in spec.host_local_environment
    }

    assert name in preserved, (
        f"{name} is read by {_SCOPE_PATH}::KNOWN_PROJECT_ROOTS_ENV but no "
        f"render_systemd_unit.UNITS spec preserves it (preserved: "
        f"{sorted(preserved)}). Either a re-render now silently drops this "
        "host's reconciliation scope, or the variable moved and ENV_POLICY's "
        "host-local row now protects a name nothing reads."
    )


# ---------------------------------------------------------------------------
# setup-host.sh SECTION 4 renders through the renderer, not a redirect (step-9)
# ---------------------------------------------------------------------------
#
# ACCEPTANCE 1 and 2 at the INSTALLER layer, which is where the defect actually
# lives. Section 4 used to install this unit with
#
#     sed -e "s|__REPO_ROOT__|$REPO_ROOT|g" ... > "$UNIT_DIR/fused-memory.service"
#
# and the template renders DASHBOARD_KNOWN_PROJECT_ROOTS to a SINGLE root, so
# every re-run of the sanctioned install path collapsed this host's registered
# reconciliation scope — silently, because the post-install parity gate checks
# only host-invariant safety directives and cannot see this variable's value.
#
# These tests live in THIS module rather than in test_render_systemd_unit.py
# because running a setup-host.sh slice needs subprocess and a stubbed PATH,
# while that module's docstring pins "ALL FIXTURES ARE tmp_path OR IN-MEMORY
# STRINGS" and it contains zero subprocess calls. Same split task 4793 used for
# the dashboard's section-8 tests.
#
# Nothing here touches ~/.config/systemd/user or real systemd: REPO_ROOT and
# UNIT_DIR are tmp_path trees and `systemctl` is a PATH stub that exits 0 while
# RECORDING its argv — which is how "was fused-memory enabled?" is OBSERVED
# rather than assumed.

# Anchored on the block's hoisted `_fm_render_script=` assignment — CODE, and
# unique to this site — for the same reason _GATE_START is: a comment anchor
# turns a reworded comment into a red CI run for no behavioural change. Mirrors
# section 8's `_dash_render_script=`.
_RENDER_START = "_fm_render_script="
_RENDER_END = "\nfi\n"
# The slice must run THROUGH the systemctl block, whose closing `fi` is not the
# first one after the start (the render if/elif/else chain closes first). This
# third anchor moves the end search past it — the same construct section 8's
# slice uses.
_RENDER_END_AFTER = 'if [ "$_fm_rendered"'

_FM_SERVICE = "fused-memory.service"

# A renderer that RAN and refused. Tagged the way the real one tags, so the
# assertion that the section reported the failure is not satisfied by the stub
# merely existing.
_FAILING_FM_RENDERER = (
    "import sys\n"
    "sys.stderr.write('[fused_memory_unit_render] FAILED: cannot read template\\n')\n"
    "sys.exit(1)\n"
)


def _section_4_repo(tmp_path: pathlib.Path, *, with_renderer: bool = True) -> pathlib.Path:
    """A tmp repo holding the template and (optionally) the REAL renderer.

    The renderer is copied from the repo rather than stubbed, so the slice
    drives the real preservation logic and only the TREE is fake. It imports
    systemd_unit_parity, so that sibling is copied too — the renderer's own
    docstring explains why that dependency went DOWN into a shared module
    instead of sideways into a checker.
    """
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    for name in ("fused-memory.service.template", "fused-memory.socket.template"):
        (repo / "scripts" / name).write_text(
            (REPO_ROOT / "scripts" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    if with_renderer:
        for name in ("render_systemd_unit.py", "systemd_unit_parity.py"):
            (repo / "scripts" / name).write_text(
                (REPO_ROOT / "scripts" / name).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
    return repo


def _run_section_4(
    tmp_path: pathlib.Path, repo: pathlib.Path, unit_dir: pathlib.Path
) -> subprocess.CompletedProcess:
    """Run the section-4 slice. UV_PATH is assigned upstream in the real script."""
    return run_section(
        tmp_path,
        slice_section(_RENDER_START, _RENDER_END, end_after=_RENDER_END_AFTER),
        repo_root=repo,
        unit_dir=unit_dir,
        env_extra={"UV_PATH": "/usr/bin/uv"},
    )


def _fm_calls(tmp_path: pathlib.Path) -> list[list[str]]:
    """Every systemctl call naming the fused-memory unit.

    Filters on argv tokens, so `daemon-reload` — which names no unit — is
    deliberately NOT visible here. Assertions about it go through
    `systemctl_calls` directly; see `_verbs`.
    """
    return [
        argv
        for argv in systemctl_calls(tmp_path)
        if any(tok.startswith("fused-memory") for tok in argv)
    ]


def _verbs(tmp_path: pathlib.Path) -> list[str]:
    """The systemctl SUBCOMMAND of each call, in order.

    Every call in this section is `systemctl --user <verb> [unit]`, and the
    harness's stub logs `"$*"` — the arguments WITHOUT argv[0] — so the verb is
    the second recorded token. Named separately from `_fm_calls` because the
    verb that matters most here, `daemon-reload`, carries no unit name and is
    therefore invisible to a unit-token filter.
    """
    return [argv[1] for argv in systemctl_calls(tmp_path) if len(argv) > 1]


# Every verb that bounces the server. The restart is stop-then-start so the
# socket can take over port 8002 from a pre-socket process on first install.
_BOUNCE_VERBS = frozenset({"restart", "stop", "start"})


def _write_env(repo: pathlib.Path) -> pathlib.Path:
    """Create `fused-memory/.env`, the file section 4 gates the RESTART on.

    Without it `[ -f "$REPO_ROOT/fused-memory/.env" ]` is false and the
    destructive half of the section never runs — which would make every
    "the gate suppressed the restart" assertion vacuously true.
    """
    env = repo / "fused-memory" / ".env"
    env.parent.mkdir(parents=True, exist_ok=True)
    env.write_text("OPENAI_API_KEY=stub\n", encoding="utf-8")
    return env


def test_section_4_never_redirects_into_the_unit_file():
    """A redirect ANYWHERE in the block truncates the destination before python reads it.

    `python3 render.py ... > "$UNIT_DIR/fused-memory.service"` is the same defect
    one level up from the `sed >` it replaced: bash truncates the destination
    before python ever opens it, so the installed value is gone before it can be
    read and the tool preserves nothing while reporting success. The renderer
    OWNS the destination via --output; the slice must contain no redirect into
    it at all.
    """
    section = slice_section(_RENDER_START, _RENDER_END, end_after=_RENDER_END_AFTER)

    assert f'> "$UNIT_DIR/{_FM_SERVICE}"' not in section, section
    assert "--output" in section, (
        "section 4 does not hand the renderer --output, so it is not the "
        f"read-then-write path this task installs:\n{section}"
    )


def test_section_4_preserves_a_multi_root_installed_unit(tmp_path: pathlib.Path):
    """(a) ACCEPTANCE 1 at the installer layer: the reconciliation scope survives."""
    repo = _section_4_repo(tmp_path)
    unit_dir = _gate_unit_dir(tmp_path, content=_multi_root_unit("/old/root"))

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert result.returncode == 0, result.stderr
    text = (unit_dir / _FM_SERVICE).read_text(encoding="utf-8")
    assert _MULTI_ROOTS in text, (
        f"the re-render collapsed this host's project roots:\n{text}"
    )
    for name in ("PROJECT_ROOT", "CONFIG_PATH", "TASKMASTER_DIR"):
        prefix = f"Environment={name}="
        line = next(
            line for line in text.splitlines() if line.strip().startswith(prefix)
        )
        assert str(repo) in line, (
            f"{line!r} was preserved from the OLD checkout instead of being "
            f"re-derived at {repo}"
        )
    assert "__REPO_ROOT__" not in text and "__UV_PATH__" not in text, text


def test_section_4_greenfield_installs_and_enables(tmp_path: pathlib.Path):
    """(b) ACCEPTANCE 2: a host with no installed unit gets the committed default."""
    repo = _section_4_repo(tmp_path)
    unit_dir = _gate_unit_dir(tmp_path)

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert result.returncode == 0, result.stderr
    installed = unit_dir / _FM_SERVICE
    assert installed.is_file(), f"{_FM_SERVICE} was not rendered into {unit_dir}"
    text = installed.read_text(encoding="utf-8")
    assert f"Environment={_PRESERVED_NAME}={repo}" in text, text
    assert "__REPO_ROOT__" not in text and "__UV_PATH__" not in text, text
    assert "fused-memory" in enabled_units(tmp_path), enabled_units(tmp_path)


def test_section_4_missing_renderer_leaves_the_unit_alone(tmp_path: pathlib.Path):
    """(c) NO sed FALLBACK, and no systemctl on a unit that was not written.

    Rendering "the old way" when the renderer is missing looks like graceful
    degradation and is the opposite: it reinstates the exact truncating clobber
    this task removes, on the one path where nothing is left watching for it.
    Leaving the unit ALONE is the recoverable direction — stale-but-intact is
    fixable on the next run; de-registered-from-reconciliation is not noticed
    until projects start failing with UnknownProjectError.

    The systemctl assertion is the other half. `fail` in setup-host.sh is a
    printf, not an exit, so without the `_fm_rendered` flag the section would
    still reach `restart` — bouncing the server that backs the orchestrators,
    the dashboard and this session's own MCP tooling on the strength of an
    install that did not happen.

    `.env` IS CREATED HERE ON PURPOSE. `restart` is gated on it as well as on
    `_fm_rendered`, so without the file the "no restart" assertion would be
    satisfied by the wrong gate and would stay green even if `_fm_rendered` were
    deleted outright.

    ENABLE IS STILL EXPECTED. It is guarded on the unit FILE existing, not on
    `_fm_rendered` — this host has one, so it stays supervised. Gating `enable`
    on the flag would be a regression against the pre-4796 code, which enabled
    unconditionally; see the comment at that guard in setup-host.sh.
    """
    repo = _section_4_repo(tmp_path, with_renderer=False)
    _write_env(repo)
    unit_dir = _gate_unit_dir(tmp_path, content=_multi_root_unit("/old/root"))
    before = (unit_dir / _FM_SERVICE).read_bytes()

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert (unit_dir / _FM_SERVICE).read_bytes() == before, (
        "the missing-renderer path modified the installed unit"
    )
    assert "FAIL" in result.stdout + result.stderr, result.stdout + result.stderr
    assert not _BOUNCE_VERBS & set(_verbs(tmp_path)), (
        "a render that never happened restarted the server anyway: "
        f"{systemctl_calls(tmp_path)}"
    )
    assert "daemon-reload" in _verbs(tmp_path), systemctl_calls(tmp_path)
    assert "fused-memory" in enabled_units(tmp_path), (
        "a host that already HAS the unit must be left with it ENABLED even "
        f"when the render fails: {systemctl_calls(tmp_path)}"
    )


def test_section_4_render_failure_leaves_the_unit_alone(tmp_path: pathlib.Path):
    """(d) A renderer that RAN and refused must not fall through silently green.

    The `elif ...; then ok` construct's blind spot: with no else branch a failing
    render falls out of the chain with status 0 and the operator is told nothing
    about the unit that did not get written.

    `.env` present, for the reason given on the missing-renderer test above: it
    is what makes "no restart" an assertion about `_fm_rendered` rather than
    about a file the fixture happened not to create. `enable` is still expected
    — it is guarded on the unit existing, not on the flag.
    """
    repo = _section_4_repo(tmp_path)
    _write_env(repo)
    (repo / "scripts" / "render_systemd_unit.py").write_text(
        _FAILING_FM_RENDERER, encoding="utf-8"
    )
    unit_dir = _gate_unit_dir(tmp_path, content=_multi_root_unit("/old/root"))
    before = (unit_dir / _FM_SERVICE).read_bytes()

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert (unit_dir / _FM_SERVICE).read_bytes() == before, (
        "a refused render modified the installed unit"
    )
    assert "FAIL" in result.stdout + result.stderr, result.stdout + result.stderr
    assert not _BOUNCE_VERBS & set(_verbs(tmp_path)), (
        "a refused render restarted the server anyway: "
        f"{systemctl_calls(tmp_path)}"
    )
    assert "fused-memory" in enabled_units(tmp_path), systemctl_calls(tmp_path)


def test_section_4_restarts_when_the_render_succeeded_and_env_exists(
    tmp_path: pathlib.Path,
):
    """The POSITIVE half of the `_fm_rendered` gate: a real install DOES restart.

    Without this the three degraded-path tests above are all satisfied by a
    section that never restarts under any condition — "no restart on failure" is
    only meaningful next to "restart on success". This is also the only test that
    reaches the section's closing `ok` line.

    The restart is the destructive step, so it is asserted as EXACT argvs rather
    than substrings: a stop or start naming some other unit must not satisfy it.
    It is stop-then-start, not `restart`, because on a first install the old
    process still binds port 8002 and must release it before
    fused-memory.socket can take it.
    """
    repo = _section_4_repo(tmp_path)
    _write_env(repo)
    unit_dir = _gate_unit_dir(tmp_path, content=_multi_root_unit("/old/root"))

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert result.returncode == 0, result.stderr
    calls = systemctl_calls(tmp_path)
    bounce = [c for c in calls if c[1] in _BOUNCE_VERBS]
    assert bounce == [
        ["--user", "stop", "fused-memory"],
        ["--user", "start", "fused-memory.socket", "fused-memory"],
    ], calls
    assert ["--user", "daemon-reload"] in calls, calls
    assert "fused-memory" in enabled_units(tmp_path), calls
    # The render still preserved this host's roots on the way through.
    assert _MULTI_ROOTS in (unit_dir / _FM_SERVICE).read_text(encoding="utf-8")
    assert "installed and started" in result.stdout, result.stdout


def test_section_4_greenfield_without_env_does_not_restart(tmp_path: pathlib.Path):
    """A fresh host has no secrets yet: install and enable, but never start.

    Pins that the `.env` gate is still the one deciding whether the server is
    touched — the flag added by this task narrows that decision, it does not
    replace it.
    """
    repo = _section_4_repo(tmp_path)  # no fused-memory/.env
    unit_dir = _gate_unit_dir(tmp_path)

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert result.returncode == 0, result.stderr
    assert not _BOUNCE_VERBS & set(_verbs(tmp_path)), systemctl_calls(tmp_path)
    assert "fused-memory" in enabled_units(tmp_path), systemctl_calls(tmp_path)
    assert "WARN" in result.stdout, result.stdout


def test_section_4_bare_host_with_no_renderer_does_not_abort_the_installer(
    tmp_path: pathlib.Path,
):
    """The combination the `[ -f ... ]` enable guard exists for.

    Nothing to render FROM and nothing already installed, so there is no unit to
    enable. `systemctl --user enable` on a nonexistent unit exits non-zero on a
    real host, and under setup-host.sh's `set -e` that would abort the whole
    installer before every later section — the missing-renderer branch's own
    promise that "the sections below still run" would be false exactly when it
    is needed. The section must instead say so and keep going.

    The harness's `systemctl` stub always exits 0, so this cannot be asserted by
    watching the exit status of the enable itself; what is asserted is that the
    section took the `else` branch — no enable was attempted at all — and still
    finished cleanly.
    """
    repo = _section_4_repo(tmp_path, with_renderer=False)
    _write_env(repo)
    unit_dir = _gate_unit_dir(tmp_path)  # bare: no fused-memory.service

    result = _run_section_4(tmp_path, repo, unit_dir)

    assert result.returncode == 0, (
        f"the section aborted instead of continuing:\n{result.stderr}"
    )
    assert not (unit_dir / _FM_SERVICE).exists(), (
        "the missing-renderer path wrote a unit anyway"
    )
    assert _fm_calls(tmp_path) == [], (
        "there is no unit file, so nothing may be enabled or restarted: "
        f"{systemctl_calls(tmp_path)}"
    )
    assert "NOT enabled" in result.stdout, result.stdout
