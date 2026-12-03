"""Tests for the transcript retention sweep's systemd pair, its wrapper and its installer (task 5278).

Under test: scripts/install-transcript-retention-sweep-timer.sh, driven by
subprocess with `scripts/tests/conftest.py::fake_timer_systemctl` first on PATH; the
committed transcript-retention-sweep.{service,timer}, read through
`scripts/tests/conftest.py::unit_values` rather than grepped; and
scripts/transcript-retention-sweep.sh. The installer's first-enablement gate and
the wrapper both run the sweep and the alarm through a fake interpreter-prefix
recorder at their shared TRANSCRIPT_RETENTION_SWEEP_CMD seam. Real systemd, the
real sweep and the live archive are never touched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
SCRIPT = SCRIPTS_DIR / 'install-transcript-retention-sweep-timer.sh'
WRAPPER = SCRIPTS_DIR / 'transcript-retention-sweep.sh'

# The installed unit is a byte copy naming the PRODUCTION checkout, so this is
# never derived from the repo root, which is .worktrees/<id> in a lane.
PRODUCTION_ROOT = '/home/leo/src/dark-factory'

SERVICE_NAME = 'transcript-retention-sweep.service'
TIMER_NAME = 'transcript-retention-sweep.timer'
PATH_TWIN = 'exception-owner-sweep.service'


# ── the fake interpreter prefix ─────────────────────────────────────────────

CANNED_REPORT = json.dumps({'check': False, 'failed': 0, 'canned': 'report'})

_RECORDER_SRC = f'''#!{sys.executable}
"""Fake interpreter prefix: logs each invocation's argv (and the alarm's stdin) to $FAKE_RECORD, one JSON line each.

Invoked on gc_agent_transcripts.py it prints $FAKE_SWEEP_STDOUT and exits $FAKE_SWEEP_RC; otherwise it exits
$FAKE_ALARM_RC.
"""
import json
import os
import sys

is_sweep = any(arg.endswith("/gc_agent_transcripts.py") for arg in sys.argv[1:])
stdin = None if is_sweep else sys.stdin.read()
with open(os.environ["FAKE_RECORD"], "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "stdin": stdin}}) + "\\n")
if is_sweep:
    sys.stdout.write(os.environ["FAKE_SWEEP_STDOUT"])
    sys.exit(int(os.environ.get("FAKE_SWEEP_RC", "0")))
sys.exit(int(os.environ.get("FAKE_ALARM_RC", "0")))
'''


def _recorder(tmp_path: Path) -> Path:
    recorder = tmp_path / 'fake-prefix'
    recorder.write_text(_RECORDER_SRC)
    recorder.chmod(0o755)
    return recorder


def _invocations(record: Path) -> list[dict]:
    return [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []


def _run_script(
    fake_timer_systemctl, tmp_path: Path, *, reset_state: bool = True, **env: str | None
) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    """Run the installer into ``tmp_path/xdg-config``; an *env* value of None removes that key.

    Returns the completed installer and every recorded prefix invocation, in order.
    """
    if reset_state:
        fake_timer_systemctl.reset()
    record = tmp_path / 'installer-invocations.jsonl'
    merged = {
        **os.environ,
        'PATH': f'{fake_timer_systemctl.bin_dir}{os.pathsep}{os.environ["PATH"]}',
        'XDG_CONFIG_HOME': str(tmp_path / 'xdg-config'),
        'TRANSCRIPT_RETENTION_SWEEP_CMD': str(_recorder(tmp_path)),
        'FAKE_RECORD': str(record),
        'FAKE_SWEEP_STDOUT': CANNED_REPORT + '\n',
        **env,
    }
    full_env = {k: v for k, v in merged.items() if v is not None}
    completed = subprocess.run(['bash', str(SCRIPT)], env=full_env, capture_output=True, text=True)
    return completed, _invocations(record)


def _unit_dir(tmp_path: Path) -> Path:
    return tmp_path / 'xdg-config' / 'systemd' / 'user'


def _path_env(unit_values, name) -> list[str]:
    return [v for v in unit_values(SCRIPTS_DIR / name, 'Service', 'Environment') if v.startswith('PATH=')]


def _here(production_path: str) -> Path:
    """*production_path*, a path under the production checkout, mapped onto this checkout."""
    assert production_path.startswith(f'{PRODUCTION_ROOT}/'), production_path
    return SCRIPTS_DIR.parent / production_path.removeprefix(f'{PRODUCTION_ROOT}/')


# ── the installer ───────────────────────────────────────────────────────────


def test_script_is_executable():
    assert os.access(SCRIPT, os.X_OK), f'chmod +x {SCRIPT}'


def test_install_copies_both_units_and_enables_the_timer(fake_timer_systemctl, tmp_path):
    result, _ = _run_script(fake_timer_systemctl, tmp_path)
    assert result.returncode == 0, f'stdout={result.stdout!r} stderr={result.stderr!r}'

    for name in (SERVICE_NAME, TIMER_NAME):
        assert (_unit_dir(tmp_path) / name).read_bytes() == (SCRIPTS_DIR / name).read_bytes()
    calls = fake_timer_systemctl.calls()
    assert ['daemon-reload'] in calls, calls
    assert ['enable', '--now', TIMER_NAME] in calls, calls
    assert calls.index(['daemon-reload']) < calls.index(['enable', '--now', TIMER_NAME]), calls


def test_install_is_idempotent(fake_timer_systemctl, tmp_path):
    first, _ = _run_script(fake_timer_systemctl, tmp_path)
    second, _ = _run_script(fake_timer_systemctl, tmp_path, reset_state=False)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr

    for name in (SERVICE_NAME, TIMER_NAME):
        assert (_unit_dir(tmp_path) / name).read_bytes() == (SCRIPTS_DIR / name).read_bytes()


def test_install_fails_loud_when_the_timer_is_absent_from_list_timers(fake_timer_systemctl, tmp_path):
    result, _ = _run_script(fake_timer_systemctl, tmp_path, FAKE_SYSTEMCTL_OMIT_LIST_TIMERS='1')
    assert result.returncode != 0, f'stdout={result.stdout!r} stderr={result.stderr!r}'
    assert TIMER_NAME in result.stderr, result.stderr


def test_install_does_not_kick_an_immediate_run(fake_timer_systemctl, tmp_path):
    """The first real run deletes the whole >90-day backlog; it belongs to the deploy that read a --check first."""
    result, _ = _run_script(fake_timer_systemctl, tmp_path)
    assert result.returncode == 0, result.stderr
    for call in fake_timer_systemctl.calls():
        assert call[:1] != ['start'], f'unexpected immediate run: {call!r}'


def _gate_calls(*prefix: str) -> list[list[str]]:
    return [
        [*prefix, f'{REPO_ROOT}/scripts/gc_agent_transcripts.py', '--check'],
        [*prefix, f'{REPO_ROOT}/scripts/gc_agent_transcripts_alarm.py', '--check'],
    ]


def test_install_gates_on_a_dry_run_of_the_sweep_read_by_the_alarm(fake_timer_systemctl, tmp_path):
    result, invocations = _run_script(fake_timer_systemctl, tmp_path)

    assert result.returncode == 0, result.stderr
    assert [call['argv'] for call in invocations] == _gate_calls(), result.stderr
    assert invocations[-1]['stdin'] == CANNED_REPORT + '\n'
    assert CANNED_REPORT in result.stdout


def test_install_refuses_to_arm_while_the_dry_run_would_escalate(fake_timer_systemctl, tmp_path):
    """The first real run must not delete history the age policy keeps, so arming waits on a clean dry run."""
    result, _ = _run_script(fake_timer_systemctl, tmp_path, FAKE_ALARM_RC='3')

    assert result.returncode != 0, result.stdout
    assert f'{TIMER_NAME} NOT armed' in result.stderr
    assert 'alarm=3' in result.stderr
    assert not _unit_dir(tmp_path).exists()
    assert fake_timer_systemctl.calls() == []


def test_install_refuses_when_no_uv_can_run_the_dry_run(fake_timer_systemctl, tmp_path):
    result, invocations = _run_script(
        fake_timer_systemctl, tmp_path, TRANSCRIPT_RETENTION_SWEEP_CMD=None, UV_BIN=str(tmp_path / 'no-such-uv'),
    )

    assert result.returncode != 0, result.stdout
    assert invocations == []
    assert 'UV_BIN' in result.stderr
    assert not _unit_dir(tmp_path).exists()
    assert fake_timer_systemctl.calls() == []


def test_the_installers_default_prefix_runs_the_resolved_uv(fake_timer_systemctl, tmp_path):
    result, invocations = _run_script(
        fake_timer_systemctl, tmp_path, TRANSCRIPT_RETENTION_SWEEP_CMD=None, UV_BIN=str(_recorder(tmp_path)),
    )

    assert result.returncode == 0, result.stderr
    prefix = ('run', '--no-sync', '--project', f'{REPO_ROOT}/shared', 'python')
    assert [call['argv'] for call in invocations] == _gate_calls(*prefix), result.stderr


# ── the committed units ─────────────────────────────────────────────────────


def test_service_is_a_oneshot_whose_execstart_is_a_real_wrapper_in_its_working_directory(unit_values):
    service = SCRIPTS_DIR / SERVICE_NAME
    assert unit_values(service, 'Service', 'Type') == ['oneshot']
    named, = unit_values(service, 'Service', 'ExecStart')
    wrapper = _here(named)
    assert wrapper == WRAPPER, named
    assert wrapper.is_file(), wrapper
    assert os.access(wrapper, os.X_OK), wrapper
    assert unit_values(service, 'Service', 'WorkingDirectory') == [PRODUCTION_ROOT]


def test_both_units_install_into_timers_target(unit_values):
    for name in (SERVICE_NAME, TIMER_NAME):
        assert unit_values(SCRIPTS_DIR / name, 'Install', 'WantedBy') == ['timers.target'], name


def test_service_path_reaches_uv_and_matches_the_fleet_spelling(unit_values):
    """The wrapper runs ``uv``; the user manager's minimal PATH does not reach it."""
    ours = _path_env(unit_values, SERVICE_NAME)
    assert len(ours) == 1, ours
    assert ours == _path_env(unit_values, PATH_TWIN)
    uv = shutil.which('uv', path=ours[0].removeprefix('PATH='))
    assert uv is not None, ours


def test_the_timer_fires_nightly_at_its_ladder_slot_and_catches_up(unit_values):
    timer = SCRIPTS_DIR / TIMER_NAME
    assert unit_values(timer, 'Timer', 'OnCalendar') == ['*-*-* 01:15:00']
    assert unit_values(timer, 'Timer', 'Persistent') == ['true']
    assert unit_values(timer, 'Timer', 'RandomizedDelaySec') == ['300']


def test_timer_does_not_collide_with_an_occupied_slot(unit_values):
    """Parsed on both sides, so a commented-out slot can neither manufacture nor mask a clash."""
    ours = set(unit_values(SCRIPTS_DIR / TIMER_NAME, 'Timer', 'OnCalendar'))
    assert ours, 'the timer declares no OnCalendar at all'
    for other in sorted(SCRIPTS_DIR.rglob('*.timer')):
        if other.name == TIMER_NAME:
            continue
        clash = ours & set(unit_values(other, 'Timer', 'OnCalendar'))
        assert not clash, (
            f'{TIMER_NAME} shares {sorted(clash)!r} with {other.name} — pick a free slot '
            f'and update the OPERATIONS.md §12 ladder table'
        )


# ── the wrapper ─────────────────────────────────────────────────────────────

def _run_wrapper(
    tmp_path: Path, *args: str, **env: str | None
) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    """Run the wrapper over a tmp repo, forwarding *args*; an *env* value of None removes that key.

    Returns the completed wrapper and every recorded invocation, in order.
    """
    repo = tmp_path / 'repo'
    repo.mkdir(exist_ok=True)
    record = tmp_path / 'invocations.jsonl'
    merged = {
        **os.environ,
        'REPO': str(repo),
        'TRANSCRIPT_RETENTION_SWEEP_CMD': str(_recorder(tmp_path)),
        'FAKE_RECORD': str(record),
        'FAKE_SWEEP_STDOUT': CANNED_REPORT + '\n',
        **env,
    }
    full_env = {k: v for k, v in merged.items() if v is not None}
    completed = subprocess.run(
        ['bash', str(WRAPPER), *args],
        env=full_env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
    )
    return completed, _invocations(record)


def _sweep(tmp_path: Path) -> str:
    return f'{tmp_path / "repo"}/scripts/gc_agent_transcripts.py'


def _alarm(tmp_path: Path) -> str:
    return f'{tmp_path / "repo"}/scripts/gc_agent_transcripts_alarm.py'


def test_the_wrapper_runs_the_sweep_then_the_alarm_from_its_repo(tmp_path):
    completed, invocations = _run_wrapper(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert [call['argv'] for call in invocations] == [[_sweep(tmp_path)], [_alarm(tmp_path)]], completed.stderr


def test_the_wrapper_forwards_its_arguments_to_the_sweep_only(tmp_path):
    completed, invocations = _run_wrapper(tmp_path, '--max-task-dirs', '7', '--max-age-days', '30')

    assert completed.returncode == 0, completed.stderr
    assert [call['argv'] for call in invocations] == [
        [_sweep(tmp_path), '--max-task-dirs', '7', '--max-age-days', '30'],
        [_alarm(tmp_path)],
    ], completed.stderr


def test_a_dry_run_is_a_dry_run_for_the_alarm_too(tmp_path):
    """So a hand ``--check`` whose sweep died before printing a report still files nothing."""
    completed, invocations = _run_wrapper(tmp_path, '--max-task-dirs', '7', '--check', FAKE_SWEEP_STDOUT='')

    assert completed.returncode == 0, completed.stderr
    assert [call['argv'] for call in invocations] == [
        [_sweep(tmp_path), '--max-task-dirs', '7', '--check'],
        [_alarm(tmp_path), '--check'],
    ], completed.stderr


def test_the_alarm_reads_the_sweeps_stdout_byte_for_byte(tmp_path):
    completed, invocations = _run_wrapper(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert invocations[-1]['stdin'] == CANNED_REPORT + '\n'


def test_the_wrapper_journals_the_report_line(tmp_path):
    completed, _ = _run_wrapper(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert CANNED_REPORT in completed.stdout.splitlines()


def test_a_failed_sweep_is_narrated_still_alarmed_on_and_exits_zero(tmp_path):
    completed, invocations = _run_wrapper(tmp_path, FAKE_SWEEP_RC='3')

    assert completed.returncode == 0, completed.stderr
    assert 'sweep=3' in completed.stdout + completed.stderr
    assert invocations[-1]['argv'] == [_alarm(tmp_path)]
    assert invocations[-1]['stdin'] == CANNED_REPORT + '\n'


def test_an_alarm_that_did_not_post_is_narrated_and_exits_zero(tmp_path):
    completed, _ = _run_wrapper(tmp_path, FAKE_ALARM_RC='2')

    assert completed.returncode == 0, completed.stderr
    assert 'alarm=2' in completed.stdout + completed.stderr


def test_a_sweep_that_printed_nothing_still_reaches_the_alarm(tmp_path):
    completed, invocations = _run_wrapper(tmp_path, FAKE_SWEEP_STDOUT='', FAKE_SWEEP_RC='137')

    assert completed.returncode == 0, completed.stderr
    assert invocations[-1]['argv'] == [_alarm(tmp_path)]
    assert invocations[-1]['stdin'].strip() == ''


def test_the_default_prefix_runs_the_resolved_uv(tmp_path):
    repo = tmp_path / 'repo'

    completed, invocations = _run_wrapper(
        tmp_path, TRANSCRIPT_RETENTION_SWEEP_CMD=None, UV_BIN=str(_recorder(tmp_path)), PATH='/usr/bin:/bin',
    )

    assert completed.returncode == 0, completed.stderr
    prefix = ['run', '--no-sync', '--project', f'{repo}/shared', 'python']
    assert [call['argv'] for call in invocations] == [
        [*prefix, _sweep(tmp_path)],
        [*prefix, _alarm(tmp_path)],
    ], completed.stderr


def test_an_unexecutable_uv_pin_is_narrated_and_still_exits_zero(tmp_path):
    completed, invocations = _run_wrapper(
        tmp_path, TRANSCRIPT_RETENTION_SWEEP_CMD=None, UV_BIN=str(tmp_path / 'no-such-uv'), PATH='/usr/bin:/bin',
    )

    assert completed.returncode == 0, completed.stderr
    assert invocations == []
    assert 'UV_BIN' in completed.stderr
    assert 'ERROR' in completed.stderr
    assert 'sweep=127' in completed.stdout + completed.stderr
