#!/usr/bin/env bash
# transcript-retention-sweep.sh -- the nightly transcript-archive retention
# sweep (task 5278). Invoked by scripts/transcript-retention-sweep.service's
# ExecStart (systemd .timer-driven, nightly 01:15).
#
# Runs scripts/gc_agent_transcripts.py, which prunes the agent-transcript
# archive by age and count and prints ONE JSON report line, then feeds that
# line to scripts/gc_agent_transcripts_alarm.py, which files one escalate_info
# per alarm reason in it (rmtree failures, a count cap truncating the age
# window, a breached derived bound, or no readable report at all). The report,
# not any exit code, is the signal: the sweep always exits 0. The report line
# is also printed here, so the journal holds the full record of every run.
#
# Arguments are forwarded to the sweep, and `--check` among them to the alarm
# too, so a hand dry run, `transcript-retention-sweep.sh --check`, files
# nothing even when the sweep dies before printing its report.
# Nothing here sources .env: neither script needs a secret.
#
# ALWAYS EXITS 0. A recurring oneshot that exits non-zero enters systemd
# `failed` state and stays there, silently stopping the timer (the lesson in
# scripts/fused-memory-flag-marker-sweep.sh). Both exit codes are narrated as
# `sweep=<rc> alarm=<rc>`.
#
# TRANSCRIPT_RETENTION_SWEEP_CMD overrides the interpreter prefix (tests inject
# a fake recorder there), and REPO is overridable so tests can point it at a
# tmp dir: the seam convention of scripts/exception-owner-sweep.sh. The default
# prefix runs the uv that scripts/lib/resolve_uv.sh resolves, and passes
# --no-sync, not --frozen, so a timer run never re-syncs the shared root .venv
# (tests/scripts/test_uv_run_venv_isolation.py).
set -uo pipefail

case "${BASH_SOURCE[0]}" in */*) _self_dir="${BASH_SOURCE[0]%/*}" ;; *) _self_dir=. ;; esac
_uv_lib="$_self_dir/lib/resolve_uv.sh"
# shellcheck source=lib/resolve_uv.sh
if ! source "$_uv_lib"; then
    echo "${0##*/}: ERROR: cannot load the shared uv resolver $_uv_lib -- refusing to guess which uv to run." >&2
    echo "transcript-retention-sweep: done (sweep=127 alarm=127)"
    exit 0
fi

REPO="${REPO:-/home/leo/src/dark-factory}"

if [ -n "${TRANSCRIPT_RETENTION_SWEEP_CMD:-}" ]; then
    read -r -a CMD <<<"$TRANSCRIPT_RETENTION_SWEEP_CMD"
elif UV_RESOLVED="$(require_uv_bin)"; then
    CMD=("$UV_RESOLVED" run --no-sync --project "$REPO/shared" python)
else
    echo "transcript-retention-sweep: done (sweep=127 alarm=127)"
    exit 0
fi

alarm_args=()
for arg in "$@"; do
    if [ "$arg" = --check ]; then
        alarm_args=(--check)
    fi
done

report="$("${CMD[@]}" "$REPO/scripts/gc_agent_transcripts.py" "$@")"
sweep_rc=$?
printf '%s\n' "$report"

"${CMD[@]}" "$REPO/scripts/gc_agent_transcripts_alarm.py" "${alarm_args[@]}" <<<"$report"
alarm_rc=$?

echo "transcript-retention-sweep: done (sweep=$sweep_rc alarm=$alarm_rc)"
exit 0
