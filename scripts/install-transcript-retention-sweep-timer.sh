#!/usr/bin/env bash
# install-transcript-retention-sweep-timer.sh -- install (or re-install,
# idempotently) the nightly transcript-archive retention sweep systemd user
# timer (task 5278). Mirrors scripts/install-transcript-secret-sweep-timer.sh.
#
# Usage: install-transcript-retention-sweep-timer.sh
#
# Dry-runs the sweep and refuses to arm while that dry run's alarm would file
# anything (the first-enablement gate below). Then copies the two
# transcript-retention-sweep.* unit files into
# ${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/, reloads the user systemd
# daemon, and enables+starts the timer (arming the nightly 01:15 recurrence).
# Idempotent: safe to re-run.
#
# DELIBERATELY DOES NOT KICK AN IMMEDIATE RUN. The archive has never been
# pruned, so the first real run deletes the whole >90-day backlog at once
# (OPERATIONS.md §12, "Transcript retention sweep (01:15)"). For a run now:
# `systemctl --user start transcript-retention-sweep.service`.
#
# TRANSCRIPT_RETENTION_SWEEP_CMD overrides the gate's interpreter prefix, the
# seam scripts/transcript-retention-sweep.sh also reads; tests inject a fake
# recorder there.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # scripts/
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"                     # dark-factory repo root
TEMPLATES_DIR="$REPO_ROOT/scripts"                            # unit files live here

SERVICE_NAME="transcript-retention-sweep.service"
TIMER_NAME="transcript-retention-sweep.timer"

# The first-enablement gate. Every install path runs through here,
# `scripts/user_timers.py arm` included, so none arms the timer while a dry run
# would escalate: no readable report, a count cap that would truncate the age
# window, or a breached derived bound.
# shellcheck source=lib/resolve_uv.sh
source "$SCRIPT_DIR/lib/resolve_uv.sh"
if [ -n "${TRANSCRIPT_RETENTION_SWEEP_CMD:-}" ]; then
    read -r -a CMD <<<"$TRANSCRIPT_RETENTION_SWEEP_CMD"
else
    UV_RESOLVED="$(require_uv_bin)"
    CMD=("$UV_RESOLVED" run --no-sync --project "$REPO_ROOT/shared" python)
fi

echo "install-transcript-retention-sweep-timer.sh: dry-running the sweep (deletes nothing, files nothing)..."
sweep_log="$(mktemp)"
trap 'rm -f "$sweep_log"' EXIT
sweep_rc=0
report="$("${CMD[@]}" "$REPO_ROOT/scripts/gc_agent_transcripts.py" --check 2>"$sweep_log")" || sweep_rc=$?
alarm_rc=0
"${CMD[@]}" "$REPO_ROOT/scripts/gc_agent_transcripts_alarm.py" --check <<<"$report" || alarm_rc=$?
if [ "$alarm_rc" -ne 0 ]; then
    tail -n 20 "$sweep_log" >&2
    echo "ERROR: ${TIMER_NAME} NOT armed: the first-enablement dry run would escalate (sweep=$sweep_rc alarm=$alarm_rc; what it would file is above). Resolve that first, per OPERATIONS.md §12 'Transcript retention sweep (01:15)'." >&2
    exit 1
fi
echo "install-transcript-retention-sweep-timer.sh: the dry run would file nothing. Its report: $report"

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"

cp "$TEMPLATES_DIR/$SERVICE_NAME" "$UNIT_DIR/"
cp "$TEMPLATES_DIR/$TIMER_NAME" "$UNIT_DIR/"

echo "install-transcript-retention-sweep-timer.sh: installing units into $UNIT_DIR"
systemctl --user daemon-reload
systemctl --user enable --now "$TIMER_NAME"

echo "install-transcript-retention-sweep-timer.sh: verifying ${TIMER_NAME} is listed..."
# Capture the full listing first, THEN grep the captured text: a
# `systemctl ... | grep -qF` pipe can kill systemctl with SIGPIPE, which
# pipefail turns into a false "timer not listed" error. The full rationale is
# on the same step in scripts/install-memory-metadata-coverage-census-timer.sh.
list_timers_out="$(systemctl --user list-timers --all)"
if ! grep -qF "$TIMER_NAME" <<<"$list_timers_out"; then
    echo "ERROR: ${TIMER_NAME} not found in 'systemctl --user list-timers --all' after enable" >&2
    exit 1
fi

echo "install-transcript-retention-sweep-timer.sh: ${TIMER_NAME} installed and enabled (nightly 01:15)."
echo "install-transcript-retention-sweep-timer.sh: NO immediate run was kicked. For a run now:"
echo "  systemctl --user start ${SERVICE_NAME}"
