#!/usr/bin/env bash
# install-transcript-retention-sweep-timer.sh -- install (or re-install,
# idempotently) the nightly transcript-archive retention sweep systemd user
# timer (task 5278). Mirrors scripts/install-transcript-secret-sweep-timer.sh.
#
# Usage: install-transcript-retention-sweep-timer.sh
#
# Copies the two transcript-retention-sweep.* unit files into
# ${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/, reloads the user systemd
# daemon, and enables+starts the timer (arming the nightly 01:15 recurrence).
# Idempotent: safe to re-run.
#
# DELIBERATELY DOES NOT KICK AN IMMEDIATE RUN. The archive has never been
# pruned, so the first real run deletes the whole >90-day backlog at once.
# Read a dry run first, `scripts/transcript-retention-sweep.sh --check`, and
# do not install while its report shows count_cap.bound true (OPERATIONS.md
# §12, "Transcript retention sweep (01:15)"). For a run now:
# `systemctl --user start transcript-retention-sweep.service`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # scripts/
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"                     # dark-factory repo root
TEMPLATES_DIR="$REPO_ROOT/scripts"                            # unit files live here

SERVICE_NAME="transcript-retention-sweep.service"
TIMER_NAME="transcript-retention-sweep.timer"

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
