#!/usr/bin/env bash
# install-declared-files-remap-timer.sh -- install (or re-install,
# idempotently) the every-ten-minutes declared-files remap systemd user timer
# (task 12717). Mirrors scripts/install-lock-charter-drift-check-timer.sh.
#
# Usage: install-declared-files-remap-timer.sh
#
# Copies the two declared-files-remap.* unit files into
# ${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/, reloads the user systemd
# daemon, and enables+starts the timer (arming the 10-minute recurrence).
# Idempotent: safe to re-run.
#
# DELIBERATELY DOES NOT KICK AN IMMEDIATE RUN. A run writes task metadata, so
# the first one belongs to the timer's first tick, not to an install. An
# operator who wants a look right now runs the read-only
#
#   uv run --no-sync --project shared python scripts/remap_declared_files_after_move.py --follow --dry-run
#
# and, for a real run, `systemctl --user start declared-files-remap.service`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # scripts/
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"                     # dark-factory repo root
TEMPLATES_DIR="$REPO_ROOT/scripts"                            # unit files live here

SERVICE_NAME="declared-files-remap.service"
TIMER_NAME="declared-files-remap.timer"

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$UNIT_DIR"

cp "$TEMPLATES_DIR/$SERVICE_NAME" "$UNIT_DIR/"
cp "$TEMPLATES_DIR/$TIMER_NAME" "$UNIT_DIR/"

echo "install-declared-files-remap-timer.sh: installing units into $UNIT_DIR"
systemctl --user daemon-reload
systemctl --user enable --now "$TIMER_NAME"

echo "install-declared-files-remap-timer.sh: verifying ${TIMER_NAME} is listed..."
# Capture the full listing first, THEN grep the captured text: a
# `systemctl ... | grep -qF` pipe can kill systemctl with SIGPIPE, which
# pipefail turns into a false "timer not listed" error. The full rationale is
# on the same step in scripts/install-memory-metadata-coverage-census-timer.sh.
list_timers_out="$(systemctl --user list-timers --all)"
if ! grep -qF "$TIMER_NAME" <<<"$list_timers_out"; then
    echo "ERROR: ${TIMER_NAME} not found in 'systemctl --user list-timers --all' after enable" >&2
    exit 1
fi

echo "install-declared-files-remap-timer.sh: ${TIMER_NAME} installed and enabled (every 10 minutes)."
echo "install-declared-files-remap-timer.sh: NO immediate run was kicked. For a read-only look:"
echo "  uv run --no-sync --project shared python scripts/remap_declared_files_after_move.py --follow --dry-run"
echo "install-declared-files-remap-timer.sh: for a real run now:"
echo "  systemctl --user start ${SERVICE_NAME}"
