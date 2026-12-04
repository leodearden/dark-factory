#!/usr/bin/env bash
# declared-files-remap.sh -- re-map open tasks' declared files after landings
# on main moved code out of them (task 12717). Invoked by
# scripts/declared-files-remap.service's ExecStart (systemd .timer-driven,
# every 10 minutes).
#
# Runs scripts/remap_declared_files_after_move.py --follow, which processes
# main's first-parent landings after its ledger cursor. Everything the remap
# decides is the script's; this wrapper only gives it its environment.
#
# ALWAYS EXITS 0. A recurring oneshot that exits non-zero enters systemd
# `failed` state and stays there, silently stopping the timer (the lesson in
# scripts/fused-memory-flag-marker-sweep.sh). The script's own failure is not
# hidden by this: it is narrated to stderr, and its exit code as `remap=<rc>`.
# A failed run leaves its landing unprocessed, so the next tick retries it.
#
# DECLARED_FILES_REMAP_CMD overrides the interpreter prefix (tests inject a
# fake recorder there), and REPO is overridable so tests can point it at a tmp
# dir with no `.env`: the seam convention of
# scripts/memory-metadata-coverage-census.sh. The default prefix passes
# --no-sync, not --frozen, so a timer run never re-syncs the shared root .venv
# (tests/scripts/test_uv_run_venv_isolation.py).
set -uo pipefail

# The remap runs git against $REPO, and an inherited GIT_DIR or one of its
# siblings would redirect it into another repository. The full rationale is on
# the same block in scripts/memory-metadata-coverage-census.sh.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR \
      GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_NAMESPACE \
      GIT_CONFIG_GLOBAL GIT_CONFIG_SYSTEM GIT_CONFIG_COUNT GIT_CONFIG_PARAMETERS

REPO="${REPO:-/home/leo/src/dark-factory}"

set -a
[ -f "$REPO/.env" ] && source "$REPO/.env"
set +a

read -r -a REMAP_CMD <<<"${DECLARED_FILES_REMAP_CMD:-uv run --no-sync --project $REPO/shared python}"

echo "declared-files-remap: following main in $REPO"
"${REMAP_CMD[@]}" "$REPO/scripts/remap_declared_files_after_move.py" --project-root "$REPO" --follow
remap_rc=$?
if [ "$remap_rc" -ne 0 ]; then
    echo "declared-files-remap: the remap exited $remap_rc -- its stderr names the tool call," \
         "git call or missing lock state that stopped it; the landing stays unprocessed" >&2
fi

echo "declared-files-remap: done (remap=$remap_rc)"
exit 0
