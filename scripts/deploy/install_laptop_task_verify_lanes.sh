#!/usr/bin/env bash
set -euo pipefail

# install_laptop_task_verify_lanes.sh
#
# SCOPE: workstation-side, idempotent enable of task-verify lanes for one
# project on one remote verify host, over BatchMode ssh
# (plans/task-verify-lanes-prd.md C1, C2, C10). Usable as the before_done.script
# of a deterministic deploy task. It restarts nothing: verify-task reads the
# host YAML on every run. It never enters or resets a lane.
#
# WHY THE ROSTER, NOT THE HOST FILE: the host's per-project YAML is a render of
# its verify-host roster entry; see OPERATIONS.md §"Task-verify lanes on a
# verify host (task 10738)".
#
# ORDER OF OPERATIONS (each step aborts non-zero on any problem)
#   1. Validate the requested values (and, to apply, BACKUP_LABEL) before
#      anything reaches the host, then read the ssh host, the host YAML path,
#      the project checkout and the worktree base from the roster entry
#      (scripts/deploy/task_verify_lanes_roster.py).
#   2. The host answers ssh (BatchMode).
#   3. On the host: the checkout exists; the lane root lies outside the
#      worktree base; the lane root's nearest existing directory is on the
#      filesystem mounted at LANE_MOUNT (an unmounted disk leaves the mount
#      point a plain directory on another filesystem); a marker naming another
#      checkout is refused, never overwritten. Apply creates the lane root and
#      its marker; --check requires both.
#   4. The three keys in the roster's host_config.git, after a backup of the
#      roster; --check only compares.
#   5. Apply installs the roster's render with provision_verify_host.sh
#      --sync-config; --check compares the host YAML on the host with the keys.
# The marker comes before the keys: keys without a valid marker would send
# every task verify to a throwaway tree and raise the degraded-lane alarm.
#
# Usage:
#   install_laptop_task_verify_lanes.sh [--check]
#
# Env overrides:
#   ROSTER_HOST         the roster's host name (default: laptop)
#   ROSTER_PROJECT      the roster's project id on that host (default: reify)
#   LANE_ROOT           the lane root on the host
#                       (default: /media/leo/Internal-2nd/reify-task-verify)
#   LANE_MOUNT          the mount point the lane root must be on
#                       (default: /media/leo/Internal-2nd)
#   LANE_COUNT          task_verify_lanes (default: 1)
#   LANE_MIN_FREE_GIB   task_verify_lane_min_free_gib (default: 150)
#   SSH                 ssh invocation prefix
#                       (default: "ssh -o BatchMode=yes -o ConnectTimeout=10")
#   BACKUP_LABEL        suffix of the roster backup <roster>.bak-<label>
#                       (default: a timestamp)
#   VERIFY_HOST_PYTHON  interpreter for the roster helper and provisioning
#                       (default: this checkout's .venv)
#   ORCH_VERIFY_HOSTS_FILE and VERIFY_HOST_SSH pass through to the roster
#   helper and provision_verify_host.sh.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKOUT="$(cd "$HERE/../.." && pwd)"
HELPER="$HERE/task_verify_lanes_roster.py"
PROVISION="$HERE/provision_verify_host.sh"

ROSTER_HOST="${ROSTER_HOST:-laptop}"
ROSTER_PROJECT="${ROSTER_PROJECT:-reify}"
LANE_ROOT="${LANE_ROOT:-/media/leo/Internal-2nd/reify-task-verify}"
LANE_MOUNT="${LANE_MOUNT:-/media/leo/Internal-2nd}"
LANE_COUNT="${LANE_COUNT:-1}"
LANE_MIN_FREE_GIB="${LANE_MIN_FREE_GIB:-150}"
SSH="${SSH:-ssh -o BatchMode=yes -o ConnectTimeout=10}"
BACKUP_LABEL="${BACKUP_LABEL:-$(date +%Y%m%d%H%M%S)}"
PY="${VERIFY_HOST_PYTHON:-$CHECKOUT/.venv/bin/python}"

MODE="apply"
for arg in "$@"; do
    case "$arg" in
        --check) MODE="check" ;;
        *)
            echo "ERROR: unexpected argument: $arg" >&2
            echo "Usage: $(basename "$0") [--check]" >&2
            exit 2
            ;;
    esac
done

log() { echo "[install_laptop_task_verify_lanes] $*"; }
die() { echo "[install_laptop_task_verify_lanes] ERROR: $*" >&2; exit 1; }

lane_args=(--lane-root "$LANE_ROOT" --lanes "$LANE_COUNT" --min-free-gib "$LANE_MIN_FREE_GIB")
validate_args=("${lane_args[@]}")
[ "$MODE" = check ] || validate_args+=(--backup-label "$BACKUP_LABEL")

# ── 1. the request and the roster entry ───────────────────────────────────
"$PY" "$HELPER" validate "${validate_args[@]}" >/dev/null \
    || die "the requested values are refused; nothing was changed"
assignments="$("$PY" "$HELPER" resolve "$ROSTER_HOST" "$ROSTER_PROJECT")" \
    || die "cannot resolve $ROSTER_PROJECT on $ROSTER_HOST from the roster"
eval "$assignments"

# ── 2. reachability ───────────────────────────────────────────────────────
$SSH "$SSH_HOST" true || die "ssh $SSH_HOST failed (BatchMode)"

# ── 3. lane root and marker ───────────────────────────────────────────────
# ssh joins its arguments into one remote command line, so each is quoted.
printf -v remote_args '%q ' "$MODE" "$LANE_ROOT" "$LANE_MOUNT" "$PROJECT_ROOT" "$WORKTREE_BASE"
# Single-quoted heredoc: expanded on the HOST. Positional args:
#   $1 MODE  $2 LANE_ROOT  $3 LANE_MOUNT  $4 PROJECT_ROOT  $5 WORKTREE_BASE
$SSH "$SSH_HOST" "bash -s -- $remote_args" <<'REMOTE_EOF' \
    || die "the lane root preflight failed on $SSH_HOST; nothing in the roster was changed"
set -euo pipefail
mode="$1" lane_root="$2" mount="$3" project_root="$4" worktree_base="$5"
fail() { echo "ERROR: $*" >&2; exit 1; }
trim() { local text="$1"; text="${text#"${text%%[![:space:]]*}"}"; printf '%s' "${text%"${text##*[![:space:]]}"}"; }

checkout="$(realpath -e -- "$project_root")" \
    || fail "the project checkout $project_root does not exist on $(hostname)"
expected_mount="$(realpath -e -- "$mount")" \
    || fail "the expected mount point $mount does not exist on $(hostname)"
lane="$(realpath -m -- "$lane_root")"
base="$(realpath -m -- "$worktree_base")"
case "$lane/" in
    "$base/"*) fail "the lane root $lane_root resolves to $lane, the worktree base $worktree_base or inside it" ;;
esac
ancestor="$lane"
while [ ! -e "$ancestor" ]; do ancestor="$(dirname -- "$ancestor")"; done
on="$(findmnt -n -o TARGET -T "$ancestor")" || fail "findmnt cannot place $ancestor"
[ "$on" = "$expected_mount" ] \
    || fail "the lane root $lane is on the filesystem mounted at $on, not on the expected mount $mount: is the disk mounted?"
[ ! -e "$lane" ] || [ -d "$lane" ] || fail "the lane root $lane exists and is not a directory"

marker="$lane/.task-verify-lane-root"
if [ -e "$marker" ]; then
    named="$(trim "$(cat -- "$marker")")"
    [ "$named" = "$checkout" ] \
        || fail "the marker $marker names $named, not this checkout $checkout; it is never overwritten"
    echo "lane root $lane and its marker unchanged"
elif [ "$mode" = check ]; then
    fail "no marker $marker naming $checkout: the lane root is not provisioned"
else
    created_root=""
    [ -d "$lane" ] || { mkdir -p -- "$lane"; created_root="created lane root $lane; "; }
    staged="$(mktemp "$lane/.task-verify-lane-root.XXXXXX")"
    printf '%s\n' "$checkout" >"$staged"
    mv -f -- "$staged" "$marker"
    echo "${created_root}created marker $marker naming $checkout"
fi
REMOTE_EOF

# ── 4. the roster keys ────────────────────────────────────────────────────
if [ "$MODE" = check ]; then
    "$PY" "$HELPER" set "$ROSTER_HOST" "$ROSTER_PROJECT" "${lane_args[@]}" --check \
        || die "the roster's lane keys differ from the requested values"
else
    "$PY" "$HELPER" set "$ROSTER_HOST" "$ROSTER_PROJECT" "${lane_args[@]}" \
        --backup-label "$BACKUP_LABEL" || die "setting the roster's lane keys failed"
fi

# ── 5. the host YAML ──────────────────────────────────────────────────────
if [ "$MODE" = check ]; then
    printf -v config_q '%q' "$CONFIG_PATH"
    host_yaml="$($SSH "$SSH_HOST" "cat -- $config_q")" \
        || die "cannot read $CONFIG_PATH on $SSH_HOST"
    "$PY" "$HELPER" check-host-yaml "${lane_args[@]}" <<<"$host_yaml" \
        || die "$CONFIG_PATH on $SSH_HOST lags the roster: run without --check"
    log "check OK: $ROSTER_PROJECT on $ROSTER_HOST ($SSH_HOST) has $LANE_COUNT lane(s) under $LANE_ROOT, floor $LANE_MIN_FREE_GIB GiB. Nothing changed."
else
    VERIFY_HOST_PYTHON="$PY" "$PROVISION" "$ROSTER_HOST" --sync-config \
        || die "provision_verify_host.sh $ROSTER_HOST --sync-config failed; the roster already carries the keys, so re-run it"
    log "lanes enabled: $ROSTER_PROJECT on $ROSTER_HOST ($SSH_HOST) has $LANE_COUNT lane(s) under $LANE_ROOT, floor $LANE_MIN_FREE_GIB GiB, in $CONFIG_PATH. Nothing was restarted."
fi
