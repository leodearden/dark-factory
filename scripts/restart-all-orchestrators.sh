#!/usr/bin/env bash
set -euo pipefail

# Restart EVERY running orchestrator-*.service user unit and verify a fresh
# ActiveEnterTimestampMonotonic for each.
#
# All orchestrator units run the same orchestrator package from this repo, so
# a change to orchestrator/src must be deployed by restarting all of them —
# not only orchestrator-dark-factory (see restart-orchestrator.sh for the
# single-unit variant this generalizes).
#
# INTENDED CALLER: an operator shell, or a task_kind='deterministic' deploy
# task's `before_done.script` with target_unit='orchestrator-dark-factory.service'.
# Because the unit list includes the dark-factory orchestrator itself, the
# deploy task MUST set target_unit to the dark-factory unit so the
# DeterministicRunner routes execution through its cgroup-escaping detached
# `systemd-run --user` path (deterministic_runner.py,
# _default_schedule_detached_restart; done = 'scheduled'). A BLOCKING
# invocation from inside any orchestrator's own cgroup would be killed
# mid-script under KillMode=control-group — same constraint documented in
# restart-orchestrator.sh, extended here to every unit in the list.
#
# Defensive ordering: the invoking orchestrator's own unit (default
# orchestrator-dark-factory.service, override via SELF_UNIT) is restarted
# LAST, so if this script is ever mistakenly run blocking from inside that
# unit, every other orchestrator still gets restarted before the caller dies.
#
# Usage:
#   restart-all-orchestrators.sh [--drain]
#
# --drain enables the per-unit merge-drain gate (task 2397, γ of the
# orchestrator fleet-redeploy PRD): before restarting each unit, its
# α-produced (task 2395) merge-idle heartbeat
# (orchestrator/src/orchestrator/fleet_heartbeat.py) is read via
# scripts/drain_check.py, classified into idle/busy/stale/absent (plus
# verifying/overdue/refused, see the two-stage drain below). Two
# deliberately-opposite fail directions:
#   - busy (fresh, mid-merge): restart is DEFERRED — rechecked every
#     ORCH_DRAIN_POLL_INTERVAL_SECS — until the unit drains (goes idle) or
#     ORCH_RESTART_FORCE_FIRE_AFTER_SECS elapses, at which point the restart
#     is FORCED anyway (one re-verified merge accepted; recover_pending_merges
#     makes this crash-safe). Fails toward PROTECTING the merge. If a
#     deferred unit's heartbeat itself goes stale/absent mid-wait (e.g. it
#     crashed while mid-merge and stopped heartbeating), it is NOT held for
#     the rest of the busy grace — a dead unit isn't merging, so it drops
#     into the shorter stale/absent handling below instead.
#   - stale/absent (heartbeat missing, unreadable, or too old): given a
#     shorter ORCH_DRAIN_UNKNOWN_GRACE_SECS grace to start reporting,
#     rechecked every ORCH_DRAIN_POLL_INTERVAL_SECS; a fresh idle/busy
#     reading that appears during the grace re-classifies into the idle/busy
#     handling above, and if the heartbeat is still stale/absent once the
#     grace elapses, the restart proceeds anyway. Fails toward CONVERGENCE
#     (the opposite direction from busy — a not-reporting unit must not block
#     the fleet restart forever).
# Without --drain, the script behaves exactly as before: an immediate,
# uncapped restart-all with zero heartbeat reads.
#
# TWO-STAGE DRAIN (task 5371), PER UNIT (task 7297): "busy" above only says
# the merge QUEUE is non-empty, which on a permanently-loaded unit is always, so
# the gate used to wait out the whole busy grace and then kill whatever merge
# verify was running. Under --drain the sweep therefore also asks each unit to
# stop STARTING merge verifies, and waits for the ones already running to
# finish. Both stages run for one unit at a time, when the restart loop reaches
# it (drain_gate):
#   - Stage A: write the unit's drain request <fleet_dir>/<unit>.drain.json.
#     The orchestrator's 15 s merge-heartbeat service reads its own request,
#     halts merge admission and acknowledges it in its heartbeat. Every later
#     unit keeps admitting merges meanwhile.
#   - Stage B: poll the heartbeat with the unit's requested_ts. verifying (a
#     merge verify is still inside its own deadline) is awaited WITHOUT the busy
#     grace, up to ORCH_DRAIN_VERIFY_MAX_WAIT_SECS counted from this unit's own
#     request, and never past the sweep-wide ceiling below; idle (acknowledged,
#     halted, nothing in flight) resumes; overdue (every in-flight verify is
#     past its own command timeout, so it is about to be killed regardless)
#     restarts at once; refused (the unit examined the
#     request and declined it) drops that unit back to the merge-idle gate
#     above. A unit still running pre-5371 code cannot see the request, and
#     keeps the merge-idle gate unchanged. Until a unit acknowledges, its
#     request reads busy, so each unit's first poll usually defers once.
# SWEEP-WIDE CEILING: ORCH_DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS, counted from
# sweep start, bounds verify-awaiting across the whole sweep so that it ends
# inside the fleet lease; its derivation is at its assignment below. Once it is
# spent, the unit being awaited is restarted at once, and every later unit
# still gets its drain request but is restarted at its first acknowledged
# poll: idle as usual, verifying at once instead of awaited (busy keeps its
# own bound). At the defaults the ceiling binds before the per-unit cap, which
# matters only when set lower. A killed verify is the accepted price; a lapsed
# lease, which lets a second sweep start, is not.
# What the halt protects is per unit by construction: no new merge starts on a
# unit between its request and its restart. drain_check.py classifies one
# unit's OWN verifies, wherever they run, and a restart kills only that unit's
# verifies; no unit's restart ever waited on another unit's verify, on a shared
# host or otherwise, so halting every unit up front (5371's first shape) bought
# a late unit nothing but a halted lane for the whole sweep -- 2 h 13 m for
# dark-factory on 2026-10-20.
# A unit's request is removed right after its restart, success or failure, and
# the EXIT trap removes any still carrying this sweep's pid -- never another
# sweep's. An orchestrator also drops a request whose sweep pid is dead, so a
# SIGKILLed sweep cannot leave a merge lane halted.
#
# Env knobs (all optional, ${VAR:-default} style):
#   ORCH_FLEET_DIR                       fleet-common heartbeat dir
#                                         (default: /home/leo/src/dark-factory/data/fleet)
#   ORCH_RESTART_FORCE_FIRE_AFTER_SECS    busy-grace before a forced restart
#                                         (default: 600 = 10m, permanent for
#                                         the legacy merge-idle gate -- see the
#                                         note at its assignment below)
#   ORCH_DRAIN_FRESH_WINDOW_SECS          heartbeat freshness window
#                                         (default: 120 = 2x run-loop tick)
#   ORCH_DRAIN_POLL_INTERVAL_SECS         re-check interval while deferring
#                                         (busy) or awaiting a stale/absent
#                                         heartbeat (default: 30)
#   ORCH_DRAIN_UNKNOWN_GRACE_SECS         grace for a stale/absent heartbeat
#                                         before proceeding anyway (default: 120)
#   ORCH_FLEET_LEASE                      in-flight sweep lease this script
#                                         writes and removes (default:
#                                         $REPO_DIR/data/orchestrator/fleet_redeploy_lease.json)
#   ORCH_FLEET_LEASE_MAX_AGE_SECS         listed for completeness: read by the
#                                         lease's READERS, never by this
#                                         script, which holds its lease for as
#                                         long as the sweep takes
#                                         (default: 14400 = 4h)
#   ORCH_DRAIN_POLL_TRACE_FILE            append one <verdict>\t<unit> line per
#                                         drain poll to this file (default:
#                                         unset = off; no other behaviour
#                                         changes)
#   ORCH_DRAIN_VERIFY_MAX_WAIT_SECS       cap on awaiting one unit's in-flight
#                                         merge verifies, counted from that
#                                         unit's own drain request, after which
#                                         it is restarted anyway (default:
#                                         11400 = 10800, the longest configured
#                                         merge-verify command timeout, + 600)
#   ORCH_DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS sweep-wide ceiling on verify-awaiting,
#                                         counted from sweep start (default:
#                                         10300, derived at its assignment
#                                         below)
#   ORCH_RESTART_MONOTONIC_CLOCK          file whose first field is seconds on a
#                                         monotonic clock; every deadline in
#                                         this script is measured on it
#                                         (default: /proc/uptime)

FIELDS="MainPID,ActiveState,ActiveEnterTimestamp,ActiveEnterTimestampMonotonic"
VERIFY_TIMEOUT="${RESTART_VERIFY_TIMEOUT:-30}"
# Grace re-probe window (task 2961): the fleet's slowest-draining unit
# (long merge-verifies, warm-lane drop-in -- reify in practice) can have its
# restart job superseded/canceled and re-run by systemd's own supervision
# AFTER VERIFY_TIMEOUT already expired, which previously made
# restart_and_verify() declare the unit FAILED (and the caller escalate
# critical) seconds before the unit actually came up fresh. Give a unit that
# is still not fresh at the VERIFY_TIMEOUT deadline this many additional
# seconds to re-probe into before genuinely declaring it failed.
#
# Serial-latency tradeoff (amend, task 2961): restart_and_verify() runs once
# per unit in series, so a genuinely-dead unit now costs VERIFY_TIMEOUT +
# VERIFY_GRACE (default 30s + 120s) to surface as a failure, and a whole-fleet
# outage (e.g. a host reboot with every unit down) adds ~VERIFY_GRACE per dead
# unit before the caller can escalate. Confirmed acceptable against the
# fleet-deploy cadence, so the 120s default is deliberately kept:
#   1. The escalating callers (deploy task before_done.script, merge-landed
#      coordinator, watchdog backstop) fire this script DETACHED via
#      `systemd-run --user ... --collect` (service_restart.py) -- a Type=simple
#      transient unit with no runtime timeout -- so the extra grace only DELAYS
#      a genuine FAILED verdict; it never manufactures a new kill/timeout.
#   2. This same chokepoint's --drain gate already tolerates
#      ORCH_RESTART_FORCE_FIRE_AFTER_SECS (default 600s = 10m; 4500s = 75m
#      until 2026-08-26) of deferral PER busy unit, so the
#      caller already budgets for a multiple of the added ~120s/unit for the
#      (rarer) dead-unit case. Point 1 is what actually makes this safe: the
#      callers are detached with no runtime timeout, so the added grace only
#      DELAYS a genuine FAILED verdict either way.
#   3. The fleet redeploy re-fires at most once per
#      orchestrator_restart_min_interval_secs (default 28800s = 8h), so even a
#      ~7-unit outage's ~14m of added serial latency is <4% of one interval and
#      only postpones an escalation that is not time-critical (a dead fleet
#      stays dead until repaired regardless).
# A cumulative per-run grace cap was considered and deliberately NOT added: it
# could starve a legitimately slow-draining unit restarted late in the run of
# its full grace, reintroducing the exact false-FAILED escalation this fixes.
VERIFY_GRACE="${RESTART_VERIFY_GRACE_SECS:-120}"
SELF_UNIT="${SELF_UNIT:-orchestrator-dark-factory.service}"
MONOTONIC_CLOCK_FILE="${ORCH_RESTART_MONOTONIC_CLOCK:-/proc/uptime}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
# Fleet-common heartbeat directory (read-only here: the sole use is the
# drain_check.py --fleet-dir gate below, under --drain).
#
# Its default is an ABSOLUTE path while the CLOCK_FILE default six lines down
# is $REPO_DIR-relative. That asymmetry is DELIBERATE, not an oversight, and
# "fixing" it to match its neighbour would be a fail-SOFT in the drain gate:
#   - data/fleet/ is a MACHINE-GLOBAL, CROSS-PROJECT rendezvous directory
#     (task 2395's Open-Q2, decided at decompose) -- measured 2026-08-07 and
#     again 2026-08-09 holding live heartbeats for SEVEN different projects'
#     orchestrators. It sits under dark-factory/data/ only because dark-factory
#     is the fleet HOST, not because it is a dark-factory repo artifact. Made
#     $REPO_DIR-relative, every .worktrees/<id> checkout would resolve to its
#     own EMPTY data/fleet, read ZERO heartbeats, and silently conclude the
#     fleet is absent.
#   - the deploy CLOCK, by contrast, IS a dark-factory repo artifact, for which
#     per-checkout is the correct scope. Hence the two differ.
#
# Test isolation is achieved by SETTING ORCH_FLEET_DIR
# (df_pytest_isolation._df_fleet_dir_redirect redirects the whole pytest
# session), never by changing this default. Pinned across all four mirrors --
# this line, drain_check.DEFAULT_FLEET_DIR,
# orchestrator.fleet_heartbeat.DEFAULT_FLEET_DIR and
# df_pytest_isolation.LIVE_FLEET_DIR -- by
# tests/scripts/test_orchestrator_watchdog.py::test_fleet_dir_default_matches_across_tiers
# (task 3799). Read that test before changing this value.
FLEET_DIR="${ORCH_FLEET_DIR:-/home/leo/src/dark-factory/data/fleet}"
# Shared fleet-deploy clock (task 2396, fleet-redeploy β): this script is the
# SOLE on-disk writer, stamped only once every unit has verified fresh below.
# Mirrors the coordinator's {ts, iso} state_path schema (service_restart.py
# FLEET_DEPLOY_CLOCK_RELPATH / _persist_last_fire_wall) so both the
# coordinator and scripts/orchestrator-watchdog.py read what this writes.
CLOCK_FILE="${ORCH_FLEET_DEPLOY_CLOCK:-$REPO_DIR/data/orchestrator/last_redeploy_orchestrator.json}"
# In-flight sweep lease (task 4755): the clock says when a sweep last
# FINISHED, which says nothing while one is still running. This says a sweep
# is running RIGHT NOW, and is the only coordination state the three readers
# -- the watchdog's staleness backstop, the merge-landed coordinator, and the
# watchdog's liveness probe -- have during a sweep. This script is its SOLE
# writer, as it is the clock's.
#
# $REPO_DIR-relative for exactly the same reason CLOCK_FILE above is, and
# deliberately NOT absolute like FLEET_DIR: see the FLEET_DIR comment for why
# those two differ (data/fleet/ is a machine-global cross-project rendezvous;
# both of these are dark-factory repo artifacts, for which per-checkout is the
# correct scope). Mirrors orchestrator.service_restart FLEET_LEASE_RELPATH.
# Pinned across all four mirrors -- this line, that constant,
# scripts/orchestrator-watchdog.py's FLEET_LEASE_PATH and
# df_pytest_isolation.FLEET_LEASE_RELPATH -- by
# tests/scripts/test_orchestrator_watchdog.py::test_fleet_lease_path_matches_across_tiers.
# Test isolation is achieved by SETTING ORCH_FLEET_LEASE, never by changing
# this default.
LEASE_FILE="${ORCH_FLEET_LEASE:-$REPO_DIR/data/orchestrator/fleet_redeploy_lease.json}"
# Stamped once by lease_acquire and preserved by every later rewrite, so the
# readers' age bound measures the SWEEP, not its most recent unit transition.
LEASE_STARTED_TS=""
# Busy grace of the LEGACY merge-idle gate: 600s = 10m is the settled, permanent
# value (it was 4500 = 75m until 2026-08-26). Since task 5371 it governs only
# pre-5371 units and units whose drain request is refused or unwritable, which
# are deferred while merge-busy and force-restarted once it elapses. A unit that
# has acknowledged its drain request and reports a merge verify in flight
# (verdict verifying) is awaited under the two-stage drain above, never
# force-restarted at this grace. The collision that motivated shrinking it (a
# permanently-busy unit stretching every sweep and letting a second redeploy
# fire) is history: the backstop head start (task 4754) and the in-flight fleet
# lease (task 4755) are live. The value is load-bearing for the
# DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS derivation below, which counts this 600s:
# raising it requires re-deriving that ceiling in the same commit, or a sweep
# can overrun the 14400s fleet lease.
# TRADE-OFF: a genuinely mid-merge legacy-gate unit gets 10m before it is
# force-restarted. I9 keeps that crash-safe (recover_pending_merges), but a
# long verify can lose more work.
FORCE_FIRE_AFTER_SECS="${ORCH_RESTART_FORCE_FIRE_AFTER_SECS:-600}"
DRAIN_FRESH_WINDOW_SECS="${ORCH_DRAIN_FRESH_WINDOW_SECS:-120}"
DRAIN_POLL_INTERVAL_SECS="${ORCH_DRAIN_POLL_INTERVAL_SECS:-30}"
DRAIN_UNKNOWN_GRACE_SECS="${ORCH_DRAIN_UNKNOWN_GRACE_SECS:-120}"
DRAIN_POLL_TRACE_FILE="${ORCH_DRAIN_POLL_TRACE_FILE:-}"
DRAIN_VERIFY_MAX_WAIT_SECS="${ORCH_DRAIN_VERIFY_MAX_WAIT_SECS:-11400}"
# The fleet lease max-age (ORCH_FLEET_LEASE_MAX_AGE_SECS, 14400; its readers'
# copies are pinned together) is FIXED, and this default is derived to fit
# under it -- the one home of that arithmetic. Past the ceiling a sweep can still spend, at worst:
#   - on the unit in progress when it elapses, 1080s: one that never
#     acknowledges spends a 120s opening stale grace, its 600s busy grace and a
#     final 120s stale re-probe, then a restart of TimeoutStopSec 90 +
#     VERIFY_TIMEOUT 30 + VERIFY_GRACE 120 = 240s. A verifying unit is caught
#     sooner: within one poll + one stale re-probe, 150s, before the same
#     restart.
#   - on each of up to 7 later units (8 orchestrator units run, measured
#     2026-10-21), 420s: two 30s polls to see its acknowledgement, one 120s
#     stale re-probe and the 240s restart.
# 14400 - 1080 - 7 x 420 = 10380, rounded down to 10300.
# Residual: a later unit that never acknowledges while merge-busy (pre-5371
# code, a refused request, or an unwritable request) waits out its busy grace
# instead of two polls, up to ~660s more each.
DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS="${ORCH_DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS:-10300}"
# Sweep state written by drain_request_write and read by drain_check_verdict:
# the requested_ts this sweep wrote for each unit (cleared for a unit that
# refuses it).
declare -A DRAIN_REQUESTED_TS=()
# The sweep-wide ceiling's clock, stamped once just before the restart loop,
# and whether drain_sweep_ceiling_announce has already printed its one line.
DRAIN_SWEEP_STARTED_AT=0
DRAIN_SWEEP_CEILING_ANNOUNCED=0
# Return channel for drain_await_fresh -- never declare 'local' anywhere
# (full contract and incident rationale live in drain_await_fresh's own
# docstring, task 3852).
_DRAIN_VERDICT=""

# The lease functions are defined HERE, above the argument parser, while every
# other function in this script is defined below it. That is forced by the two
# ordering constraints they sit between: the EXIT trap must be armed before any
# exit is reachable (so it has to be installable this early), and the lease must
# be acquired only AFTER parsing (so a rejected argument never writes one).
# tests/scripts/test_restart_all_orchestrators.py and
# scripts/tests/test_restart_all_orchestrators.py pin both halves.

lease_set_current_unit() {
    # $1 = the unit being restarted right now, "" before the loop begins.
    #
    # Also THE writer -- lease_acquire below is this plus the started_ts stamp,
    # rather than a second copy of the printf. Atomic mktemp-sibling + `mv -f`
    # exactly like stamp_fleet_deploy_clock, so a reader polling this file
    # always sees either the whole previous body or the whole new one.
    #
    # Deliberately NOT carrying the clock's `source`/`pytest_session`
    # provenance keys. Those exist so deploy_clock_change_report can DOWNGRADE
    # a benign production redeploy observed during a test run; a lease has no
    # benign-external-write case at all, so any write to the real lease path
    # during a test run must stay FALSIFIED and fail the run.
    local lease_dir tmp_file
    lease_dir="$(dirname "$LEASE_FILE")"
    mkdir -p "$lease_dir"
    tmp_file="$(mktemp "$lease_dir/.fleet_redeploy_lease.XXXXXX")"
    printf '{"pid": %s, "started_ts": %s, "current_unit": "%s"}\n' \
        "$$" "$LEASE_STARTED_TS" "$1" > "$tmp_file"
    mv -f "$tmp_file" "$LEASE_FILE"
}

lease_acquire() {
    LEASE_STARTED_TS="$(date +%s)"
    lease_set_current_unit ""
}

lease_release() {
    # Removes the lease ONLY if it is still the one this process wrote.
    #
    # The pid check is not defensiveness: the fixed transient-unit-name guard
    # stops the staleness backstop running two sweeps at once, but the
    # merge-landed coordinator uses a DIFFERENT transient unit name and is not
    # covered by it -- which is the overlap task 4755 exists to close. Under an
    # unconditional `rm -f`, the shorter of two overlapping sweeps would delete
    # the longer one's lease on its way out, re-arming all three readers while
    # units are still being restarted.
    #
    # Matched against the format this script itself writes, and kept to
    # coreutils: the one python3 call in this file (drain_check_verdict) is
    # reached only under --drain, so a python3 dependency on a path that EVERY
    # invocation takes would be new.
    if grep -q "\"pid\": $$," "$LEASE_FILE" 2>/dev/null; then
        rm -f "$LEASE_FILE"
    elif [[ -e "$LEASE_FILE" ]]; then
        echo "leaving the in-flight fleet-redeploy lease in place: it belongs to another sweep, not to pid $$" >&2
    fi
    # Never let this trap decide the script's exit status: `set -e` is in force
    # inside an EXIT trap too, so a non-zero last command here would replace the
    # status the sweep actually earned.
    return 0
}

drain_request_path() {
    # $1 = unit name.  Mirrors orchestrator.fleet_drain.drain_request_path.
    printf '%s/%s.drain.json' "$FLEET_DIR" "$1"
}

drain_request_write() {
    # $1 = unit name.  Writes the unit's drain request atomically (mktemp
    # sibling + `mv -f`, like lease_set_current_unit) and records its
    # requested_ts in DRAIN_REQUESTED_TS.
    #
    # The body is the contract orchestrator.fleet_drain reads: exactly the keys
    # unit, invocation_id, sweep_pid, requested_ts. invocation_id identifies ONE
    # incarnation of the unit (systemd exports the same value to every process
    # of that service run as $INVOCATION_ID), so a request meant for the
    # process this sweep is about to replace is inert in its successor. An
    # empty or malformed InvocationID is still written, as "": the unit then
    # refuses the request with invocation_mismatch and falls back to the
    # merge-idle gate, visibly, instead of this sweep silently skipping it.
    #
    # Returns non-zero, having recorded nothing, if the file cannot be written.
    # Every step is chained with `||` because the caller invokes this from an
    # `if`, where `set -e` is off.
    local unit="$1"
    local invocation_id requested_ts tmp_file
    invocation_id="$(systemctl --user show -p InvocationID --value "$unit" 2>/dev/null)" || true
    if [[ ! "$invocation_id" =~ ^[0-9a-f]{32}$ ]]; then
        invocation_id=""
    fi
    requested_ts="$(date +%s)" || return 1
    mkdir -p "$FLEET_DIR" || return 1
    tmp_file="$(mktemp "$FLEET_DIR/.${unit}.drain.XXXXXX")" || return 1
    printf '{"unit": "%s", "invocation_id": "%s", "sweep_pid": %s, "requested_ts": %s}\n' \
        "$unit" "$invocation_id" "$$" "$requested_ts" > "$tmp_file" || return 1
    mv -f "$tmp_file" "$(drain_request_path "$unit")" || return 1
    DRAIN_REQUESTED_TS["$unit"]="$requested_ts"
}

drain_request_release() {
    # $1 = path of a drain request.  Removes it ONLY if this sweep wrote it,
    # for exactly the reason lease_release checks its pid: a request of another
    # sweep's is its to remove, and an unconditional `rm -f` here would lift
    # the admission halt that sweep is still waiting on.  Matched against the
    # format drain_request_write emits.  Never fails (it runs in the EXIT trap,
    # where a non-zero status would replace the sweep's own).
    if grep -q "\"sweep_pid\": $$," "$1" 2>/dev/null; then
        rm -f "$1"
    elif [[ -e "$1" ]]; then
        echo "leaving the drain request ${1} in place: it belongs to another sweep, not to pid $$" >&2
    fi
    return 0
}

drain_requests_release_all() {
    # Every request in the fleet dir this sweep wrote, whether or not it got as
    # far as recording it -- globbed rather than read from DRAIN_REQUESTED_TS so
    # a sweep killed between a write and its bookkeeping still cleans up.
    # Only under --drain: a plain sweep wrote none and reads nothing here.
    local request
    if [[ $DRAIN_ENABLED -eq 1 ]]; then
        for request in "$FLEET_DIR"/*.drain.json; do
            if [[ -e "$request" ]]; then
                drain_request_release "$request"
            fi
        done
    fi
    return 0
}

release_sweep_state() {
    # The EXIT trap.  Requests first, so no halt outlives the lease that says
    # a sweep is running.
    drain_requests_release_all
    lease_release
}

DRAIN_ENABLED=0
for arg in "$@"; do
    case "$arg" in
        --drain)
            DRAIN_ENABLED=1
            ;;
        *)
            echo "ERROR: unexpected argument: $arg" >&2
            exit 1
            ;;
    esac
done

# Arm FIRST, acquire second: an exit between the two is harmless because
# `rm -f` is idempotent, whereas the reverse order strands a lease on any
# failure inside lease_acquire. Both must precede the first line that can call
# a function, so that an `exit` inside a function body -- drain_gate's
# _drain_validate_verdict abort, say -- cannot escape the release.
#
# The TERM and INT traps exist so a signalled sweep ROUTES THROUGH the EXIT
# trap: an untrapped SIGTERM kills the shell without running one, which is how
# an operator stopping a sweep would otherwise strand a lease for the readers'
# whole max-age bound. SIGKILL is uncatchable by construction and DOES strand
# it -- that is precisely why the readers bound the lease's age and never trust
# its presence alone.
trap release_sweep_state EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
# Unconditional, not only under --drain: a non-drain sweep is still a fleet
# restart that the other tiers must not stack on top of.
lease_acquire

monotonic_secs() {
    # MONOTONIC_CLOCK_FILE's first field, truncated to whole seconds. A last
    # line with no newline still reads; a reading that is not a decimal count
    # bash arithmetic reads as such (unreadable, empty, non-numeric, or with a
    # leading zero, which it reads as octal) is refused. A wait has no deadline
    # without its clock, so every caller ends the sweep on a refusal:
    # `now="$(monotonic_secs)" || exit 1`.
    local reading=""
    read -r reading _ < "$MONOTONIC_CLOCK_FILE" || true
    reading="${reading%%.*}"
    if [[ ! "$reading" =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "ERROR: cannot read a seconds count from monotonic clock ${MONOTONIC_CLOCK_FILE}" >&2
        return 1
    fi
    printf '%s\n' "$reading"
}

read_field() {
    # $1 = `systemctl show` output blob, $2 = field name
    printf '%s\n' "$1" | grep "^$2=" | cut -d= -f2-
}

get_state() {
    # $1 = unit name
    systemctl --user show -p "$FIELDS" "$1"
}

restart_and_verify() {
    # $1 = unit name.  Returns 0 on verified-fresh restart, 1 otherwise.
    local unit="$1"
    local baseline baseline_pid baseline_mono state pid active mono deadline now
    baseline="$(get_state "$unit")"
    baseline_pid="$(read_field "$baseline" MainPID)"
    baseline_mono="$(read_field "$baseline" ActiveEnterTimestampMonotonic)"

    echo "Restarting ${unit} (baseline MainPID=${baseline_pid})..."
    systemctl --user restart "$unit"

    echo -n "Verifying fresh start for ${unit}..."
    now="$(monotonic_secs)" || exit 1
    deadline=$(( now + VERIFY_TIMEOUT ))
    while [[ $now -lt $deadline ]]; do
        state="$(get_state "$unit")"
        pid="$(read_field "$state" MainPID)"
        active="$(read_field "$state" ActiveState)"
        mono="$(read_field "$state" ActiveEnterTimestampMonotonic)"
        # ActiveEnterTimestampMonotonic (+ ActiveState=active + a live pid) is
        # the authoritative freshness signal.  PID inequality is NOT required:
        # the kernel can reuse the old MainPID for the new process, which
        # would make a clean restart look spuriously stale.
        if [[ "$pid" -gt 0 && "$active" == "active" && "$mono" -gt "$baseline_mono" ]]; then
            echo " OK (new MainPID=${pid})"
            return 0
        fi
        sleep 1
        now="$(monotonic_secs)" || exit 1
    done

    # Grace re-probe (task 2961): VERIFY_TIMEOUT expired without seeing a
    # fresh ActiveEnterTimestampMonotonic, but a slow-draining unit's actual
    # stop/start can still be in flight underneath a superseded/canceled
    # restart job -- declaring FAILED here, before that in-flight start has
    # had a chance to land, produces a false failure/escalation for a unit
    # that verifies fresh moments later. Re-probe on the same cadence for up
    # to VERIFY_GRACE more seconds before giving up for real.
    echo -n " not yet fresh after ${VERIFY_TIMEOUT}s, re-probing for up to ${VERIFY_GRACE}s more..."
    deadline=$(( now + VERIFY_GRACE ))
    while [[ $now -lt $deadline ]]; do
        state="$(get_state "$unit")"
        pid="$(read_field "$state" MainPID)"
        active="$(read_field "$state" ActiveState)"
        mono="$(read_field "$state" ActiveEnterTimestampMonotonic)"
        if [[ "$pid" -gt 0 && "$active" == "active" && "$mono" -gt "$baseline_mono" ]]; then
            echo " OK (new MainPID=${pid}, verified fresh during grace re-probe)"
            return 0
        fi
        sleep 1
        now="$(monotonic_secs)" || exit 1
    done
    echo " FAILED"
    return 1
}

drain_check_verdict() {
    # $1 = unit name.  Prints exactly one of idle/busy/verifying/overdue/
    # refused/stale/absent to stdout -- never more, never less -- regardless
    # of what drain_check.py
    # itself produced.  If the python3 invocation fails to exit 0 (e.g.
    # python3 missing from PATH, or a future drain_check.py change that
    # raises before -- or after partially printing -- a verdict), any
    # output it did produce is discarded and the result is "absent" --
    # fail-toward-convergence, same as an unreadable heartbeat file --
    # rather than aborting the entire restart-all run under `set -e`.  If
    # it exits 0 but the captured output is not exactly one recognized
    # token (e.g. a future change emits a partial token plus a trailing
    # line), that is ALSO coerced to "absent" rather than trusted verbatim,
    # so a malformed or multi-line reading can't silently misclassify the
    # downstream verdict string comparisons.  The drain gate
    # must not become a hard dependency on drain_check.py always behaving.
    # stderr is left unsuppressed so a real failure is still visible in the
    # script's own output.
    local raw verdict
    local -a requested_ts_args=()
    if [[ -n "${DRAIN_REQUESTED_TS[$1]:-}" ]]; then
        requested_ts_args=(--drain-requested-ts "${DRAIN_REQUESTED_TS[$1]}")
    fi
    raw="$(python3 "$SCRIPT_DIR/drain_check.py" --unit "$1" --fleet-dir "$FLEET_DIR" \
        --fresh-window "$DRAIN_FRESH_WINDOW_SECS" ${requested_ts_args[@]+"${requested_ts_args[@]}"})" || raw="absent"
    case "$raw" in
        idle|busy|verifying|overdue|refused|stale|absent) verdict="$raw" ;;
        *)                      verdict="absent" ;;
    esac
    # POLL LEDGER (task 4486), off unless ORCH_DRAIN_POLL_TRACE_FILE is set.
    # Written HERE because this function is the single funnel every `python3
    # drain_check.py` invocation passes through -- drain_await_fresh's opening
    # poll, its in-loop re-polls, and drain_gate's busy poll loop -- so one
    # write site yields a COMPLETE ledger. It records the COERCED verdict, not
    # $raw, so the ledger's vocabulary is exactly the seven tokens the gate
    # branches on, and a reading the gate never acted on cannot appear in it.
    #
    # An `if` block, never `[[ -n ... ]] && printf ...`: as a trailing command
    # the latter returns non-zero when the knob is unset and `set -e` would
    # read that as this function failing. `|| true` guards the same class of
    # hazard one remove out -- this function is only ever called via command
    # substitution assigned to a plain variable, so a failed `>>` must never
    # be able to abort a whole fleet redeploy over a mis-typed operator path.
    # NO `2>/dev/null`: bash's own diagnostic stays on stderr, so an operator
    # who set the knob and got no trace is told why (no-silent-fail-soft).
    if [[ -n "$DRAIN_POLL_TRACE_FILE" ]]; then
        printf '%s\t%s\n' "$verdict" "$1" >> "$DRAIN_POLL_TRACE_FILE" || true
    fi
    # LAST, so the function's exit status stays that of its contractual output.
    printf '%s\n' "$verdict"
}

drain_await_fresh() {
    # $1 = unit name.  Waits up to DRAIN_UNKNOWN_GRACE_SECS for a stale or
    # absent heartbeat to become fresh (idle or busy), re-polling every
    # DRAIN_POLL_INTERVAL_SECS.  Contract: sets the module-global
    # _DRAIN_VERDICT to the resulting verdict -- idle or busy if a fresh
    # reading appeared before the grace elapsed, or the original
    # stale/absent verdict if the grace elapsed with no fresh reading
    # (fail-toward-convergence: the caller proceeds with the restart) --
    # returns 0, and prints nothing to stdout.
    #
    # That stdout silence is unchanged and load-bearing (see drain_gate's
    # callers and test_idle_unit_restarts_transparently_with_no_defer_line).
    # The poll loop's observability seam is drain_check_verdict's
    # ORCH_DRAIN_POLL_TRACE_FILE ledger, a FILE precisely so seeing the loop
    # iterate costs this contract nothing.
    #
    # MUST be invoked as a plain command, e.g. `drain_await_fresh "$unit"`
    # then read `$_DRAIN_VERDICT` -- and MUST NEVER be called via command
    # substitution (`verdict="$(drain_await_fresh "$unit")"`). Command
    # substitution runs this function's poll loop inside a forked
    # subshell; a SIGKILL of the top-level script pid does not reach that
    # subshell, so it survives, reparents to systemd --user, and keeps
    # forking one `python3 drain_check.py` per DRAIN_POLL_INTERVAL_SECS
    # for up to DRAIN_UNKNOWN_GRACE_SECS more -- an orphan observed
    # running for ~27.8h in the wild before being manually reaped (task
    # 3852).
    #
    # The reset below (before anything else, including the BASH_SUBSHELL
    # check) and that check itself are this function's own two-part guard
    # of the contract above; drain_gate's _drain_validate_verdict is a
    # further, independent backstop -- see that function for why it is
    # still needed even with this guard in place (task 3852).
    _DRAIN_VERDICT=""
    if [[ ${BASH_SUBSHELL:-0} -ne 0 ]]; then
        echo "BUG(task 3852): drain_await_fresh must run in the main shell, not a subshell (BASH_SUBSHELL=$BASH_SUBSHELL); its poll loop would survive a kill of the top-level script pid" >&2
        return 1
    fi
    local unit="$1"
    local grace_start now
    _DRAIN_VERDICT="$(drain_check_verdict "$unit")"
    grace_start="$(monotonic_secs)" || exit 1
    while [[ "$_DRAIN_VERDICT" == "stale" || "$_DRAIN_VERDICT" == "absent" ]]; do
        now="$(monotonic_secs)" || exit 1
        if [[ $(( now - grace_start )) -ge $DRAIN_UNKNOWN_GRACE_SECS ]]; then
            break
        fi
        sleep "$DRAIN_POLL_INTERVAL_SECS"
        _DRAIN_VERDICT="$(drain_check_verdict "$unit")"
    done
    return 0
}

_drain_validate_verdict() {
    # $1 = unit name (for the error message only), $2 = verdict to check.
    # Defensive backstop, independent of drain_await_fresh's own guard
    # (task 3852): drain_gate must never branch on a verdict that is not
    # one of the seven tokens drain_check_verdict can produce -- mirroring
    # the token-whitelist coercion drain_check_verdict already applies to
    # its own python3 subprocess output. It earns its keep even with
    # drain_await_fresh's BASH_SUBSHELL guard in place because that guard
    # can be silently defeated: combining the declaration with the
    # command substitution, e.g. `local verdict="$(drain_await_fresh
    # "$unit")"`, makes bash report the exit status of `local` (always 0)
    # rather than the subshell's, so `set -e` never sees the failure
    # (shellcheck SC2155) and the run would otherwise continue on
    # whatever verdict resulted. Aborting loudly here on any unrecognized
    # value is the alternative to drain_gate silently falling through
    # into its busy-defer branch (withholding a restart for up to
    # FORCE_FIRE_AFTER_SECS) for a unit that was actually stale/absent.
    case "$2" in
        idle|busy|verifying|overdue|refused|stale|absent) ;;
        *)
            echo "BUG(task 3852): drain_await_fresh produced verdict '$2' for unit $1" >&2
            exit 1
            ;;
    esac
}

drain_sweep_ceiling_spent() {
    # $1 = a monotonic_secs reading.
    [[ $(( $1 - DRAIN_SWEEP_STARTED_AT )) -ge $DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS ]]
}

drain_sweep_ceiling_announce() {
    # $1 = the unit the sweep is on when it first finds the ceiling spent,
    # $2 = the monotonic_secs reading it found it spent at.
    if [[ $DRAIN_SWEEP_CEILING_ANNOUNCED -eq 0 ]]; then
        DRAIN_SWEEP_CEILING_ANNOUNCED=1
        echo "sweep-wide drain verify-wait ceiling of ${DRAIN_SWEEP_VERIFY_MAX_WAIT_SECS}s spent after $(( $2 - DRAIN_SWEEP_STARTED_AT ))s, at ${1}; this and later units are force-restarted at their first acknowledged poll"
    fi
}

drain_gate() {
    # $1 = unit name.  Only called when --drain was passed.  Asks $1 to stop
    # admitting merges (Stage A), then blocks (poll-and-recheck) until it is
    # safe to restart it (Stage B).
    #
    # - idle (fresh, merge_idle -- or, once the unit has acknowledged this
    #   sweep's drain request, nothing in flight) returns immediately
    #   (transparent), or with a "resuming" line if it had been waiting.
    # - overdue (every in-flight merge verify is past its own command timeout)
    #   restarts at once: that verify is about to be killed regardless.
    # - stale/absent (heartbeat missing or too old) is given a bounded
    #   ORCH_DRAIN_UNKNOWN_GRACE_SECS grace via drain_await_fresh: a fresh
    #   reading that appears during the grace re-classifies into the branches
    #   here; if the grace elapses with the heartbeat still stale/absent, the
    #   restart proceeds anyway (fail-toward-convergence -- the opposite fail
    #   direction from a confirmed-busy unit, which fails toward protecting the
    #   merge).
    # - refused (the unit declined this sweep's drain request) falls back to
    #   the merge-idle gate for THAT unit: its requested_ts is dropped, so every
    #   later poll classifies by merge_idle exactly as before 5371, and it is
    #   then treated as busy/idle below.
    # - busy (fresh, mid-merge) defers with a journal line and polls every
    #   DRAIN_POLL_INTERVAL_SECS until the unit drains or FORCE_FIRE_AFTER_SECS
    #   elapses, at which point it force-proceeds anyway.  That deadline is
    #   anchored ONCE, from when this unit first went busy, so a busy<->
    #   stale/absent (or busy<->verifying) oscillation cannot keep deferring
    #   the forced restart indefinitely.
    # - verifying (a merge verify is still inside its own deadline) waits
    #   WITHOUT the busy grace -- killing the verify is exactly what the grace
    #   would do -- bounded instead by DRAIN_VERIFY_MAX_WAIT_SECS from this
    #   unit's request and by the sweep-wide ceiling: once that is spent, a
    #   verifying unit is restarted at once.
    #
    # A unit that goes stale/absent while waiting is not held for the rest of
    # the wait: a dead unit isn't merging, so it drops into the same bounded
    # drain_await_fresh handling as the top-level stale/absent case.  A line is
    # printed only when the waiting verdict changes.
    local unit="$1"
    local verdict announced="" busy_start="" requested_at now
    now="$(monotonic_secs)" || exit 1
    if drain_sweep_ceiling_spent "$now"; then
        drain_sweep_ceiling_announce "$unit" "$now"
    fi
    # A request that cannot be written leaves the unit on the merge-idle gate
    # (no requested_ts recorded) -- loudly, never by aborting a fleet redeploy
    # over the drain's own plumbing.
    if drain_request_write "$unit"; then
        echo "requested a merge-admission drain on ${unit}"
    else
        echo "WARNING: could not write a drain request for ${unit} under ${FLEET_DIR}; using the merge-idle gate for it" >&2
    fi
    requested_at="$(monotonic_secs)" || exit 1
    drain_await_fresh "$unit"
    verdict="$_DRAIN_VERDICT"
    while true; do
        _drain_validate_verdict "$unit" "$verdict"
        now="$(monotonic_secs)" || exit 1
        case "$verdict" in
            refused)
                echo "drain request not honoured by ${unit}; falling back to the merge-idle gate"
                unset 'DRAIN_REQUESTED_TS[$unit]'
                drain_await_fresh "$unit"
                verdict="$_DRAIN_VERDICT"
                continue
                ;;
            idle)
                if [[ -n "$announced" ]]; then
                    echo "resuming restart of ${unit}: drained"
                fi
                return 0
                ;;
            overdue)
                echo "force-restarting ${unit}: in-flight merge verify past its own timeout"
                return 0
                ;;
            stale|absent)
                echo "proceeding with restart of ${unit}: heartbeat ${verdict} after ${DRAIN_UNKNOWN_GRACE_SECS}s grace"
                return 0
                ;;
            busy)
                if [[ -z "$busy_start" ]]; then
                    busy_start="$now"
                fi
                if [[ "$announced" != "busy" ]]; then
                    echo "deferring restart of ${unit}: mid-merge (grace $((FORCE_FIRE_AFTER_SECS / 60))m)"
                    announced="busy"
                fi
                if [[ $(( now - busy_start )) -ge $FORCE_FIRE_AFTER_SECS ]]; then
                    echo "force-restarting ${unit}: mid-merge grace of ${FORCE_FIRE_AFTER_SECS}s exceeded"
                    return 0
                fi
                ;;
            verifying)
                if drain_sweep_ceiling_spent "$now"; then
                    drain_sweep_ceiling_announce "$unit" "$now"
                    echo "force-restarting ${unit}: sweep-wide drain verify-wait ceiling spent"
                    return 0
                fi
                if [[ "$announced" != "verifying" ]]; then
                    echo "awaiting in-flight merge verify on ${unit}"
                    announced="verifying"
                fi
                if [[ $(( now - requested_at )) -ge $DRAIN_VERIFY_MAX_WAIT_SECS ]]; then
                    echo "force-restarting ${unit}: drain verify-wait cap of ${DRAIN_VERIFY_MAX_WAIT_SECS}s exceeded"
                    return 0
                fi
                ;;
        esac
        sleep "$DRAIN_POLL_INTERVAL_SECS"
        verdict="$(drain_check_verdict "$unit")"
        if [[ "$verdict" == "stale" || "$verdict" == "absent" ]]; then
            # Stopped heartbeating mid-wait -- apply the shorter bounded grace
            # instead of continuing to wait out the full one.  "stale" marks
            # the change of verdict, so a unit that comes back busy defers
            # again, and one that comes back idle says it is resuming.
            announced="stale"
            drain_await_fresh "$unit"
            verdict="$_DRAIN_VERDICT"
        fi
    done
}

stamp_fleet_deploy_clock() {
    # Atomically stamps CLOCK_FILE with the current epoch/UTC-ISO time:
    # mktemp a sibling file IN the same directory, write it, then `mv -f`
    # onto CLOCK_FILE (same-filesystem rename -- atomic). Schema is {ts,
    # iso, source, pytest_session}; the {ts, iso} half matches the
    # coordinator's _persist_last_fire_wall, so float(raw['ts']) reads it
    # identically from either writer. Called ONLY from the
    # all-units-verified-fresh exit-0 path below -- never on a failed/partial
    # verify or the early no-running-units exit -- so a failed fleet restart
    # can never silence the watchdog backstop (I2).
    #
    # `source` and `pytest_session` are ADDITIVE (task 4823) and inert to
    # every reader -- all three extract `ts` and nothing else. They mirror
    # df_pytest_isolation.py::CLOCK_PROVENANCE_SOURCE_KEY /
    # ::CLOCK_PROVENANCE_SESSION_KEY / ::PYTEST_SESSION_TOKEN_ENV, which
    # df_pytest_isolation.py::deploy_clock_change_report reads and is the one
    # place that explains what they are for. Neither side can import the
    # other, so both mirrors are pinned together by
    # tests/scripts/test_restart_all_orchestrators.py.
    #
    # The one contract this writer must hold on its own: `pytest_session` is
    # ALWAYS present, empty included. Empty is the positive statement "no
    # pytest session was an ancestor of this write"; an OMITTED key is
    # indistinguishable from a pre-4823 writer and fails the run.
    local clock_dir tmp_file raw_token session_token
    clock_dir="$(dirname "$CLOCK_FILE")"
    mkdir -p "$clock_dir"
    tmp_file="$(mktemp "$clock_dir/.last_redeploy_orchestrator.XXXXXX")"
    # printf cannot escape JSON, so an env value carrying a quote, a
    # backslash or a newline could otherwise emit a syntactically broken
    # clock file -- and scripts/_watchdog_state.py::read_clock_epoch fails
    # OPEN on a corrupt body, which would disarm the very min-interval cap
    # this stamp exists to arm. A uuid4().hex passes through untouched.
    raw_token="${DF_PYTEST_SESSION_TOKEN:-}"
    session_token="$(printf '%s' "$raw_token" | tr -cd '[:alnum:]_-')"
    # Sanitising must never MANUFACTURE the empty token. Empty is not a
    # neutral fallback here: it is the one value that forgives a change, so a
    # token that stripped down to nothing would forgive precisely the
    # test-spawned write it proves. Any loss at all becomes a non-empty
    # sentinel, which keeps the guard on its accusing path -- fail-closed, as
    # the pytest side is throughout.
    [[ "$raw_token" == "$session_token" ]] || session_token="unsanitizable"
    printf '{"ts": %s, "iso": "%s", "source": "%s", "pytest_session": "%s"}\n' \
        "$(date +%s)" "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)" \
        "restart-all-orchestrators.sh" "$session_token" > "$tmp_file"
    mv -f "$tmp_file" "$CLOCK_FILE"
}

# Enumerate running orchestrator units at run time (robust to which projects
# are enabled on this host), deferring SELF_UNIT to the end.
mapfile -t running_units < <(
    systemctl --user list-units 'orchestrator-*.service' \
        --state=running --no-legend --plain 2>/dev/null | awk '{print $1}'
)

if [[ ${#running_units[@]} -eq 0 ]]; then
    echo "No running orchestrator-*.service units found; nothing to restart."
    exit 0
fi

ordered_units=()
self_present=0
for unit in "${running_units[@]}"; do
    if [[ "$unit" == "$SELF_UNIT" ]]; then
        self_present=1
    else
        ordered_units+=("$unit")
    fi
done
if [[ $self_present -eq 1 ]]; then
    ordered_units+=("$SELF_UNIT")
fi

echo "Restarting ${#ordered_units[@]} orchestrator unit(s): ${ordered_units[*]}"

# The sweep's first clock read, so a clock monotonic_secs refuses ends the
# sweep before any unit is gated or restarted.
DRAIN_SWEEP_STARTED_AT="$(monotonic_secs)" || exit 1
failures=()
for unit in "${ordered_units[@]}"; do
    # Before the gate, not after it: a unit deferred for its whole busy grace
    # is still the unit this sweep is working on, and the liveness probe scopes
    # its stand-down on exactly this field.
    lease_set_current_unit "$unit"
    if [[ $DRAIN_ENABLED -eq 1 ]]; then
        drain_gate "$unit"
    fi
    if ! restart_and_verify "$unit"; then
        failures+=("$unit")
    fi
    if [[ $DRAIN_ENABLED -eq 1 ]]; then
        drain_request_release "$(drain_request_path "$unit")"
    fi
done

if [[ ${#failures[@]} -gt 0 ]]; then
    echo "ERROR: restart did not verify fresh for: ${failures[*]}" >&2
    exit 1
fi

# Clock first, lease second -- automatic, but easy to misread as unordered.
# The stamp runs here, `exit 0` below fires the EXIT trap, and only then is the
# lease released. Inverting it would open a window in which no sweep is
# declared in flight and no completion has been recorded yet, which is exactly
# the gap the two files close between them. I2 is untouched: this remains the
# only call site, so a failed or partial verify still never stamps.
stamp_fleet_deploy_clock

echo "All ${#ordered_units[@]} orchestrator unit(s) restarted and verified fresh."
exit 0
