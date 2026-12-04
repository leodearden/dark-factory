# Project slice CPU weights: values, evidence and pre-registered readout (task 9984, 2026-12)

Task 9984 moves both layers of CPU weight in a project slice into per-project
config, `project_slice.cpu_weight` and `project_slice.service_cpu_weight`
(`orchestrator/src/orchestrator/config.py::ProjectSliceConfig`). Startup step
`1c1i` applies them. The contract is `docs/cgroup-slice-topology.md` §Slice
weight. This file records the values, the evidence behind them, and the readout
fixed before any data from after the change exists.

## 1. Values and evidence

### (a) Cross-project: every project slice stays at 100

Each `df-<project_id>.slice` keeps CPUWeight 100, now set through
`project_slice.cpu_weight` rather than a code constant.

Demand, from `data/load-samples.db` `consumer_cpu_usec` (task 10456),
2026-11-22T14:00Z to 2026-12-03T18:52Z, in mean cores:

| project | total | verify scopes | service |
|---|---|---|---|
| dark_factory | 11.0 | 6.6 | 4.2 |
| reify | 6.1 | 4.2 | 1.8 |
| solar_challenge_platform | 2.2 | | |
| solar_challenge | 1.6 | | |
| stream_touch | 0.7 | | |
| pump_web_ui, know_live, autopilot_video | about 0.01-0.02 each | | |

cpu.weight is work-conserving and max-min fair, so at equal weights every small
project gets its whole demand. An unequal ratio would only re-divide CPU between
dark_factory and reify. It would also rank the projects, and that is Leo's
decision, not yet made: `plans/cross-project-weights-study-2026-11-12/REPORT.md`
§9 decision 1, and `plans/cross-project-weights-study-2026-11-12/rulings.md`
§"Relative importance of the projects" (no document ranks them). Whether a low
project weight counts as throttling merge verify, which the 2026-09-07 directive
forbids, is his question too (`rulings.md` R4, reading (a)).

**An untested lever.** The 2026-12-04 infra-suite study
(`/home/leo/.claude/spawn-briefs/reify-infra-pool-wall/report.md`) puts reify's
infra-suite slowdown since 2026-11-19 on host pressure. I/O and CPU carry about
equal weight and swap is a third component. No single consumer tracks the
slowdown (|r| ≤ 0.44 by day), and reify's verify scopes stall on CPU about 11%
of the time. A slice weight reaches only the CPU part that other projects'
CPU causes, and does nothing for I/O or swap. The study did not test it. With a
ruling, testing it is a per-project yaml edit and a restart, read with §2's
commands.

### (b) Intra-slice: merge 100, service 33, task scopes 33, background 10

The verify scope weights (`verify_cgroup_cpu_weight_merge/task/background`) are
unchanged. The service, `orchestrator-<project>.service`, holds the daemon and
its agents and is the fourth sibling. It was at systemd's default 100, level with
merge. It is now 33, so merge:service is 3:1, the same as merge:task.

- **The finding.** `plans/7112-verify-scope-weight-share/REPORT.md` §2: once the
  daemon sits in the slice (task 9985), a service at 100 halves a merge's
  entitlement at the 07:20Z demand, 3.09 to 1.50 cores. §5: with the service at
  33, water-filling the same claims gives a merge 2.10 cores, at least the flat
  layout's 2.07.
- **Reify's phase-report evidence.**
  `/home/leo/src/reify/plans/local-merge-weight-experiment-2026-12.md` §1(b):
  `debug_nextest` grew +4.1 [+0.3, +8.0] and +6.5 [+0.9, +14.7] min in
  verify-runs strata 2 and 3 after 9985, and +0.4 with no agent cargo.
- **Reify 8827 folded here.** Reify's merge-weight 100 → 300 A/B gives the same
  3:1 merge:service ratio for reify alone, under a six-week reify config freeze.
  Leo chose to fold it into this task ('fold', reify esc-11083-1, 2026-12-04;
  that study §3 route (2)). The service weight covers every project and needs
  no freeze.
- **CPU stall**, s/s, same window as (a): dark_factory verify 0.53, dark_factory
  service 0.19, reify verify 0.23, reify service 0.10.
- **The cost is the agents'.** With merge, the service and one task scope
  contending, the service's share falls from 100/233 (43%) to 33/166 (20%).
  That is accepted because agents are meant to yield to verify
  (`orchestrator/src/orchestrator/config.py::CpuPriorityConfig`), and because
  dark_factory's verify scopes stall more than any other leaf. The §2 revert
  rule guards it. A task scope's share rises: 33/166, against 33/233 before
  and 33/433 under 8827's merge 300.
- **10 was rejected.** Under full contention the service, which holds the
  scheduler, the merge worker and the escalation MCP, would get about 5% of its
  slice. That is a liveness risk with no data behind it. Inside the service the
  daemon keeps its floor by nice (0, against agents at 10).

## 2. Pre-registered readout

Fixed in this file before the B window exists. A follow-up task with a delayed
milestone runs it, and appends §3 Readout here.

**T0, per project.** The first `orchestrator-<project>.service` start whose
step-1c1i INFO line reads `its service orchestrator-<project>.service has
CPUWeight=33` (`journalctl --user -u orchestrator-<project>.service`). If the
journal no longer holds it, use the first daemon start after task 9984's merge
commit, and say so.

**Windows.** A = [T0 − 14d, T0), B = [T0, T0 + 14d).

### Reify benefit (reported, never gates)

```
python3 /home/leo/src/reify/scripts/verify-ledger.py phase-report \
  --ledger-dir /home/leo/src/reify/data/verify-logs \
  --window A=<T0-14d>/<T0> --window B=<T0>/<T0+14d> \
  --min-samples 10 --seed 0 --compare A B
# repeat with --stratify agent-cargo, with --action lint, and with --role task --action test
```

- **Primary:** `debug_nextest` `median_diff` (B − A) in verify-runs strata 2
  and 3, and in agent-cargo strata ≥ 1.
- **Also reported:** the test-leg wall. The reify study's minimum detectable
  effect is 7-14 min on the wall and 2.5-4.5 min on `debug_nextest`, and drift
  at constant weight was as large as the effect sought (-13.4 min on one
  flat-era pair, that study §2). A null wall result says nothing.
- **"Reaches the CPU-bound phase"** only if `debug_nextest` B − A ≤ −3 min with
  the 95% interval excluding 0. The benefit side never reverts anything.

### Cost side, per project with verify scopes (dark_factory, reify, solar_challenge_platform)

- Mean `own_cpu_some10` and `consumer_cpu_usec` of
  `orchestrator-<project>.service`, from `data/load-samples.db`.
- Landings per UTC day: `merge_finalized` events with `state` `done` in that
  project's `data/orchestrator/runs.db`.
- If task 10463 has landed: `scripts/resource_report.py costs` per verify role.

**Revert rule.** Set `project_slice.service_cpu_weight: 100` in that project's
yaml and restart it only if BOTH hold:

1. B's mean landings per day are below A's, with a 95% bootstrap interval over
   days excluding 0;
2. the service's mean `own_cpu_some10` is higher in B than in A.

Otherwise keep 33. Requiring both keeps a quieter week from reading as harm.

### Confounds, logged per arm, not frozen

Daemon restarts and deploys; `verify_*` yaml edits; reify infra-suite
membership changes; host PSI cpu, io and memory means and swap-in from
`data/load-samples.db`.

Whether reify's governed sub-slices are active (reify task 5908). The topmost,
`df-reify-governed.slice`, is a sibling of `orchestrator-reify.service` at a
weight reify sets (`scripts/lib_cgroup.sh::cgroup_set_slice_weight`), so
activating it between A and B moves the service's share for a reason other
than this change. The reify readout logs it per arm.

## 3. Not in scope

- `df.slice` against `app.slice`: `docs/cgroup-slice-topology.md`
  §Consequences (b).
- Memory limits: size any against anon, never `memory.current`
  (`plans/cross-project-weights-study-2026-11-12/REPORT.md` §8).
- Laptop: no daemon runs there, so neither weight is set.
