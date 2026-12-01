# Evidence for `plans/rotating-merge-test-schedule-prd.md`

Gathered 2026-12-01 by an agent team against main `7a08281d93`: seven measurement and mapping seats, two design
seats, a second backtest, then two critic passes and a substrate check of the assembled draft. Every figure the PRD
quotes is listed here with the seat that produced it and the rule it was counted under. Seat names: M1 (first
backtest), M2 (red-main episodes), M3 (cost and queue inputs), M4 (second backtest), U1a and U1b (code maps), U2
and U3 (plan maps), D1 (schedule design, with its own simulator), D2 (late-failure design), C1 (critic), V1
(substrate check).

The seat reports, scripts and tables are on the authoring host under
`data/rotating-merge-test-schedule-2026-12-01/` (untracked; `seat-reports/` holds one report per seat, `M1/` to
`M4/`, `D1/` and `D2/` the scripts and tables). They rest on a snapshot of the orchestrator event store taken
2026-12-01 12:57Z and on the per-test record of the 2026-11-29 test-informativeness study
(`data/test-info-map-2026-11-29/`, also untracked). Nothing here can be re-derived from the repository alone.

## 1. Populations

| Name | Value | Rule |
|---|---|---|
| Backtest window | 2026-08-30 to 2026-11-29: 3,317 merge verifies, 2,442 landings | M1. Every `merge_verify` event in the window, any runner, passed or failed, ordered by start. Landings are `merge_finalized` records with state `done`, de-duplicated on branch and merge sha; git merge commits alone give 2,145 because fast-forward landings leave none |
| Real catches | 151 distinct defects | M1. The 2026-11-29 study's mechanical class `real_catch` (non-test source changed between the red and the landing): 267 red runs, 233 with a resolvable test file, collapsed to 151 by "within 7 days, shares a catching file, shares a chain member or task" |
| Lower and upper defect sets | 123 and 195 | M4. Lower removes the 53 real-catch runs that M2 joined (task id, within 15 minutes) to a victim of an already red main. Upper adds the study's `test_changed` class: reds where the test file itself was edited between the red and the landing |
| A full run, per-file basis | 38,954 test-seconds over 3,128 files | M1. Per test id, summed seconds over executions at merge role in the 2026-11-20 to 11-29 record, with the study's de-duplication of the two legs that both run `tests/scripts`; summed per file. Counts every test id seen in the ten days once. With 118 files that have no timing, at the median: 39,362 over 3,246. November's cost is applied to all three months |
| Cost-and-queue window | 28 days to 2026-12-01: 1,153 landings | M3. Distinct `merge_finalized` request ids with state `done` |

## 2. Cost of the merge gate today (M3)

| Figure | Value | Rule |
|---|---|---|
| Test-seconds per full local merge verify | 31,911 (mean; median 32,617) | Sum of junit testcase time over the 11 module legs of 68 passed local verifies, 2026-11-20 to 11-29, de-duplicated as above. It is 18% below the per-file basis because one verify does not contain every test id seen in ten days. Shares of test-seconds in section 4 are on the per-file basis |
| CPU per full merge verify | 3.70 CPU-hours, 95.5% of it pytest | CPU per test-second from 86 test legs that carry a cgroup resource record, times the mean test-seconds; the remote host is assumed equal to local |
| Wall split | 87.9% pytest sessions; at least 63% test execution | Junit suite wall and session starts against the event duration; execution = test-seconds / 16 workers, serial modules / 1. Collection and start-up are not recorded for passes, so 63% is a lower bound |
| Merge verifies per landing | 1.50 (1.18 completed plus cancelled ones); 1.31 full-verify equivalents | Verifies over landings. The equivalents count a cancelled verify at its mean completed fraction (0.406) |
| Verify host-hours per landing | 0.835 (weekly 0.77 to 0.92) | Completed duration plus cancelled elapsed, summed over hosts, over landings. Reproduces the 2026-11-26 canary readout's 0.7415 for its own week |
| Share of merge verifies run remotely | 60% | 813 of 1,362 completed |
| Queue-to-land | mean 7.87 h, median 6.09 h | `merge_finalized.queue_to_land_secs`, 1,023 of 1,153 landings carry it |
| Share of queue-to-land spent with no free verify host | 83.2% | Each landing's window classed in priority order (own verify running, re-verify, failed, cancelled), the remainder split by the nearest lane heartbeat's free-host state |
| Agent spend per landing | $15.77 to $15.88 | `invocations.cost_usd` over landings. This is the API-list equivalent of work done on subscription seats, not cash |
| Seat cost per landing | $0.296 | Seven seats at $1,375 a month over 1,073 fleet landings a week (figures of `plans/verify-host-roster-and-rented-trial-prd.md`); fleet-wide, not dark_factory alone |
| Verify compute per landing on a rented host | $0.067 at full use, $0.122 at 55% use (merge plus task verify; about $0.14 with the main-tip sweep); merge verify 4.85 of 6.2 CPU-hours | CPU-hours times $252 a month for 32 threads |
| Verifies per landing after batching | 0.66 (16% of red batches unscannable) to 0.34 (all scannable), at a defect rate of 0.14 | Simulated in `plans/merge-pool-batches-prd.md` section 2 and its seat reports; the batch scan is not live. Against today's 1.50: 0.44 to 0.23 |
| Verify-cache replay share at merge role | 6.1% of merge test-seconds | 213 `merge_verify` events recorded in `log` mode from 2026-11-24; module test units that would hit, weighted by test-seconds |
| The audit's CPU | about 33 CPU-hours a day | Nine full runs at 3.70 CPU-hours. Merge verify is about 200 CPU-hours a day |

Wall and CPU removed by a schedule that removes a share f of test-seconds: f times 63% to f times 87.9% of
wall, and at most f times 95.5% of CPU. For f = 0.81: 51 to 71% of wall, 77% of CPU. These are ceilings from the
split above; no scheduled run has been timed.

## 3. Where catches come from (M1, D1, M4)

| Figure | Value | Rule |
|---|---|---|
| Files that ever caught | 78 of 3,128 | M1. Distinct test files with a `real_catch` row in the window |
| Catches by class, in a replay of the PRD's schedule | red in the previous 7 days 114, red 7 to 28 days ago 8, guard 15, rest 13 | D1 `hazards_sim.json`. Each defect assigned to the class its catching file had, first match in that order, in the simulated world of the default schedule, mean over the 8 rotation phases |
| The same in the real history | 124, 7, 11, 9 | D1 `hazards_sim.json`, `actual_detail` |
| Class hazards per file per request in a verified tree | 1.9e-3, 1.0e-4, 6.5e-6, 1.1e-6 (unrounded rest 1.13e-6) | D1. Catches over file-members examined: every member of every merge verify in the window, landed or not, times each file of the class it ran. Same simulation; fitted on the window they are scored on. The unit is a member of the verified tree, not a git commit. A catch is one of the 151 defects, so two reds count once when they are within 7 days, on one file and share a request or task |
| Guard files | 24.7% of test-seconds; catching file in 109 of 151 | M1. Files whose module mark is the whole-tree timeout, before "recently red" is given priority: 568 listed, 560 present in M1's file universe, 557 with timings (the count the PRD uses) |
| Same-package files | 22.6% of test-seconds, catching file for 6 of 151, after guard, changed and files red in 28 days. Added on top of guards and those red files: 21 more points for 14 more catches | M1. Test files under the top-level directory of a changed non-test file. The 6 is the exclusive tier count; the 14 counts every defect such a file could catch that the earlier tiers left to rotation |
| Per-file cost | median 3.45 s, 90th percentile 28.7 s, maximum 700 s; top 10% of files hold 61.3% | M1 |
| CPU-hours per catch, today's full run | rest 1,106 (8 catches, 8,850 CPU-hours), guard 27.8, red in the previous 28 days 10.6 | M4. Tiers in the order guard, changed, red in 28 days, rest. Tier test-seconds over the window as a share of a full run, times 3.70 CPU-hours, over the defects only that tier would have caught |
| `tests/repo_guards` | 22 files, 83.4 s, 0.21% of a full run | Lead, from M1's per-file table. Three of M1's seven hand-read leaks were caught by files that live there today (C1) |

## 4. Backtests of schedules

M1 and M4 replay the window with a schedule that only learns of a red in a file it actually ran (M1's "sim"
regime; using the reds of the run-everything history instead gives 7 leaks where "sim" gives 21). D1's simulator
additionally makes a late-found failure "recently red" and averages over the 8 rotation phases; it reproduces
M1's published row for "guards, changed and recently red always plus 8 slices" (35.4% and 21 leaks) exactly when
given M1's slices.

| Schedule | Share of test-seconds | Leaked defects in 13.1 weeks | Seat |
|---|---|---|---|
| Everything (today) | 100% | 0 | M1 |
| Guards, changed, red in 28 days always; the rest every 8th verify | 35.4% | 21 (9 to 22 by phase) | M1 |
| The same; the rest every 16th | 30% | 28 | M1 |
| The same; the rest every 4th | 45% | 8 | M1 |
| The same shape in D1's simulator | 36.8% | 11.1 | D1 |
| **The PRD's defaults** (value rule, leak price 25, bound 8) | **19.1%** | **18.2** (15 to 23 by phase) | D1 |
| The defaults with the bound due at N-1 as the PRD specifies | 19.7% | about 18 | D1 `final.csv` |
| The defaults when a red verify credits no file | 21.0% | about 18 | D1 `final.csv` |
| Leak price 7 / 85 / 362, bound 8 | 16.1% / 28.0% / 50.0% | 22.6 / 10.1 / 4.8 | D1 |
| Bound 4 / 16, leak price 25 | 31.8% / 12.5% | 12.5 / 24.8 | D1 |
| Defaults plus guards always | 37.5% | 10.9 | D1 |
| Defaults, rotation only, no bound | 17.8% | 18.8 | D1 |
| Defaults, slice chosen by moves of main | 20.5% | 26.2 | D1 |
| A related form: per-file intervals up to 32 landings from the same value idea, no bound, files red in 28 days always, class rates refitted weekly from earlier weeks only, the first four weeks run in full | 17.1% (weeks 5 to 14) | 19 in 9.1 weeks: 2.08 a week; lower 1.20, upper 2.95; October 3.39, November 0.97 | M4 |
| The same, fitted to 2026-10-31 and applied to November | 17.9% | 4 in November (0.97 a week) | M4 |

Three differences between D1's simulation and the PRD's rule, each of which makes the PRD's real share a little
higher than 19.1% (C1): the simulation counts the bound in landed requests and is due at N of them, where the
PRD counts moves of main and is due at N-1; its rotation counter advances only on completed verifies, where the
PRD's advances at every dispatch and about a fifth of dispatches are cancelled; it credits every selected file
that did not fail in a red verify, where the PRD credits no file of a red module.

Detection delay of a leak at the PRD's defaults (D1): mean 3.5 verifies, 3.0 hours, 2.1 other landings; worst 9
verifies, 11.5 hours, 14 other landings. In a model of a full run of main starting 9 times a day beside a
schedule of "guards, changed and recently red always, the rest every 8 landings" (M4, 20 seeds): mean delay
2.25 hours and maximum 4.0, against 4.3 and 24.3 without it; 60% of leaks are found first by that run. Counting
such a run's green pass as a run of every file: 29.1% of seconds and 30.6 leaks, against 29.6% and 31 for a
slightly longer interval without it.

Share of test-seconds the value rule runs by number of new requests in the tree, at the default prices and
start hazards (lead and C1, from M1's per-file seconds; computed, not backtested): files of non-negative value
alone 2.5% at 1, 12.8% at 4, 23.3% at 8, 31.7% at 12, 48.3% at 24; with one eighth of the rest added, 14.6%,
23.7%, 32.9%, 40.2%, 54.8%. Recently red files, changed files and bound-forced files come on top (about 5
points at 1).

Hand reading: M1 read 7 leaked events (5 plausibly or clearly real convention-check failures, 1 weaker, 1
doubtful); M4 read 5 (2 real guard failures, 2 not the change's fault, 1 shutdown artefact). No behaviour bug in
product code was found among them.

Weaknesses that bear on every row: 151 defects is a small sample and October's rate was about four times
November's; D1's class rates are fitted in sample (with M1's rates the default point is 17.6% and 22.1 leaks);
34 of 267 real-catch runs had no resolvable file and are not counted; the schedule's effect on what agents ship
cannot be backtested; shares are test-seconds, not wall time.

## 5. What a red main costs today (M2)

| Figure | Value | Rule |
|---|---|---|
| Episodes | 28 in 2026-08-30 to 2026-12-01: 19 from direct commits or a harness write, 4 from a landing the gate had verified, 2 external-repository drift, 2 host or load, 1 unknown | A period when a test or whole-repository check failed on main's tip, confirmed by at least one of a probe escalation, a sweep escalation, a fix task or commit that says main was red, or blocked merges matching the failure signature; cross-checked against four sources |
| Lane-hours of failed merge verifies per episode | mean 3.63, median 2.73 | Duration of failed `merge_verify` events naming a blocked merge whose reason matches the episode's signature |
| Agent spend per episode | mean $17.36, median $9.72, total $486.1 | Fix task spend plus the reaction roles' spend on blocked merges between block and landing; list prices; human and level-2 sessions not priced |
| Fix spend | median $0.91, mean $3.30 over 28; mean $5.78 over the 16 with any recorded | `invocations.cost_usd` of the fix tasks; 12 of 28 fixes were hand-carried and show none |
| Blocked merges per episode | mean 6.7 | Distinct tasks blocked on the signature inside the episode |
| Detection and fix lag | median 1.31 h and 4.30 h; fix lag mean 9.5 h. Three episodes took over 24 h to fix after detection: unknown cause, external repository, a load-dependent timing test | Earliest of first blocked merge, probe or sweep escalation, fix task filing; fix landing minus detection |
| If merges that did not cause it were not blocked | at most 101.6 of the lane-hours and $393.7 of the $486.1 saved | Counterfactual: only fix spend remains. An upper bound: the two lint or type episodes (12.1 lane-hours, $62) are outside the PRD's known-red path, and each episode's first failed verify remains |
| The 4 gate-verified episodes | mean 3.54 lane-hours and $13.23; one of them holds 10.5 of the 14.1 lane-hours and $42 of the $53 | The same rules on that subset |

The six episodes since the pre-commit check on direct commits landed on 2026-11-09 (what decision task 10577
asks for):

| Date | Cause | How it reached main | Found by | Red for | Found to fixed | Merge verifies started on the red / failed | Tasks blocked | Lane-hours |
|---|---|---|---|---|---|---|---|---|
| 2026-11-15 | Ledger rows went stale after task 5462 | a landing the gate verified | another task's merge verify | 20.2 h | 10.4 h | 36 / 26 | 18 | 10.5 |
| 2026-11-16 | A config value flipped that a test pins | direct commit | the main-tip sweep | 1.5 h | 0.0 h | 2 / 2 | 1 | 0.9 |
| 2026-11-17 | An evaluation data file tripped a retired-name sweep | direct commit | another task's merge verify | 4.2 h | 2.3 h | 10 / 10 | 5 | 3.4 |
| 2026-11-23 | Another repository changed a file list this one's tests read | external | another task's merge verify | 5.0 h | 4.0 h | 7 / 5 | 5 | 3.7 |
| 2026-11-27 | Task 11837 added a whole-repository test module without the guard mark | a landing the gate verified (how it landed after a red verify is not established) | the fix task | 3.4 h | 1.4 h | 5 / 4 | 1 | 0.8 |
| 2026-11-27 | Task 11128's fixture broke a test that is red only on serial runs | a landing the gate verified | another task's merge verify | 25.9 h | 8.1 h | 46 / 10 | 1 | 1.8 |

Totals for the six: 31 tasks blocked and 21.1 lane-hours of failed verifies in 22 days. A hold on merges from
the moment each red was found to its fix would have stopped the lane for 26 hours in those 22 days (C2, from
M2's episode table).

## 6. What exists behind and before the gate (U1a, U1b, C1)

| Figure | Value | Rule |
|---|---|---|
| Main-tip sweep | 10.3 starts a day, median 60 minutes; 51 failed verdicts of 187, of which 46 were dropped because main had moved | Journal lines of the orchestrator unit, 2026-11-13 to 12-01 |
| Offline-lane audit | 73 passes from 2026-11-24 (about 9 a day), median 82 minutes, 22 confirmed reds, 10 unconfirmable | Pass records on disk under the offline lane's directory. The lane is one worker; its commands share it |
| What the task verify runs | the changed test files plus the owning module's guard files; `tests/repo_guards` at no task verify | `docs/task-role-pytest-floor.md` (gate 5702, 2026-10-20); `verify_plan.py::_task_role_production_pytest_run` |
| Leo's ruling of 2026-11-29 | the main-tip sweep is switched off for every project; the audit is narrowed (mechanism not chosen: confirm only the failing tests, a minimum interval, or every Nth landing). The audit had run at about 81% duty since 2026-11-24. Neither is applied on main yet | The ruling record of gate task 10458, which also rules decision task 11490; read by C2 and the lead on 2026-12-01. No seat of the first two waves had read it |
| Not on main | a per-file choice at the merge gate; per-file planner state; a file list in the remote spec; a bisect or culprit search; an automatic revert; a persisted all-green main commit other than the audit's | U1a, U1b, V1: searches named in their reports |

## 7. Derived by the design seats and the lead

| Figure | Value | Rule |
|---|---|---|
| Price of a leak with merges blocked as today | 6.7 full runs | D1. The 4 gate-verified episodes' 3.54 lane-hours at 1.57 full runs per lane-hour (1.31 / 0.835), plus $13.23 at $12.04 of agent spend per full run ($15.77 / 1.31) |
| Leak rate per landing used in the value table | 0.0075 (D1, in sample) to 0.0092 (M4, weeks 5 to 14) | Leaks over landings |
| Leak cost handled as today | 0.027 to 0.033 lane-hours and $0.10 to $0.12 per landing | Lead. The leak rate times 3.54 lane-hours and times $13.23 |
| Leak cost with the known-red path | 0.005 host-hours per landing for the first merge's second verify; $0.025 to $0.045 per landing for the fix at list prices | Lead. 0.0075 times 0.637 host-hours per full verify (0.835 / 1.31); 0.0075 times $3.30 to $5.78 |
| Cash saving ceiling | $0.04 to $0.07 of $0.36 to $0.42 per landing | Lead. 4.85 CPU-hours times 77% times $0.0108 per thread-hour, at full use and at 55% use, against seats plus merge and task verify |
| A hold while main is red | 14.8 hours a week at the median fix lag, 32.6 at the mean, using 1.6 schedule leaks plus 1.8 other episodes a week; about 10 to 15 with the rate since 2026-11-09 | D2, C1 |
| Stop-rule trips | at 1.0 per 100 landings over 300 landings, trip at 8: 1.2% of windows at the accepted rate, 26% at twice it, 68% at three times | D2, C1. Poisson tail |
| Scan cost ratio under the schedule | 0.05 becomes 0.07 to 0.13 | D2. The batching PRD's starting ratio over a verify 50 to 70% shorter in test-seconds |
| Bitmap size | 406 bytes for 3,246 files; 544 characters in base64 | D1, V1 |
| Stop-rule alternatives | accept 2.0 per 100: trips at 13 in 300 landings. Accept 0.5: trips at 6, which happens in a third of windows at a true rate of 1.5 per 100 | C1, C2. Poisson tail at the same 1.2% false-trip chance |
| Re-arm and the 14-day pass mark | fewer than 8 settled would-leaks in a trailing 300 landings; a pass mark of 1.5 per 100 over 14 days (about 540 landings) passes a schedule leaking at 2.0 per 100 one time in four | C2. Poisson |
| Red merge verifies a day | about 8 | 749 failed of 3,317 merge verifies in 91 days (M1) |
| The control's price | 25 to 80 minutes of one host a day | Lead. About 8 red verifies a day at 3 minutes expected, 600 s at most |
| The delay price g and the false-red price K | 0.05 full runs each | D1. With g at 0, 0.05 and 0.5 the default schedule runs 19.1%, 19.1% and 19.3% with 18.2, 18.2 and 18.0 leaks, so g barely matters under a bound of 8. K rests on 7 blocking runs among 179 flake-class red runs |
| Price of the bound | 1.3 to 1.9 points of test-seconds | D1 `final.csv`: 19.1% with the bound against 17.8% for rotation alone; 19.7% with the bound due at N-1 |
| Detection delay at a bound of 16 | mean 6.4 verifies and 5.0 hours, worst 19.4 hours, against 3.5 verifies, 3.0 and 11.5 hours at 8 | D1 `final.csv` |
| Bought compute at its own leak price | at 85 to 362 full runs the schedule runs 28 to 50% of test-seconds and saves $0.03 to $0.07 per landing | C1. D1 derives a leak at 82 full runs when compute is bought and innocent merges are not blocked, 361 when they are; 4.85 CPU-hours times (1 minus that share) times 95.5% times $0.0108, at full use and at 55% use |
| A hold against the schedule's gain | an eighth to three eighths | C1. 10 to 15 hours of a 168-hour week stopped, against the 51 to 71% of verify wall the schedule removes |
| After batching, cash | about a third to a sixth of today's figures | Lead. Verifies per landing fall to 0.44 to 0.23 of today's (section 2), and the schedule then removes about 60% of test-seconds where it removes 80% today |
| Per-module exclusion lists | the largest module's whole file list is about 66 KB; the shorter of "run" and "left out" summed over modules is at most 70 KB | M4, D1. Against 131,071 bytes for one command argument |
| The 11 module test commands parse to one structured pytest command each | yes | D1, run of `verify_cmd.py::parse_config_command` over the module configs |

## 8. Checked directly by the lead

- `--ignore tests/test_consumer_accounting.py` on `pytest tests/ --collect-only` in the `sampler` module at
  `7a08281d93`: 384 tests collected without the flag, 355 with it, no item from the ignored file. Single
  process; parallel workers not exercised.
- Root inputs and helpers (C2's count over the 2,146 merge-commit landings of the window, files classed as
  `verify_plan.py::classify_file` does; the 297 fast-forward landings are not in it). A root input: 38 landings
  (the shared pytest plugin 20, the lock file 12, the root `pyproject.toml` 6, the root `conftest.py` 4); grouped
  as consecutive landings, 13% of groups of 8 and 20% of groups of 12 contain one. A `conftest.py` or another
  non-test `.py` file under a tests directory: 650 landings (30%); test-seconds inside the modules such a rule
  would force are 8.7% for one landing, 29% for 4, 49% for 8 and 62% for 12 consecutive landings. The lead's own
  first count of root inputs, over first-parent commits including direct commits, was 65.
- The share of test-seconds by batch size in section 4, recomputed from M1's per-file table.
- Price bases. Agent dollars in the event store are list-price equivalents; the cash paid is seats. Every
  cash statement in the PRD's section 2 names which it uses. At list prices verify compute is under 1% of a
  landing's cost; against seats it is 17 to 33% (M3).

## 9. What the review changed

The first critic pass (C1) found the first assembled draft unfit to commit: the two design seats had not seen
each other's work, and the join between them was wrong in several places. Changed as a result: when the
known-red path goes live (a config leaf at the end of its phase, before the schedule); a test file that does not
collect is never passed over; what "ran" means under a pass over a known red, and how an entry clears; the
hazard fit's formula and the definition of a catch; requests, not commits, as the unit of exposure; the task
verify's real scope and the gate 5702 ruling it reopens; would-leaks kept apart from leaks; the duration trip
limited to schedule leaks, and a storm guard that belongs to the book; the control's hold on its verify host
stated and priced; the bound restated over moves of main including in-flight trees; the batching PRD as owner of
the check vocabulary; the replay of a landed verify's selection; the audit described as a second detector, not a
requirement; and the figures of the PRD's section 2 and value table wherever two rules had been joined as one.

The second pass (C2) read the rewrite against the first pass's findings and the lead's own decisions in it.
Changed as a result: Leo's 2026-11-29 ruling on the sweep and the audit, which no earlier seat had read, is now
the stated background, and the row asking him about the sweep is gone; a changed helper no longer forces its
module at the merge gate (a rule the lead had added without a price: 49 to 62% of test-seconds in batches of 8
to 12), and a changed root input is recorded instead of forcing a full run; one verdict's landing is one move of
main however many advances it takes, and clearing waits for the verdict's own commit; a session that a worker's
death cut short is never passed over; a red batch the batching PRD's scan takes is left to the scan; a release
reaches the lane as a status on the verify's result, leaving the wrapper's return type unchanged for existing
callers; a fix task inside a batch gets no cover for its own entry; exposure and catches are defined as the
start hazards were fitted; controls are recorded detached before any holds a host, with the batching PRD's
600-second bound; config changes wait for a deploy and gate C0 waits on a predicate; the subset replay is
compared with an audit pass on the same host.

Not re-reviewed: the text as changed after the second pass. The lead checked each second-pass fix against the
finding that asked for it.
