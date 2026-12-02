# A rotating test schedule at the merge gate: run what is worth running, cover every test within a bound

**Status:** design, authored 2026-12-01; not decomposed. Written by an agent team for Leo from his proposal of
2026-12-01. No test file is left out of a merge verify by anything in this PRD before Leo's turn-on decision
(section 8, gate C0). One other behaviour changes earlier, on his ruling of decision task 10577: a merge whose
only failing tests are already failing on main may land (section 3.1, L2).
**Code anchors** verified against main `7a08281d93` (2026-12-01); the files cited were unchanged at
`07e2df7bf1` the same day. Main moves fast: cite by symbol; re-locate at implementation time.
**Evidence:** `plans/rotating-merge-test-schedule-prd.evidence/REPORT.md` ties every figure here to its counting
rule. "(evidence 3)" below means section 3 of that file.

## 1. Goal

Today every merge verify runs every test file of every module. This PRD lets a merge verify run only the test
files that are worth running on that tree, while guaranteeing that no tree leaves a test file out once seven
moves of main have gone by without a green run of it. It also makes a test that fails late cheap: no merge that
did not cause it is blocked for it, one fix task is filed, and the lane keeps landing.

Leo's proposal, in his words: "run a subset of tests at each merge verify, but run all tests within a bounded
number of merge verifies. I don't want to have to add another layer of backstop behind the merge gate, but some
(small) amount of avoidable leakage is acceptable, if it's temporary. [...] Suppose we keep an expectation of the
value of running each test [...]. The value of a test will rise with the time since it was last run [...], and
its background catch rate, and fall with its runtime and flake rate. [...] Tests with a negative expected value
(probably from flakes) should be fixed and tests with low value might be worth optimising." His measure is tasks
landed per dollar.

**Terms.**

- A *merge verify* is the run the merge lane does on a tree before it moves main to it. A *request* is one task
  branch waiting to land; a *landing* is a request reaching main; a *batch* is several requests verified as one
  tree. A *move of main* is everything one verdict lands: a batch that lands is one move, however many advances
  its landing takes.
- The *root* of a verify is the main commit under the tree it tests.
- A *full run* is one run of every test file. Counting every test seen in ten days once, it is 38,954
  test-seconds; one actual full verify averaged 31,911 (evidence 1, 2). Prices are in full runs.
- A file's *class* is the group whose catch rate it is given: changed by the tree, in a module no task verify
  runs, recently red, red a while ago, a whole-repository convention check ("guard" file), or the rest. The
  *catching file* of a defect is the test file whose failure exposed it.
- A *leak* is a defect that lands because the file that would have caught it was left out.
- The *flake gate* re-runs a red verify's failing tests alone and lets the merge pass if they then pass. The
  *flake ledger* records every red the lane examined. The *main probe* is today's check, made after a merge is
  already blocked, of whether main's head fails the same tests.
- The *known-red book* is the one record of "this test is failing on main, since this commit, owned by this fix
  task". A test in it is *armed*. The *cover* of a verify is the list of armed tests that verify may disregard.
  *Passing over* is landing a merge whose only failures are in its cover.
- The *control run* re-runs a verify's failing tests on its root, to see whether main already fails them.
- The *offline lane* is the existing background lane that runs commands on main after landings. Its
  `verify-cache-audit` command, *the audit* below, runs every module's tests on main's head, about nine times a
  day today. The *main-tip sweep* is a second, older full run of main. Leo ruled on 2026-11-29 that the sweep is
  switched off and the audit narrowed (section 2).
- The schedule has three modes. In `off` it does nothing. In `log`, called *record-only* here, it plans and
  records what it would have left out and leaves nothing out. In `on` it leaves files out. A plan is
  *unavailable* when the schedule cannot be computed; everything then runs.
- A *would-leak* is a defect the gate caught in record-only that the schedule would have let land.
- The *stop rule* returns the schedule from `on` to record-only by itself when leaks exceed what Leo accepted.
- The *subset replay* is an offline-lane command that re-runs a landed merge verify's selection with the files
  really left out, to time it and to find tests that only fail in a subset. It runs only in record-only.
- A *level-1 escalation* goes to the automatic watcher; a *level-2 escalation* goes to Leo.
- The *batch rule* is the batching PRD's rule that sizes a batch (`plans/merge-pool-batches-prd.md`).

**What an operator observes, by phase** (section 8):

1. **Record-only (phase A).** Every merge verify's event row carries a `schedule` block saying which test files
   the schedule would have left out and why. Every test still runs. A readout reports the share of test-seconds
   the schedule would have saved, each would-leak with how late it would have been found, and the test files
   that cost more than they catch.
2. **A red main stops costing innocent merges (phase B, on Leo's ruling of task 10577).** When a merge verify
   fails on a test that also fails on its root, the request is released without blame, the test is armed with one
   fix task, and later merge verifies whose only failures are armed pass over them and land. The lane's status
   call (`get_merge_halt_status`) lists what is armed.
3. **Turned on (phase C, after Leo's decision at gate C0).** At today's batch sizes a merge verify runs about a
   fifth of today's test-seconds, and about 35 to 45% in batches of 8 to 12 (evidence 4). A leak is found by a
   later merge verify or by the audit, handled as in 2, and counted; if leaks exceed the rate Leo set, the
   schedule returns to record-only by itself and says so.

## 2. Background and premise validity (G6)

All figures: dark_factory `runs.db` (snapshot 2026-12-01 12:57Z), the per-test record of the 2026-11-29
test-informativeness study, git and the task store. Rules are in the evidence file.

**Measured.**

- *What a merge verify costs.* 11 modules, each run as its whole suite. One full local verify is 3.70 CPU-hours
  and 88% of its wall time is pytest sessions; at least 63% is test execution. Over 28 days a landing cost 1.50
  merge verifies (1.31 when a cancelled one is counted by how far it got) and 0.835 hours of a verify host
  (evidence 2).
- *Verify hosts are the queue.* A request waited 7.9 hours on average between entering the merge queue and
  landing; 83% of that was waiting with no free verify host (evidence 2).
- *Money.* Agent spend is recorded at API list prices: $15.8 per landing. That is not cash. The subscription
  seats cost about $0.30 per landing across the fleet. Verify compute on a rented host would cost $0.067 to
  $0.12 per landing, about four fifths of it the merge verify (evidence 2).
- *Where the merge gate's catches are.* From 2026-08-30 to 2026-11-29 (3,317 merge verifies, 2,442 landings) the
  gate made 151 distinct real catches. In a replay of the chosen schedule, 114 had a catching file that had been
  red in the previous 7 days (124 in the real history), 8 one red 7 to 28 days earlier, guard files not recently
  red caught 15 and all other files 13. Only 78 files ever caught anything (evidence 3).
- *Cost per catch.* Over those 13 weeks, files that are neither guard, nor changed, nor red in the previous 28
  days consumed 8,850 CPU-hours at the merge gate to catch 8 defects nothing else would have caught: 1,106
  CPU-hours each, against 28 for a guard file and 11 for a file red in the previous 28 days. (This count puts
  guards first and uses a 28-day window, so its "rest" is 8 where the bullet above has 13; evidence 3.)
- *File cost is concentrated.* The median test file takes 3.45 s per full run and the costliest 700 s; the top
  10% of files hold 61% of the seconds (evidence 3).
- *Backtest of the chosen schedule.* With the settings of section 3.2 the schedule would have run 19 to 21% of
  the test-seconds and let 18 of the 151 defects land (1.4 a week), each found 3.5 verifies or 3.0 hours later on
  average; the worst waited 9 verifies, 11.5 hours and 14 other landings. The 19.1% of the simulation becomes
  19.7% with the bound exactly as specified here and 21.0% if a red verify credits nothing; the simulation also
  does not lose turns to cancelled verifies, which are a fifth of dispatches. Its class rates were fitted on the
  window it scores (evidence 4).
- *The idea out of sample.* A second backtest of a related form (a per-file interval from the same value idea,
  up to 32 landings, no bound, rates refitted each week from earlier weeks only) ran 17.1% of test-seconds and
  leaked 2.1 a week over its last ten weeks: 1.2 when catches that were really victims of an already red main
  are removed, 3.0 when reds on tests the change itself edited are added. October alone ran at 3.4 a week,
  November at 1.0. It tests the idea, not the settings above (evidence 4).
- *What leaks.* Of the 12 leaked cases read by hand, none was a behaviour bug in product code. About seven were
  real convention-check failures of the merging change; the rest were not its fault (evidence 4).
- *A red main today.* 28 episodes in 13 weeks; since the pre-commit check on direct commits landed on
  2026-11-09, 6 in 22 days: 3 from landings the gate had verified, 2 from direct commits, 1 from another
  repository. Over the 28, each cost a mean of 3.6 lane-hours of failed merge verifies and $17 of agent spend at
  list prices, almost all of it in merges that had not caused the red; the fix itself had a median cost of
  $0.91. Had those merges not been blocked, at most 101.6 of the lane-hours and $394 of the $486 would not have
  been spent (an upper bound: two episodes were lint or type reds, which this PRD does not cover, and each
  episode's first failed verify remains) (evidence 5).
- *What runs behind the gate.* Today, two full runs of main. The main-tip sweep (about 10 a day, median 60
  minutes) files almost none of its reds: 46 of 51 failed verdicts were dropped because main had moved during
  the run. The audit (about 9 a day, median 82 minutes) keeps a red per test across moving heads, confirms it,
  and persists the last green and first red head per test. Leo ruled on 2026-11-29 (gate task 10458) that the
  sweep is switched off for every project and that the audit is narrowed; neither is applied on main yet and
  the narrowing is not designed (evidence 6).
- *What the task verify runs.* By Leo's ruling of 2026-10-20 on gate 5702 it runs the changed test files plus
  the owning module's guard files, not the module's suite, and the first reason given for that being safe is
  "The merge gate re-runs the full suite" (`docs/task-role-pytest-floor.md`). A change to a `conftest.py` or to
  another helper under a tests directory is the exception: the task verify then runs the module's full suite.
  The 22 files of `tests/repo_guards` (83 s, 0.2% of a full run) are run by no task verify at all.
- *What does not exist.* A per-file choice at the merge gate; any per-file state the planner reads; a list of
  files in what a remote verify host is sent (60% of merge verifies run remotely, and the remote host plans for
  itself); anything that finds which landing broke a test; any automatic revert; a record of a main commit that
  passed everything, other than the audit's own (evidence 6).

**The value case, under both of Leo's conditions.**

| | Verify hosts saturated (today) | Verify compute bought |
|---|---|---|
| What the schedule removes at today's batch sizes | 79 to 81% of merge test-seconds; at most 51 to 71% of merge-verify wall time, so at most 0.43 to 0.59 of the 0.835 host-hours a landing costs | At the leak price of section 3.1, up to 77% of merge-verify CPU: $0.04 to $0.07 per landing. At the leak price that fits bought compute (85 full runs or more) the schedule runs 28 to 50% and saves $0.03 to $0.07 |
| Against | 83% of a 7.9-hour wait to land is waiting for a verify host | Seats $0.30 plus verify $0.07 to $0.12 per landing: about a tenth to a sixth off the cost of a landing, as a ceiling |
| What the leaks cost, handled as today | 0.027 to 0.033 lane-hours and $0.10 to $0.12 of agent spend at list prices per landing, both. From four episodes, one of which is three quarters of the total | The same |
| What the leaks cost with the known-red path | One extra verify for the first merge to meet each leak, about 0.005 host-hours per landing; a control run, a search and the fix's own verify, about as much again; and that one merge's second wait in the queue | The fix: $0.025 to $0.045 per landing at list prices, under $0.001 at what the seats cost |
| After batching lands | The value rule runs more as a batch grows: about 35 to 45% of test-seconds in batches of 8 to 12 (computed from the per-file seconds; not backtested). The schedule then removes about 60% of what remains, not 80% | About a third to a sixth of the figures above |
| Already running, not counted above | The audit's nine full runs of main a day: about 33 CPU-hours today, a sixth of today's merge-verify CPU, to be cut by the 2026-11-29 ruling | The same |

The case is queue time. In cash it is a gain of at most a tenth to a sixth of the cost of a landing before
batching and a few percent after it, and it is a gain only if the known-red path exists or agent work is priced
at what the seats cost.

**Premises checked.**

- *Catch rate must come from classes, not from a file's own history.* 78 of 3,128 files ever caught; the class
  rates differ by three orders of magnitude (evidence 3).
- *What changed is weak information at the merge gate, with one exception.* Tests in the package of a changed
  source file, once guard, changed and recently red files are set aside, are 22.6% of the seconds and were the
  catching file for 6 of 151. The task verify does not run them either, so under the schedule a changed
  package's other tests run only on their turn. The exception is the changed test files themselves.
- *Two wider "what changed" rules were priced and left out* (section 3.3): a changed helper forcing its module
  (a third of landings change one) and a changed root input forcing everything (38 of 2,146 landings).
- *Counting a green audit pass as a run of every file buys nothing measurable* (29.1% of seconds and 30.6 leaks
  with it, against 29.6% and 31 without, for one schedule). What the audit buys is earlier detection: in a
  model of it starting nine times a day beside the schedule, the mean delay fell from 4.3 hours to 2.3 and no
  leak stayed unfound longer than about 4. At the lower cadence Leo has ruled, the delay moves back toward the
  rotation-only figures: a mean of 3.0 to 4.3 hours, a worst case of 11.5 to 24 (evidence 4).
- *The subset can reach pytest without listing files.* `--ignore <path>` on a module's directory targets drops
  that file from collection: executed on the `sampler` module, 384 tests collected without it, 355 with it, none
  from the ignored file (evidence 8).
- *The subset fits what a remote host is sent.* A bitmap over the sorted list of test files is 406 bytes (544
  characters as sent); each module's `--ignore` list stays under the 131,071-byte limit of one command argument
  (evidence 7).

**Not established**, and what stands in for each:

- The cost of a behaviour bug that reaches main. No such leak is on record. The price of a leak is therefore a
  setting Leo owns (L4), and the stop rule bounds the rate.
- The wall time the schedule really saves. The 51 to 71% is a ceiling; the subset replay measures it.
- Whether agents ship more convention defects once the gate is known to be partial. Record-only cannot see
  this; the stop rule's rate arm is the protection.
- The share of test-seconds under large batches (computed, not backtested), and the effect on the batch rule,
  which counts verifies and cannot see that a larger batch's verify now costs more.
- The time one control run takes. The 600-second bound is the batching PRD's for one tree; phase B records
  every control's seconds before any control holds a verify host.
- `--ignore` under parallel workers and from the repository root, and how much collection time it saves.
- What a changed helper or a changed root input does to the catch rate. Neither forces a full run here;
  record-only reports would-leaks on such trees.

## 3. Resolved design decisions

### 3.1 Decisions that are Leo's

The PRD is written to the recommendation in each row. Phase A is the same whatever he rules. L2 and L7 are
ruled when decision task 10577 fires (about 2026-12-03); L1, L3, L4, L5 and L6 at gate C0.

| # | Decision | Recommendation | If ruled otherwise |
|---|---|---|---|
| L1 | Whether the merge gate may leave test files out at all. This reopens three things: the 2026-10-15 ruling that the merge gate runs every registered module's full suite (task 7008); the 2026-10-20 ruling on gate 5702 that narrowed the task verify, whose first safety reason is that the merge gate re-runs the full suite; and the 2026-11-02 test-selection study's conclusion, ruled on 2026-11-04, that selection beyond the per-change safe set at the merge gate is not worth it (no sentence of Leo's ruling it out was found; the nearest is task 8411's "the safe residual of merge-gate replay is acceptable only as HELD events", written about cache replay). | His 2026-12-01 statement governs. Record-only is built now and departs from none of the three; the departure is decided at gate C0 on the evidence. | Phases A and B stand on their own; phase C is not filed. |
| L2 | Decision task 10577: whether to build the "hold merges while main is red" tasks 7921 and 8411, re-scope them or cancel them. Task 8411's producer, the main-tip sweep, was ruled off on 2026-11-29. | Re-scope: keep the record of a red main, the single fix task and "merges that did not cause it are not blocked", which phase B delivers; drop the hold. This turns passing over on in production at the end of phase B, with the schedule still off and independent of gate C0. A hold would stop the lane about 10 to 15 hours a week at this scheme's leak rate plus today's reds, an eighth to three eighths of the schedule's gain. | Build as written: the lane action in section 6.7 becomes 7921's hold. Cancel: nothing here changes and phase B builds the record itself. |
| L3 | The bound: how many moves of main a tree may leave a test file out for. | 7 missed; the 8th tree must run the file. This limits what a tree may leave out. It does not limit how long a leak goes unfound: the worst backtested wait was 14 landings and 11.5 hours. | 3 missed: 31.8% of test-seconds, 12.5 leaks in 13 weeks. 15 missed: 12.5%, 24.8 leaks, twice the delay. One setting. |
| L4 | The price of one leak, in full runs. It sets how much the schedule runs. | 25. Derived from the red-main record, a leak costs 6.7 full runs when innocent merges are blocked as today (lane-hours, plus agent dollars converted at $12 of agent spend per full run) and about 1 to 2 with the known-red path. 25 leaves room for what could not be priced. | 7: 16.1% of test-seconds, 22.6 leaks in 13 weeks. 85: 28.0%, 10.1. 362: 50.0%, 4.8. One setting. |
| L5 | The leak rate he accepts. | 1.0 schedule-caused leaks per 100 landings (two to three a week at 190 to 290 landings a week). The stop rule trips at 8 in a trailing 300 landings: almost never at the accepted rate (1.2% of windows), in a quarter of windows at twice it, in two thirds at three times. | 2.0 (trips at 13) keeps the schedule on through a month like October. 0.5 (trips at 6) trips in a third of windows at 1.5 per 100 and in most windows in a month like October. One setting. |
| L6 | Whether guard files always run. | No for the class: they are priced like every file, and always running all 557 costs 18 points of test time to avoid 7 leaks in 13 weeks. Yes for the 22 files of `tests/repo_guards`, which no task verify runs: 0.2 points. That small floor is not backtested; record-only reports would-leaks by directory, so he can drop it or widen it (for example to the marked `tests/scripts` guards, which a `scripts/` change does not run at task verify until task 8503 lands). | One class rule either way. |
| L7 | How long a leak may stay unfixed before it is not "temporary". | 24 hours, then one escalation to him; if the red is a schedule leak the schedule also returns to record-only. In the 13 weeks three reds took more than 24 hours to fix after they were found, none caused by a landing, which is why only a schedule leak trips the schedule. | One setting. |

Gate C0 comes with proposed pass marks, his to change: would-leaks, counted as catches (section 6.1), at most
1.5 per 100 landings; no bound breach; under 1% of plans unavailable; the subset replay's test-leg wall time at
most (1 minus half the share of test-seconds left out) of an audit pass's on the same host; no subset-only test
failure without an owner. The first mark is a floor, not a proof: over 14 days it passes a schedule leaking at
twice the accepted rate one time in four.

### 3.2 Decided here

- **D1. The value of running file i on a tree, in test-seconds:**
  `value = h(class) x (F x U x m + g x U x e x (e - 1) / 2) - s - flake x K x U`.
  `m` is the number of requests in the tree that have not landed; `e` is the number of requests in the tree
  the file has never run green against (those `m` plus requests landed since its last green run, an advance
  the lane did not make counting as one), which is "time since last run"; `h` is the chance per request in a
  verified tree that it breaks this file, by class; `s` is the file's run time; `flake` its flake rate; `U` is
  a full run in test-seconds; `F`, `g` and `K` are prices in full runs (a leak, each further request a landed
  defect stays unfound, a false red). A file whose value is not negative runs. The unit is a request, not a git
  commit: the rates were fitted per request.
- **D2. Classes carry the catch rate**, recognised mechanically. Two always run, with no arithmetic: a test
  file the tree changes, or that changed on main since it last ran green; and a file of a module that no task
  verify runs (today `tests/repo_guards`). The others are priced, in this order: red at the merge gate, the
  main probe or the offline lane in the last 7 days; red 7 to 28 days ago; guard file; the rest. A late failure
  makes the file recently red. One more rule covers what reaches main outside the lane: when a direct commit
  changes a module's `conftest.py` or another helper under its tests directory, the next tree runs that module
  in full, because no task verify ran it.
- **D3. Files of negative value rotate.** A counter advances at every merge-verify dispatch; a file takes its
  turn when `(counter + hash(path)) mod N` is zero. A turn that falls on a cancelled or red run is lost; the
  bound recovers it.
- **D4. The bound counts moves of main.** No file is left out of a tree when N-1 moves lie between its last
  green run and that tree, counting moves already made and the in-flight trees this one is built on. A dispatch
  that does not end in a move of main counts nothing, whatever its kind; an advance of main the lane did not
  make (a direct commit) counts as one. Section 6.3 says what "ran" means. Price: 1.3 to 1.9 points of
  test-seconds against rotation alone, and it changed the backtested leak count by half a leak. It is here
  because Leo asked for a bound, and because without it a file whose turns fall on cancelled or red runs has no
  limit.
- **D5. State has one home each.** The schedule's own store holds which tree each file last ran green on, the
  moves of main, the counter, the fitted model, would-leaks, leak rows and the stop-rule state. Recent reds stay
  in the flake ledger. Run times and execution counts stay in the store task 12332 builds. The known-red book
  holds what is red on main. Anything missing or unreadable makes files run and says so.
- **D6. Leave out by exclusion.** The module's own test command plus `--ignore <path>` per file left out. A file
  the schedule has never heard of runs; a trimmed list runs more. A remote host gets a bitmap over a file list
  both sides derive from the same git tree, with the list's digest; a mismatch runs everything.
- **D7. A subset pass is not whole-tree evidence.** It proves the files it ran pass on that tree. It is never
  withheld for being a subset. Price: with the schedule on, no merge verify records "this main commit has no
  failing test", so the main probe loses its shortcut and a blocked merge's reason no longer says which
  failures are new.
- **D8. The control run decides whose red it is, before anyone is blocked.** The failing tests are re-run on
  the root; two failures there mean main's. The request is then released, not blocked. Price: the control is
  awaited while the red verify still holds its host, for at most 600 s and an expected 3 minutes, on about 8 red
  verifies a day: 25 to 80 minutes of one host a day. This brings back, bounded, the wait that task 2564 removed
  for the main probe. Controls are first run detached, holding nothing, so their real time is known before any
  holds a host (section 8, B2).
- **D9. Pass over a known red; hold nothing.** A merge verify whose only failures are in its cover passes and
  lands, recorded as a pass over a known red. The test keeps running at every verify so each landing says
  whether it is fixed. A file that does not collect, a session that stopped early, a red lint or type leg, a
  leg with no report and a timeout are never passed over. Price: while a test is armed, a second change that
  breaks the same test lands unseen and is found when the fix's own verify fails.
- **D10. Fix forward; never revert.** One fix task per episode through the existing main-fix owner path;
  entries whose search names the same landing share one episode and one fix task. The landing that caused it
  is named when a short search finds it, and nothing is written to its task. Price of waiting to file until the
  search ends (at most 15 minutes): that delay against a median 4.3 hours to fix; without it the task's text
  would be edited after filing, which forces a re-plan.
- **D11. The audit is a second detector, not a requirement.** The gate keeps the bound by itself. The audit
  arms the book at its first confirmed red, which is what shortens the delay. Leo's 2026-11-29 ruling narrows
  the audit; this design does not ask for it to stay as it is, only that whatever narrows it keeps the per-test
  red record the hook of section 6.10 reads. No new layer is added.
- **D12. A stop rule returns the schedule to record-only by itself** on two conditions (rate, duration), and
  re-arms it when record-only shows the rate back under the trip count. The first turn-on is Leo's. Price: a
  trip forgoes the schedule for at least one 300-landing window, about a week.
- **D13. While the schedule is on, merge-role test legs are neither replayed from nor recorded in the
  verify-result cache.** Price: at most the 6.1% of merge test-seconds that would replay, none of it realised
  today (the merge cache is in `log`). Lint and type legs are unaffected.
- **D14. Negative value is reported, never acted on.** At one new request, two thirds of all files cost more to
  run than they are expected to catch, so the report is short by rule: the 20 files with the largest run time
  in excess of their catch value, and the files whose flake cost alone exceeds it, each with its open de-flake
  task from the flake ledger or "no owner". Gate C0 is the reader; Leo may file optimisation tasks from the
  first list. Nothing is deleted, quarantined or removed from the rotation.
- **D15. New code goes in new modules**, inside the merge-lane size ratchet's ceilings, each leaf recording its
  raise. `verify.py`, `worker.py`, `verify_plan.py` and `verify_failure_outcome.py` get call sites only
  (`docs/code-quality.md`, heuristic 14, no file too large, and heuristic 13, files make internal sense in
  isolation).

### 3.3 Considered and rejected (measured in the evidence file, section 4 unless said)

- *Fixed tiers that always run (guards, changed, recently red) plus equal slices of the rest.* 36.8% of
  test-seconds for 11 leaks; the value rule reaches 10 leaks at 28.0%.
- *A per-file interval from the value alone.* The median file would run every 46 requests and the costliest
  every 797, with no bound.
- *Filling each verify up to a seconds budget.* The budget is a cap with nothing to price it by; the leak price
  already sets the spend.
- *Counting the bound in requests or in hours.* Requests: a batch of 12 would force a full run every time.
  Hours: with no landings there is no new exposure.
- *A slice chosen by moves of main instead of by dispatch.* Two concurrent verifies take the same slice: 26
  leaks against 18.
- *Counting a green audit pass as a run.* No measurable gain. A later slice if record-only shows otherwise.
- *Always running the tests of the changed package.* 21 more points of test-seconds for 14 of 151 catches, on
  top of guards and recently red files (evidence 3).
- *A changed `conftest.py` or test helper forcing its module's full suite at the merge gate.* 650 of 2,146
  landings changed one. Forced modules would hold 9% of test-seconds for one request and 49 to 62% in batches of
  8 to 12, which undoes the gain after batching, and the task verify of that change has already run the
  module's full suite. Record-only reports would-leaks whose tree changed a helper, by module (evidence 8).
- *A full run whenever the tree changes a root input* (the lock file, the root `pyproject.toml`, the root
  `conftest.py`, the shared pytest plugin). 38 of 2,146 landings changed one: about 2 points of test-seconds
  today, but a seventh to a fifth of batches of 8 to 12 would run in full, 8 to 12 points. No catch on record is
  tied to one. The `schedule` block records it and the readout reports what those trees caught, so gate C0 can
  adopt the rule with a count (evidence 8).
- *Listing the files to run as positional arguments* (the task verify's mechanism). A file missing from the list
  never runs, a path that no longer exists makes pytest refuse the whole command, and the existing helper drops
  the flags after `pytest`.
- *Holding merges while main is red on a known test.* Priced in L2.
- *Keeping the main probe as the attribution.* It tests main's head with each red module's whole suite after
  the request is already blocked, and its result is dropped when main has moved. 28 episodes averaged 6.7
  blocked merges each under it (evidence 5).
- *Running the control detached and re-queuing the request meanwhile, once the path is live.* Every guilty
  request would pay a whole extra verify instead of a control of minutes. Revisit if phase B's recorded controls
  run over about 3 minutes.
- *Reverting the landing that caused a leak.* Its measured saving was the cost of blocked merges, which passing
  over removes more completely; it loses when the fix is quicker than the revert and needs a
  landed-then-unlanded task state this repository retired (evidence 5).
- *Refusing to turn the schedule on without the audit, or turning it off when the audit stops.* Nothing breaks
  without the audit: the gate keeps the bound itself, and the audit only shortens the delay.
- *The verify cache's leak rule (two leaks in seven days disables for fourteen).* At one to three expected leaks
  a week it would trip at once and stay tripped.
- *Turning on without Leo* after a mechanical test of the record-only evidence. The brief for this PRD makes the
  first turn-on his; the pass marks under 3.1 are that test, offered for his reading.

## 4. Pre-conditions (G3)

Verified on main, by symbol:

| Assumed | Evidence |
|---|---|
| Planning is a pure function that already takes one per-attempt input as a keyword | `orchestrator/src/orchestrator/verify_plan.py::derive_verify_plan` (the `screen` parameter) |
| A full-breadth merge plan is one whole-suite run per module and tool, on the module's own command string | `verify_plan.py::_derive_full_suite_runs`; `verify.py::_executed_module_configs_from_plan` |
| A plan record with a scope kind and targets | `verify_plan.py::PlannedRun`, `ScopeKind` |
| `--ignore` is parsed as a value flag and not yet emitted | `verify_cmd.py::_PYTEST_VALUE_FLAGS`, `_EMITTED_VALUE_FLAGS`, `_append_value_flag` |
| Every module's test command parses to one structured pytest command | `verify_cmd.py::parse_config_command` (run over the 11 module configs; evidence 7) |
| Which paths are collectable test files; a changed `conftest.py` or other non-test `.py` file under a tests directory forces the module's full suite at every role, the task verify included | `verify_plan.py::_is_collectable_test_file`, `classify_file`, `_derive_module_runs` |
| What the task verify otherwise runs | `verify_plan.py::_task_role_production_pytest_run`; `docs/task-role-pytest-floor.md` |
| The module set of a merge verify is fixed once, in the wrapper, before the verify object is built; the wrapper returns an outcome, or nothing for a pass | `merge_lane/post_merge_verify.py::run_post_merge_verify`, `merge_boundary_module_configs`, `_PostMergeVerify._verify` |
| The local runner is driven by its constructor's inputs and live config, not by the spec | `verify_runner.py::LocalRunner.run_merge_verify` |
| The spec a remote host re-plans from, its size limit and the test that pins its shape | `verify_runner.py::MergeVerifySpec`, `_MAX_REMOTE_COMMAND_BYTES`; `orchestrator/tests/test_remote_gate.py::test_wire_fingerprint_is_pinned_for_todays_wire_classes` |
| A verdict carries each module leg's outcome and its failing test ids by module, from either host | `verify.py::VerifyResult.units`, `failing_test_ids_by_module` |
| A verdict says whether it is whole-tree evidence; only such a verdict seeds the main baseline, feeds the result callback and is cross-checked | `verify.py::VerifyResult.is_whole_tree_evidence`, `partial_evidence_label`, `seed_main_baseline`; `post_merge_verify.py::_PostMergeVerify._seed_main_baseline`, `_cross_check_remote` |
| A narrow pass over a known-failing main is withheld | `post_merge_verify.py::_PostMergeVerify._withheld_partial_pass`; `docs/narrow-merge-gate.md` |
| A session that a worker's death cut short is recognisable | `verify.py::_shows_xdist_worker_death`, `_is_worker_death_truncated_session` |
| The cache decision takes a never-cache argument and never raises; a planned run's targets are inside its key | `verify_cache/policy.py::decide`, `admissible`; `verify_cache/keys.py::module_unit_keys` |
| Red observations with a verdict, written at the merge gate, the main probe and the offline lane | `flake_ledger.py` (`flake_occurrence`, `FlakeVerdict`) |
| The guard-file predicate | `shared/src/shared/whole_tree_guard_family.py::is_whole_tree_guard_module` |
| A worktree at any commit, provisioned as the gate's own | `git_ops.py::GitOps.ephemeral_worktree`; `verify.py::_provisioned_ephemeral_worktree` |
| The root and the members of an in-flight entry | `merge_lane/tested_tree.py::TestedTree` (task 11048, landed) |
| Where a red merge verify becomes an outcome, and what it is given | `merge_lane/verify_failure_outcome.py::red_verify_outcome`, `RedVerifyContext` |
| A request goes back to the queue with no outcome delivered; a verify's result already has a "requeued" status | `merge_lane/worker.py::SpeculativeMergeWorker._requeue_request`; `merge_lane/types.py::InflightStatus` |
| The flake gate at the merge tree | `verify.py::apply_merge_flake_suppression` |
| One fix task per main break, high priority, a reserved run slot | `main_health_fix_owner.py::MainFixTaskFiler` |
| The main probe and why its result goes stale | `verify.py::verify_failure_is_preexisting_on_main`; `merge_lane/main_health_probe.py::spawn_main_health_probe` |
| The offline lane's hook seam, its per-test last green and first red head, its covering-task lookup | `offline_lane_pass.py::lane_pass_outcome_hooks`; `offline_lane_episode_state.py::Episode`; `offline_lane_filing.py::covering_lane_task` |
| The audit command | `dark-factory-orchestrator.yaml` (`git.offline_lane_commands`, `verify-cache-audit`); `verify_cache/audit_run.py` |
| The lane's status call; where event types are declared; a per-role mode precedent | `harness.py::Harness.get_merge_halt_status`; `event_store.py::EventType`; `config.py::VerifyCacheConfig` |
| A task that waits for a deploy, and one that is done when a check on the stores passes | the deterministic deploy and predicate task kinds of `docs/task-authoring.md` |
| `--ignore tests/<file>` on a directory target drops the file from collection | executed 2026-12-01 on the `sampler` module (evidence 8) |

Not on main; built here unless a producer is named:

| Needed | Delivered by |
|---|---|
| Run time and execution counts per test file per run, by stage and runner, in a durable store | task 12332 (pending, no dependencies, no plan yet). A3 depends on it and reads summed seconds per file per run; a pointer note on 12332 at decompose says so |
| A per-file choice at the merge gate, its state, its event block, the field that carries it to a remote host | A1, A2 |
| The plan kind, the `--ignore` rendering, the subset replay | A4 |
| The check vocabulary (`Check`, `CheckStatus`), the verdict's facts reaching the lane, and a run of named checks on one named tree returning a `TreeRun` | the batching PRD, tasks 11049 and 11050 (pending, pinned by the operator to start early). They own these. B1 depends on both and adds only the test file's path beside a `Check`. Task 11050's stated surface is a whole scan; a pointer note on it at decompose (it has no plan yet) asks that its single-tree run be a public function, because the control calls it |
| The root, the book and the stale files reaching the red path; a release reaching the lane | B3 |
| The known-red book, the control, the cover, evidence breadth | B1, B3 |
| The search for the causing landing; leak rows; the audit's arming hook | B4 |
| The scan in the lane (`ScanVerdict.main_failed`); the batch state with a red set per alone request | tasks 11052 and 11051 (pending, pinned). B5 and C1 depend on them |

Used if present, not required: junit from remote runs (tasks 11794, 12335).

## 5. Cross-PRD relationships and seam owners (G4)

| Other work | Direction | Seam | Owner | Action |
|---|---|---|---|---|
| `plans/merge-pool-batches-prd.md`, tasks 11049 to 11056 | consumes; amends | the check vocabulary and tree run; who runs the root of a red batch; what "complete", "cleared" and "released twice" mean under a subset | that PRD owns the vocabulary, the scan and the batch state; this PRD owns the book. A red batch the scan takes is the scan's; a red single, and every red until task 11052 lands, is the control's | B1 depends on 11049 and 11050. Section 6.12's changes are code in this PRD's own leaves (B5, C1) after the named tasks land. `run_post_merge_verify`'s return type does not change for any existing caller, as task 11049 requires |
| Tasks 7921, 8411, 7922, 7924; gate 10577 | supersedes or consumes, by ruling L2 | the record of a red main and what the lane does on it | this PRD's `KnownRedBook` is the one record whichever task builds it | Phase B depends on gate 10577. At decompose, per the ruling: cancel or re-scope those four |
| Gate task 10458 and decision task 11490 (Leo, 2026-11-29: the sweep off for every project, the audit narrowed) | constrains | what runs on main behind the gate | those rulings | This PRD needs neither to stay. Task 8411's red path has no producer once the sweep is off. Whatever narrows the audit must keep the per-test red record section 6.10 reads |
| `plans/verify-result-cache-prd.md`; tasks 5656, 5657, 11957 | amends | the decision point where a planned unit is not executed | the cache owns replay; this PRD owns what is planned | D13, with a delta note on the cache PRD in C1. The cache's per-test tier, when built, can make "inputs unchanged" a reason to stop counting exposure; out of scope |
| `docs/task-role-pytest-floor.md` (gate 5702) | amends | "the merge gate re-runs the full suite" as the reason the narrowed task verify is safe | this PRD, at C1 | Dated delta on its "Why it is safe" |
| `docs/narrow-merge-gate.md` | amends | "a pass over a known-red main is withheld" | this PRD, at B3 | Dated delta: not withheld for a red the book owns |
| Task 8403 (per-file selected and would-skip fields on verify events) | supersedes in part | what a merge verify ran and would have skipped | this PRD for the merge role; 8403 for the task role | Pointer note on 8403 at decompose (it has no plan): its merge-role fields are section 6.5's block |
| Tasks 8396, 8397 (a history-based selector at task verify, record-only, and Leo's gate) | constrains | which gate is whose backstop | 8397's gate | Pointer note on 8396: its premise "the merge gate stays full" changes if phase C is on; a file the task selector left out for a change counts as changed at that change's merge verify |
| Task 12332 (durable per-test outcome store) | consumes | run time and executions per file | 12332 | A3 depends on it. Its "last sha this file ran green" is a different fact from the schedule's coverage (junit of real runs, local hosts only, against what the schedule counts as run on every host and in record-only); the schedule does not read it and the readout cross-checks the two |
| `plans/offline-lane-red-path-prd.md` | consumes; adds a hook and a command | a confirmed red on main | that PRD owns the lane; B4 adds one pass-outcome hook, A4 one command | The lane's cadence, confirm and flake routing are unchanged. The lane is one worker, so two replays a day take about half an hour from the audit, and only while record-only lasts |
| `merge_verify_breadth` (task 7008; `orchestrator/src/orchestrator/defaults.yaml`) | amends | "every registered module's full suite runs on the merged tree" | this PRD, at C1 | Dated delta on the default's comment and in `OPERATIONS.md` |

## 6. Contract (B + H)

New package `orchestrator/src/orchestrator/merge_test_schedule/` (`model.py`, `plan.py`, `state.py`,
`record.py`, `leaks.py`, `replay.py`); in `merge_lane/`, `known_red.py`, `root_control.py`,
`causing_landing.py`, `known_red_audit_hook.py`; and `orchestrator/src/orchestrator/verify_known_red.py`.
Nothing here can be implemented from the evidence file; this section is the whole contract.

### 6.1 The model (pure)

```
class FileClass(StrEnum): CHANGED, GATE_ONLY, RECENT_RED, OLDER_RED, GUARD, REST
class RunReason(StrEnum): CHANGED, HELPER_CHANGED, GATE_ONLY, FULL_BREADTH, MUST_RUN, NO_COVERAGE,
                          VALUE, BOUND, ROTATION

@dataclass(frozen=True)
class Prices:
    leak_full_runs: float                 # F
    delay_full_runs_per_request: float    # g
    false_red_full_runs: float            # K

@dataclass(frozen=True)
class ModelFit:
    fit_id: int
    fitted_at: datetime
    full_run_seconds: float               # U: sum of seconds over files, dispatcher-local runs
    seconds: Mapping[str, float]          # repo-relative path -> seconds; absent = never timed
    flake_rate: Mapping[str, float] | None    # None = no execution counts exist yet
    hazard: Mapping[FileClass, float]     # per file per request in a verified tree; the priced classes only
    catches: Mapping[FileClass, int]      # the count behind each hazard

def file_class(changed, gate_only, last_red_at, guard, now, params) -> FileClass
def value(cls, seconds, flake_rate, new_members, uncovered_members, fit, prices) -> float
    # hazard x (F*U*m + g*U*e*(e-1)/2) - seconds - flake_rate*K*U
def fit_model(file_runs, flaky_reds, class_exposure, catches, start, prior_catches) -> ModelFit
```

- Run time is the mean of a file's summed seconds over its local runs in the last 14 days. Flake rate is
  flake-ledger rows with verdict `passes_in_isolation` over executions; while task 12332's store has no
  executions it is `None` and shown as absent, never as zero.
- A class hazard is `(prior + catches) / (prior / start + exposure)` over 90 days: with no rows it equals the
  start value. `exposure` is file-members examined: for each merge verify that reached a test verdict, each
  request in its tree that had not landed, times each file of the class it ran. A request verified twice counts
  twice.
- A *catch* is a merge verify red on a test of the file that the flake gate did not suppress and that neither
  the control nor the main probe classed as main's. A later such red joins an earlier catch, and is not
  counted, when it is within 7 days, on the same file, and shares a request or a task with it. A leak row of
  class `SCHEDULE` is one catch of the class the file had when it was left out.
- Prices are config, not fitted. The fit runs once a day in the orchestrator's background services, off the
  loop thread, and writes one `model_fit` row.
- Start hazards per file per request: recently red 1.9e-3, older red 1.0e-4, guard 6.5e-6, rest 1.1e-6.
  Defaults F = 25, g = 0.05, K = 0.05 full runs. At those, with one new request, every recently red file runs; an
  older red file runs if it takes under about 97 s, a guard under about 6.3 s, any other under about 1.1 s. In a
  batch of 12 the median file (3.45 s) has value about +9.5 and runs.
- Cold start: no fit means everything runs and the result says so; a file with no coverage row runs; a file
  never timed has `s = 0` and runs until timed.

### 6.2 The planner (pure)

```
@dataclass(frozen=True)
class FileState:
    path: str                              # repo-relative; the only collision-free key
    uncovered_members: int | None          # e on this tree; None = no usable coverage
    uncovered_moves: int | None            # moves under this tree, made or in flight, with no green run of the file
    last_red_at: datetime | None           # newest non-flake, non-infrastructure red in the flake ledger
    guard: bool
    gate_only: bool                        # its module is run by no task verify
    changed: bool                          # by the tree, or on main since its covered commit

@dataclass(frozen=True)
class ScheduleSnapshot:
    tip_commit: str
    new_members: int                       # m
    cursor: int                            # this dispatch's rotation index
    files: tuple[FileState, ...]           # sorted by path: the enumeration
    helper_changed_modules: frozenset[str] # conftest or helper changed in an advance the lane did not make,
                                           # since the newest recorded move
    root_input_changed: bool               # by the tree or by such an advance; recorded, forces nothing
    must_run: frozenset[str]               # armed files for the root; an alone request's red-set files
    full_breadth: bool                     # an alone request whose red had no readable ids
    taken_at: datetime

class ScheduleUnavailableReason(StrEnum): MODE_OFF, NO_MODEL_FIT, STATE_UNREADABLE, CURSOR_UNAVAILABLE,
                                          TIP_UNRESOLVED, NO_MODULE_PLAN, ENUMERATION_MISMATCH

@dataclass(frozen=True)
class ScheduleUnavailable:
    reason: ScheduleUnavailableReason
    detail: str

@dataclass(frozen=True)
class FileDecision:
    path: str
    cls: FileClass
    run: RunReason | None                  # None = left out
    value: float                           # 0.0 when the reason was decided before the value
    seconds: float

@dataclass(frozen=True)
class MergeTestSelection:
    tip_commit: str
    cursor: int
    fit_id: int
    enumeration_digest: str
    decisions: tuple[FileDecision, ...]    # one per enumerated file, enumeration order
    trimmed: int                           # exclusions dropped because a command would not fit
    # derived: excluded -> frozenset[str]; complete -> bool (nothing excluded)

def plan_selection(snapshot, fit, params) -> MergeTestSelection
def uncovered_moves(covered_position, moves_after, unrecorded_advances, in_flight_below) -> int | None
def is_bound_due(uncovered: int | None, bound: int) -> bool       # None or >= bound - 1
def is_rotation_turn(path: str, cursor: int, period: int) -> bool # (cursor + sha1(path)) % period == 0
def enumerate_test_files(tree_paths) -> tuple[str, ...]           # sorted; _is_collectable_test_file
```

Decision order per file, first match: `full_breadth` (`FULL_BREADTH`); changed; its module in
`helper_changed_modules`; `gate_only`; in `must_run`; no usable coverage; value not negative; bound due;
rotation turn; otherwise left out. A helper is `conftest.py` or another `.py` file under a tests directory that
is not a test file; other files there force nothing.

`uncovered_moves` counts the distinct run keys among the `main_move` rows after the file's covered position,
plus one per advance the lane did not make, plus `in_flight_below`, the number of live in-flight entries this
tree is built on.

### 6.3 State and what "ran" means

`data/orchestrator/merge_test_schedule.db`, written only through `merge_test_schedule/state.py`. Deleting it is
a cold start.

```
file_coverage(path PRIMARY KEY, covered_commit, covered_at, run_key)
main_move(seq PRIMARY KEY AUTOINCREMENT, tip_commit UNIQUE, moved_at, members, run_key, mode,
          enumeration_digest, excluded_bits)
rotation_cursor(id = 1, value)
model_fit(fit_id PRIMARY KEY AUTOINCREMENT, fitted_at, payload, source_counts)
would_leak(run_key, file, cls, cursor, heat_from_cursor, settled, joined_to, PRIMARY KEY (run_key, file))
leak(episode_id PRIMARY KEY, file, leak_class, cause_sha, cause_task_id, detected_by,
     move_seq, members_exposed)
mode_state(id = 1, tripped_at, trip_reason, rearmed_at)

async def read_snapshot(store, git, flake_rows, tree: TestedTree, in_flight_below: int, module_configs,
                        must_run: frozenset[str], full_breadth: bool, now)
        -> ScheduleSnapshot | ScheduleUnavailable
async def record_verdict(store, selection, credited: Mapping[str, frozenset[str]], tip_commit, run_key,
                         mode) -> None        # module -> its files that ran, by the table below
async def record_move(store, git, tip_commit, members, run_key, mode, selection | None) -> BoundCheck
                                              # breaches: (path, uncovered, bound)
def last_green_main_commit(store, git, path) -> str | None
def left_out_at(store, moved_tip: str, path: str) -> bool | None      # None = unknown; False for a move in log
def effective_mode(configured: Mode, state: ModeState) -> Mode        # tripped -> at most log
```

A file *ran* on a tree when its module's test leg executed to completion and wrote a report on that tree, the
selection did not exclude the file, and either the leg ended green or its only failures were checks its cover
subtracted and the file holds none of them.

| Case | Counts as ran? |
|---|---|
| A green leg inside a red verify | Yes, for that module's files |
| A leg red only on subtracted known-red checks | Yes, for every file of the module the selection did not exclude, except the files of the subtracted checks |
| Any other red leg | No, for any file of that module |
| A leg whose session stopped early (a worker's death, an early stop), whatever its report lists | No |
| A cancelled or timed-out leg, or one with no report | No |
| A leg replayed from the verify cache | No |
| A green leg whose red was flake-suppressed | No |
| A remote host that returns no junit | Yes: the leg's outcome, its failing ids and the shipped selection are enough |

The dispatcher passes `in_flight_below` as the number of live entries whose verified commit is among the tree's
built-on merge commits. Coverage is the tested commit, compared by git ancestry, so the tree need not land.
Every advance of main writes one `main_move` row with the mode in force; the advances of one landing walk share
their verdict's run key and count as one move. In `log` mode coverage is what the schedule would have run,
which is always a subset of what really ran, so `log` to `on` needs no reset. `history_cap_commits`: a covered
commit deeper in main's history than this counts as no coverage.

### 6.4 The plan, pytest, the local runner and the remote host

```
class ScopeKind(StrEnum): ..., SCHEDULED
PlannedRun.excluded_targets: tuple[str, ...] = ()            # repo-relative
verify_cmd.py::with_ignored(cmd: VerifyCmd, paths) -> VerifyCmd    # appends '--ignore <path>' pairs
derive_verify_plan(..., selection: MergeTestSelection | None = None) -> VerifyPlan

@dataclass(frozen=True)
class WireSelection:
    mode: str                     # 'log' or 'on': a remote excludes only under 'on'
    enumeration_digest: str
    excluded_bits: str            # base64 bitmap over the enumeration
    n_files: int
MergeVerifySpec.test_selection: WireSelection | None = None
VerifyResult.schedule_report: ScheduleReport | None     # digest_matched: bool; would_exclude: int
def encode(selection, mode) -> WireSelection
def decode(wire, enumeration) -> frozenset[str] | ScheduleUnavailable
```

One selection is computed per dispatch in `run_post_merge_verify` and handed to the local runner by its
constructor; the spec carries it for the remote only. Retries and the cross-check use the same selection. The
remote enumerates its own checkout of the pushed tree: under `log` it decodes, returns a `ScheduleReport` and
excludes nothing; under `on` a differing digest runs everything and reports `ENUMERATION_MISMATCH`, and coverage
is credited from what ran. If a module's command would not fit one argument, exclusions are dropped in ascending
seconds until it does and `trimmed` counts them. The schedule never applies to the audit, the sweep, a control
run, a scan, a search or a task verify.

**The subset replay** (`merge_test_schedule/replay.py`; one offline-lane command, `merge-schedule-replay`). It
replays the newest `main_move` row whose run key is the verdict of that row's own commit, on that commit, with
the row's files really left out. It plans nothing, advances no cursor and writes no coverage. It runs at most
`replay_runs_per_day` times and only while the effective mode is `log`. Its record carries the row's run key,
the replay's test-leg wall seconds and those of the lane's nearest full audit pass on the same host; the merge
verify's own wall time is recorded beside them and not compared, because it ran on another host with other
legs. A test that fails in the replay reaches the lane's existing red path. Price: two runs a day at about a
fifth of a full run each, about 1.5 CPU-hours a day, for as long as record-only lasts.

### 6.5 What every merge verify records

The `merge_verify` row gains one bounded block, in `log` and `on` alike:

```
schedule: {mode, status, fit_id, prices, bound, cursor, new_members, root_input_changed, helper_changed,
  enumeration_digest, excluded_bits, by_reason: {reason: {files, seconds}},
  by_class: {cls: {files_run, file_members}}, bound_deficit_seconds, remote_report,
  failing: [{path, cls, uncovered_members, value, would_exclude}], failing_overflow}
```

**Would-leaks.** In `log` mode a merge verify that ends red and that the flake gate did not suppress writes one
`would_leak` row for each failing file, when the schedule would have left all of them out. `settled` is false
until the main probe (or, once phase B is live, the control) has answered "not main's"; a dropped probe leaves
it false. A row that joins an earlier one under the catch rule of section 6.1 carries `joined_to` and is not
counted. A file does not become recently red until the dispatch at which the schedule would next have run it
(`heat_from_cursor`); without that rule record-only measures the optimistic case (7 leaks against 21 for one
schedule; evidence 4).

**The readout** (`scripts/merge_test_schedule_readout.py`), on demand; A5 produces the first, gate C0 the second,
and each stop-rule escalation carries a fresh one. It reports: share of test-seconds by reason and by number of
members; would-leaks (settled and all, counted as catches) or leaks per 100 landings, by directory, with their
delay; would-leaks on trees that changed a helper or a root input; net value at the configured prices; fitted
against start hazards with the catch count behind each; the price of the bound; predicted against measured
seconds; the share of plans that were unavailable; the share of remote verifies whose digest matched; bound
breaches; replays with their wall time beside the audit's; controls run, their median seconds and the share
over budget; landed requests later named as a causing landing; and D14's two lists. Where a producer has not
yet written (no fit, no executions, no replay, no control), it says "no producer has written here", never zero.

### 6.6 The control run (`merge_lane/root_control.py`; no lane state)

```
@dataclass(frozen=True)
class FileCheck:
    check: Check              # the batching PRD's type (task 11049); a test check carries a module-relative node id
    file: str                 # repo-relative path of the test file: the schedule's key

async def run_control(git_ops, config, module_configs, sha, checks: Collection[FileCheck], *,
                      budget_secs) -> TreeRun
def failed_twice(run: TreeRun) -> frozenset[FileCheck]
```

`run_control` is task 11050's single-tree run applied to one commit: a fresh worktree provisioned as the gate
provisions its own, the checks run in the isolated form, each failure run a second time. It never raises and
leaves no worktree. `CheckStatus` and `TreeRun` are the batching PRD's and have one definition. A control writes
one `control_run` row: the commit, the checks, each status, its seconds and whether it ended over budget.

It runs on the dispatching host. In mode `log` (section 6.7) it runs detached and holds nothing. In mode `on`
the red path's control is awaited while the red verify's host lease is still held, for at most
`root_control_budget_secs`. Searches (6.8) take no verify host.

### 6.7 The known-red book and the red path

```
class ArmSource(StrEnum): ROOT_CONTROL, SCAN, PROBE, AUDIT
class ClearReason(StrEnum): PASSED_AT_LANDING, ABSENT_AT_LANDING, OPERATOR

@dataclass(frozen=True)
class KnownRed:
    check: FileCheck
    collects: bool            # False = the file does not collect; recorded and owned, never covered
    episode_id: str           # checks of one file open at the same time; and entries one landing caused
    first_red_sha: str        # oldest main commit on which the check failed twice
    last_green_sha: str | None
    armed_by: ArmSource
    armed_at: datetime
    fix_task_id: str | None
    passed_over: int
    expired_at: datetime | None

@dataclass(frozen=True)
class Cover:                  # what one dispatch may subtract; given to the local runner, shipped to a remote
    root_sha: str
    checks: tuple[FileCheck, ...]

class KnownRedBook:
    async def arm(self, checks, *, first_red_sha, source, evidence, collects=True) -> tuple[KnownRed, ...]
    def cover_for(self, root_sha, *, member_task_ids) -> Cover
    def owned_by(self, task_ids) -> frozenset[FileCheck]      # open entries whose fix task is one of these
    def must_run_files(self, root_sha) -> frozenset[str]
    def still_covers(self, cover) -> bool
    async def note_moved(self, moved_sha, *, reported_files, still_failing) -> tuple[KnownRed, ...]   # cleared
    async def clear(self, check, *, reason, by) -> None
    def note_release(self, request_id) -> int          # releases so far, persisted
    def storming(self, now) -> bool
    def open(self) -> tuple[KnownRed, ...]
    async def tick(self, now) -> None       # expiry, owner liveness, resume pending searches and filings

@dataclass(frozen=True)
class MainRedRelease:
    checks: tuple[FileCheck, ...]
    first_red_sha: str
```

- **Modes.** `merge_known_red.mode` is `off`, `log` or `on`. In `log` the lane runs a detached control for
  every red verify the arm below would take and records it; nothing is armed, covered or released. `on` is the
  rest of this section.
- **State.** Tables `main_known_red` and `main_known_red_release(request_id, releases)` in `runs.db`, written in
  the same step as each change and restored at start. The fix task's text, the events and the status block are
  renders of them. The Harness builds one book and hands it to the merge worker and the offline lane.
- **The red path.** `RedVerifyContext` gains `root_commit`, `book`, `stale_files` and `member_task_ids`. The
  lane's own verify passes a book; the train, the solo re-verify and the gate re-verify pass none and are
  unchanged. A failing check whose open entry is owned by a request in the tree is that request's own: it is
  never sent to the control and the request is blocked for it. For the other failing checks,
  `verify_failure_outcome.py::red_verify_outcome` gains one arm after the infrastructure arms, taken when: a
  book is present; the red has readable test ids and every red test leg's session ran to completion; the entry
  has a root; no lint or type leg is red; the entry will not be scanned by the batching PRD's scan (it has one
  own member, or scanning is off or not yet built, or the red has a blocker); and at least one failing file is
  stale at the root (its last green main commit is not the root). While the schedule's effective mode is not
  `on`, every failing file counts as stale. The arm calls `run_control` on the root.
  - All of those checks fail twice on the root: the book is armed and the arm returns `MainRedRelease`.
  - Some do: those are armed and the task-fault outcome names only the rest.
  - None do, or the control has a problem or is over budget: today's path, main probe included; a probe that
    confirms arms the book.
- **How a release reaches the lane.** `red_verify_outcome` and `_PostMergeVerify.run` return
  `MergeOutcome | MainRedRelease | None`. `run_post_merge_verify` keeps `MergeOutcome | None` for a call with no
  book and returns the wider type only when given one (an overload on `book`), so every existing caller and
  test is unchanged. `InflightVerifyRun._take_verdict` turns a release into an `InflightVerifyResult` with no
  outcome and status `InflightStatus.MAIN_RED_RELEASE`, beside the existing `REQUEUED`, and
  `_finalize_inflight` requeues the request, and for a batch owner its members, through `_requeue_request` with
  no un-chained mark: no outcome, no status write, no steward, no dry run, no retry or thrash count.
- **Subtraction** (`verify_known_red.py`, pure, runs where the worktree is). The cover lists the entries valid
  for the dispatch's root: `collects` true, `first_red_sha` the root or an ancestor of it, not owned by any own
  member of the tree, and not suspended by the storm guard. `verify_runner.py::LocalRunner.run_merge_verify`, on
  its not-passed branch and before `apply_merge_flake_suppression`, subtracts covered checks from the failing
  set, but only when every red test leg wrote a report listing its failing ids and its session ran to
  completion: no worker death (`verify.py::_shows_xdist_worker_death`), no early stop, and pytest's exit status
  is "tests failed". The flake gate judges the rest as today. With nothing left the result is passed with
  `over_known_red = covered` and continues into the unscoped type-check. `MergeVerifySpec.known_red: Cover |
  None` carries the cover to a remote host.
- **Evidence breadth.** `VerifyResult` gains `over_known_red` and a derived
  `breadth: WHOLE_TREE | SUBSET | NARROW | TRIVIAL`. `is_whole_tree_evidence` is "breadth is whole tree and
  nothing was subtracted" and stays the test for seeding the baseline. `ran_a_suite` (whole tree or subset) is
  what the result callback and the remote-green cross-check read. `_withheld_partial_pass` never withholds a
  subset pass or a pass over a known red; a narrow or trivial pass is withheld only for known-failing ids the
  book does not own.
- **Clearing.** Only by a move of main to its verdict's own tested commit (the last advance of a landing walk
  that completes) whose verify did not exclude the file, whose module test leg wrote a report, and whose failing
  ids do not include the check; or by an operator with a reason. A walk that stops early clears nothing. An
  entry with `collects` false clears at such a move whose module test leg wrote a report. A done fix task clears
  nothing.
- **The fix task.** One per episode through `MainFixTaskFiler`: high priority, the high merge lane, the
  reserved run slot. Filed when the search ends or after `fix_filing_wait_secs`, so its text is complete at
  filing and never edited. No escalation at arming.
- **Bounded.** At `max_red_hours` an entry is marked expired and one level-2 escalation is filed naming the fix
  task and its status. Passing over continues. Whether the schedule trips is the stop rule's (6.9).
- **Storm guard.** When more than `arm_storm_files` files have been armed by the control in 24 hours, the book
  stops arming from the control and issues no cover for those entries (today's path for them), files one
  level-1 escalation and says so in the status call. A broken environment on the dispatching host would
  otherwise read every red as main's. This guard is the book's own and does not depend on the schedule's mode.
  Price: a real break of more than 10 files in a day takes today's path.
- **Release cap.** One request is released at most `release_cap` times; the next red on main's checks takes
  today's path and files one level-1 escalation. Price: one blocked innocent in the rare case the cover never
  takes effect; without it a broken cover path would requeue one request for ever.

### 6.8 The search for the causing landing (`merge_lane/causing_landing.py`)

```
class LeakClass(StrEnum): PENDING, SCHEDULE, DIRECT_COMMIT, ENVIRONMENT, CACHE_REPLAY, RAN_AND_PASSED, UNSETTLED
                          # defined in merge_test_schedule/leaks.py, its one home

@dataclass(frozen=True)
class Candidate:
    sha: str
    task_id: str | None
    via_lane: bool
    file_left_out: bool | None        # merge_test_schedule/state.py::left_out_at

@dataclass(frozen=True)
class LandingSearch:
    episode_id: str
    candidates: tuple[Candidate, ...]         # advances of main, oldest first; last green excluded, first red included
    left_endpoint: CheckStatus | None         # the check on last_green_sha, run now
    cause: Candidate | None
    runs: tuple[TreeRun, ...]
    unsettled_reason: str | None

async def find_causing_landing(git_ops, config, module_configs, *, last_green_sha, first_red_sha, checks,
                               candidates, tree_budget_secs) -> LandingSearch
def classify(search: LandingSearch) -> LeakClass          # pure
```

The range is the file's last green main commit to the entry's first-red commit. The left end is run first: if
the check fails there now, the cause is the environment or another repository, not a landing. Then a binary
search with `run_control`, detached, one search at a time. `classify`: a failing left end is `ENVIRONMENT`; a
cause that did not come through the lane is `DIRECT_COMMIT`; a lane landing whose verify left the file out for
the schedule is `SCHEDULE`, for a cache replay `CACHE_REPLAY`; a lane landing whose verify ran the file is
`RAN_AND_PASSED`; no cause found and every candidate a lane landing that left the file out is `SCHEDULE`;
otherwise `UNSETTLED`. An unsettled search records no cause and the fix task carries the range. A move made in
`log` mode left nothing out, so no landing from record-only is ever `SCHEDULE`. Entries whose searches name the
same landing are joined into one episode with one fix task.

### 6.9 The stop rule (`merge_test_schedule/leaks.py`; pure)

```
class TripReason(StrEnum): RATE, DURATION

@dataclass(frozen=True)
class StopRule:
    leaks_per_100_landings: float; window_landings: int; false_trip: float; max_red_hours: float

def trip_count(rule) -> int       # smallest k whose Poisson tail at rate x window / 100 is at most false_trip
def decide(rows, would_leaks, open_entries, move_seq, tripped, rule, now) -> TripReason | Literal['rearm'] | None
```

Two trips. Rate: `SCHEDULE` leaks in the trailing window reach `trip_count` (8 at the defaults). Duration: an
entry whose leak class is `SCHEDULE` or still `PENDING` is older than `max_red_hours`; an expired entry of any
other class files its escalation and does not trip the schedule. A trip writes `mode_state`, files one level-1
escalation carrying a fresh readout, and the schedule's effective mode is `log`. While tripped the rule counts
settled would-leaks as catches (6.5). That is a larger measure than `SCHEDULE` leaks, since it cannot remove
environment reds, so re-arming is harder than tripping; the readout prints both. The schedule re-arms itself
once a full trailing window holds fewer than `trip_count` of them and no expired `SCHEDULE` entry is open.
Neither needs a person.

### 6.10 The audit hook (`merge_lane/known_red_audit_hook.py`)

Added to `offline_lane_pass.py::lane_pass_outcome_hooks`. On a confirmed outcome of the audit command with
reproduced nodes, each node becomes a `FileCheck` and the book is armed with the pass's head as `first_red_sha`
and source `AUDIT`; the detect run and the confirm run are the two failures. The audit's red also writes its
flake-ledger row as today, which makes the file recently red. The fix goes through the one owner path, and
`offline_lane_filing.py::covering_lane_task` accepts an open task that owns a book entry for the node, so the
lane files no second task. The hook needs only the lane's per-test red record, at whatever cadence the audit
runs.

### 6.11 Config, events, surfaces

```
merge_test_schedule:
  mode: off                              # off | log; 'on' is not a value of the enum until leaf C1 (section 8)
  bound_main_moves: 8                    # N: a tree must run a file that N-1 moves have missed; also the rotation period
  leak_price_full_runs: 25               # F
  delay_price_full_runs_per_request: 0.05  # g
  false_red_price_full_runs: 0.05        # K
  recent_red_days: 7
  older_red_days: 28
  start_hazard: {recent_red: 1.9e-3, older_red: 1.0e-4, guard: 6.5e-6, rest: 1.1e-6}
  fit_hazards: true
  hazard_prior_catches: 15
  seconds_window_days: 14
  hazard_window_days: 90
  history_cap_commits: 2000              # a covered commit deeper than this counts as no coverage
  gate_only_modules: [tests/repo_guards] # modules no task verify runs; their files always run. Emptied when
                                         # a task verify comes to run them (the follow-up filed by task 5654)
  root_inputs: [uv.lock, pyproject.toml, conftest.py, df_pytest_isolation.py]   # recorded; force nothing
  replay_runs_per_day: 2
  stop: {leaks_per_100_landings: 1.0, window_landings: 300, false_trip: 0.012}
merge_known_red:
  mode: off                              # off | log | on
  root_control_budget_secs: 600          # the batching PRD's bound for one tree's two runs
  release_cap: 2
  max_red_hours: 24
  arm_storm_files: 10
  search: true
  search_tree_budget_secs: 600
  fix_filing_wait_secs: 900
```

All are reload-without-restart leaves. No host name appears in any of them. Config load refuses the schedule in
mode `on` unless `merge_known_red.mode` is `on` and `merge_known_red.search` is true: without the search no
leak is ever classed `SCHEDULE` and the rate trip could never fire.

Events, declared in `event_store.py::EventType`: `main_known_red` (`armed`, `extended`, `owner_filed`,
`cleared`, `expired`, `owner_replaced`, `storm`); `merge_main_red_release`; `control_run`;
`merge_schedule_leak` (`opened`, `classified`, `closed`); `merge_schedule_trip` (`tripped`, `rearmed`);
`merge_schedule_bound_breach`. The final verdict's row carries `breadth` and `over_known_red`.

Surfaces: `harness.py::Harness.get_merge_halt_status` and the lane snapshot gain `known_red` (the mode; each
open entry: file, ids, first-red commit, age, fix task, verdicts passed over; whether the storm guard is on) and
`schedule` (configured and effective mode, last trip, the audit's last completed pass). `orchestrator known-red
list | clear --reason`. `orchestrator merge-test-schedule plan --tip <sha>` prints a selection from the live
store.

### 6.12 What changes meaning in the batching PRD

Each row is code in this PRD's own leaf, written after the named task has landed.

| Its contract item | Under this PRD | Change | In |
|---|---|---|---|
| A root failure spawns the main probe | the probe is after the fact and goes stale | `main_failed` arms the book; no probe | B5, after 11052 |
| "Released twice verifies alone" | a release caused only by armed checks needs no isolation | such a release does not count | B5, after 11051 |
| The readout of the lane's evidence | it should show the new states | passes over a known red, releases, leaks by class, landed requests later named as a cause | B5, after 11056 |
| `FailingChecks.complete` | "every module's test leg ran" no longer means every file ran | "every scheduled test leg"; the verdict's facts gain `breadth` and `over_known_red` | C1, after 11049 |
| An alone request's verify | a solo subset verify could leave out the test that failed | its dispatch puts its red set's files in `must_run`, or sets `full_breadth` when the red had no ids | C1, after 11051 |
| Cleared "lands only inside a tree that passes a full verify" | the later verify is a subset too | "passes a merge verify"; the cleared defect rate is fitted, so no rule change | C1, after 11052 |
| The fitted defect rate | a leaked defective request is recorded as landed | none; understated by at most the leak rate, about one point against 0.14 | none |
| The cost of a verify in the batch rule | a larger batch's verify now runs more test-seconds, which a rule that counts verifies cannot see | none here; the readout reports test-seconds per verify by number of members, and the rule's cost per verify is revisited at C0 | none |
| The scan cost ratio | a shorter verify raises it | none; 0.05 becomes about 0.07 to 0.13, under the 0.4 switch | none |

### 6.13 Invariants

Schedule:

- **S1 (widen only).** Every missing, unreadable or unresolvable input makes a file run. No failure path leaves
  a file out. The reason is on the result and the event.
- **S2 (bound).** No tree is planned with file f left out when `is_bound_due(uncovered_moves(f), N)`. The same
  two functions are called at plan time, in `record_move`'s check and in the readout. A breach is an event and a
  level-1 escalation naming path, count and N. A tree stacked on in-flight trees counts them, so their landing
  first is not a breach; a batch that lands on one verdict is one move.
- **S3 (evidence).** `file_coverage` advances only as section 6.3's table allows, in `log` and `on` and on
  every runner.
- **S4 (honest verdict).** A selection that is not complete makes the verdict's breadth `SUBSET`.
- **S5 (one selection per dispatch).** Retries, the cross-check and the remote run the dispatch's selection.
- **S6 (pure, restart-proof).** `plan_selection` is pure and total. A fresh instance over the same store yields
  the same selection for the same tree and cursor.
- **S7 (changed).** A test file the tree changes, or that changed on main since its covered commit, is never
  left out. A module whose conftest or helper a direct commit changed runs in full at the next tree.
- **S8 (must run).** Files of the book's entries valid for a root, and an alone request's red-set files, are in
  every run set planned on that root.
- **S9 (cache).** While the effective mode is `on`, a merge-role pytest unit is a cache miss with reason
  `scheduled` and is not recorded.
- **S10 (no removal).** The schedule never removes a file from the enumeration and never acts on negative
  value; it reports it.
- **S11 (bounded record).** The event block has fixed-size parts and a capped failing list whose overflow is
  counted.
- **S12 (the gate cannot be turned on early).** `on` is not a value of the schedule's mode enum until leaf C1
  lands, C1 depends on gate C0, and a remote host excludes only when the selection it is sent says `on`.

Known red:

- **K1.** An entry is armed only on two failing runs of the check on one main commit.
- **K2.** A verdict subtracts a check only if the cover it was given lists it. A cover never lists an entry
  owned by a request in its tree.
- **K3.** No request is blocked, billed (status write, steward, retry budget, thrash count) or convicted for a
  check that its cover lists or that fails twice on its root. Two exceptions: a check whose open entry the
  request's own task owns, and a file that does not collect.
- **K4.** A verdict is a pass over a known red only when every red test leg wrote a report listing its failing
  ids, its session ran to completion, and all the ids are covered. A red lint or type leg, a leg with no report,
  a session that stopped early, a timeout and a file that does not collect are never subtracted. The rest of
  the gate ran as for any pass.
- **K5.** A subset pass, a pass over a known red, a narrow pass and a trivial pass never seed
  `verify.py::seed_main_baseline`.
- **K6.** Before the advance of a pass over a known red the lane calls `still_covers`; a cleared entry voids the
  pass and the request is requeued unblamed.
- **K7.** An entry is cleared only by evidence (6.7) or by an operator with a reason.
- **K8.** Every open entry has a live fix task or one being filed. An owner that goes terminal while the entry
  is open is replaced, and the replacement is counted.
- **K9.** A failed or corrupt load of the tables starts the book empty, writes `ok: false` with the reason and
  files one level-1 escalation; the lane then behaves as it does today.
- **K10.** The release count and the storm guard's state are persisted and restored.
- **K11.** A leak is counted toward the stop rule only as `SCHEDULE`, after a back-to-back control showing a
  pass on `last_green_sha` and two failures on `first_red_sha` on one host.
- **K12.** Searches, and controls in mode `log`, take no verify host. In mode `on` the red path's control holds
  its verify's lease and is bounded.

## 7. Boundary-test sketch (B + H)

Each row is asserted from both sides of its seam: the planner and state against the gate, the book against the
lane and the runner, the schedule against the book. Fakes answer by tree; no row patches a private name.

| # | Scenario | Preconditions | Postconditions |
|---|---|---|---|
| 1 | Cold start | Store empty; a fit exists | Every file selected `NO_COVERAGE`; after the green verdict every file has a coverage row; the next dispatch leaves files out |
| 2 | No fit, or store unreadable | No `model_fit` row; or the file is locked | `ScheduleUnavailable` with the reason; everything runs; the reason is on the result and the event; nothing raises |
| 3 | No rows yet | A fit over empty tables | The fitted hazard of every class equals its start value |
| 4 | Restart | Coverage, moves and cursor written; process restarts | A fresh instance through the public constructor returns the same selection for the same tree and cursor |
| 5 | Red leg in one module | Module A's test leg red, B's green | B's selected files are credited at the tested commit; none of A's |
| 6 | A cancelled verify on a file's turn | File f takes its turn; the verify is cancelled | No coverage for f; f is selected `BOUND` by the time N-1 moves lie above its last green run |
| 7 | A stacked tree | Tree T2 is built on in-flight tree T1; f is 6 moves stale at T1's root and left out of T1 | T2's plan counts T1: f runs in T2; when T1 lands first, `record_move` reports no breach |
| 8 | Bound breach is audible | A fixture planner leaves out a bound-due file | `record_move` returns the breach; a breach event and a level-1 escalation name path, count and N; f runs at the next dispatch |
| 9 | Direct commit | Main has commits newer than the newest `main_move` row, one of which edits test file t and another module A's `conftest.py` | The advance counts as one move and one request; t runs as `CHANGED`; every file of A runs as `HELPER_CHANGED` at the next tree |
| 10 | Changed, new, gate-only | The tree modifies one test file and adds another | Both run, and every `tests/repo_guards` file |
| 11 | Remote dispatch | Spec carries bitmap and digest; the remote enumerates the same tree | Under `log`: a `ScheduleReport` with digest matched and a would-exclude count, nothing excluded. Under `on`: the remote's excluded set equals the dispatcher's; a green remote leg credits its files with no junit |
| 12 | Remote enumeration differs | The remote's digest differs, mode `on` | The remote runs everything and reports `ENUMERATION_MISMATCH`; coverage is credited from what ran |
| 13 | A batch of 12 | `new_members = 12`; default prices | The median file (3.45 s) runs with reason `VALUE`; the 700 s file is left out unless it is its turn or the bound forces it |
| 14 | Record-only | Mode `log`; a red on two files the schedule would have left out, not a flake; the same request fails again next day | Every file really ran; two `would_leak` rows, `settled` once the probe answers; the second day's rows carry `joined_to`; the files are not recently red until the dispatch at which they would next have run |
| 15 | A subset pass seeds nothing | Mode `on`; a green verify left files out | Breadth `SUBSET`; no baseline entry for its commit; the result callback and the cross-check still fire; the pass is not withheld; it lands |
| 16 | Cache | Mode `on`; cache merge mode `on` | Every merge-role pytest unit is a miss with reason `scheduled`; lint and type units replay as before |
| 17 | The subset replay | Mode `log`; the newest move's row is its own verdict's | The command runs that row's selection on that commit with the files really out; its record has the replay's and an audit pass's test-leg wall times; no coverage row and no cursor change. In mode `on` it does not run |
| 18 | A leak found by an innocent single | Landing L broke test T in file F, left out of L's verify. Request R, unrelated, runs F and T fails, also in the flake gate's re-run | The control fails T twice on R's root; the book holds T; the verify's result has status `MAIN_RED_RELEASE`; R is requeued with no outcome, no status change, no thrash count; R's next verify is given a cover, passes over T and lands |
| 19 | A guilty single | As 18, but T passes on R's root | Nothing is armed; R is blocked as today |
| 20 | Mixed | T is main's, U is R's | T is armed; R is blocked for U only |
| 21 | A caller with no book | A train's verify is red on a test that fails on main | The arm is skipped; today's path; the return type it sees is unchanged |
| 22 | The same leak in a batch, before task 11052 | A chain of 3 is red on T only; T fails twice on the root | T is armed; all three are requeued with no un-chained mark; the next chain verify passes over T and lands |
| 23 | The same leak in a batch, with the scan | A batch of 4 red on T (main's) and U (member 3's) | The control does not run; the scan's `main_failed` arms T; no probe; member 3 is blocked for U; the other three are released and that release does not count toward "released twice" |
| 24 | Found first by the audit | No merge verify has run F since the break; the audit's pass at head H reproduces T | The book holds T from H, source `AUDIT`, with one fix task; a verify on a root at or after H passes over T; the lane files no second task |
| 25 | A file that does not collect | F fails to collect on the root; the probe confirms | The book records F with `collects` false and files the fix task; no cover lists it; merges whose module cannot run are blocked as today; the entry clears at a move whose module leg wrote a report |
| 26 | A second, different break of an armed file | T is armed; R2 breaks V in the same file | T is subtracted; V remains and passes on the root; R2 is blocked for V |
| 27 | A second break of the same test, met by the fix | T armed, owned by fix task X; another landing breaks T again; X fixes the first cause | X's verify has no cover for T and T is X's own: no control; X is blocked on it; the entry stays open |
| 28 | Two entries in one module | T (file F) and W (file G) armed in module A; the fix for T lands with W still failing | That move's leg is red only on W, which its cover subtracts: T is cleared; F and every other selected file of A but G is credited |
| 29 | A flaky late failure | F left out for 6 moves; T fails, then passes in the flake gate's re-run | Green as today with a flake observation; nothing armed; no leak row |
| 30 | Armed, then passes without a fix | T failed twice on a root; the next move runs F and T passes | The entry is cleared at that move; the row is `UNSETTLED` or `ENVIRONMENT`, not `SCHEDULE` |
| 31 | A restart between arming and filing; during a control | (a) T armed, search running, no fix task, restart. (b) The orchestrator stops while R's control runs | (a) A fresh book lists T; a verify failing only T passes over it; the search runs again; the fix task is filed once. (b) R is recovered as a waiting request and verified again; it is not blocked by the interrupted verdict |
| 32 | The book cannot be loaded | Tables unreadable at start | Empty book, `ok: false`, one level-1 escalation; the next red on main is a first sighting |
| 33 | Cannot be attributed | No root; or the control is over budget | Nothing is armed by the control; today's path; a confirming probe arms with source `PROBE` |
| 34 | A root older than the break | T armed from S5; R4 was built on S3, an ancestor | R4's cover does not list T; the control runs on S3: a pass there blocks R4, two failures move `first_red_sha` back and release R4 |
| 35 | The fix lands; a direct-commit fix | T armed. (a) X's verify passes T and lands. (b) A direct commit fixes T while R5 holds an unlanded pass over T | (a) cleared `PASSED_AT_LANDING`; the leak row closes with requests exposed. (b) R5's re-read finds no cover; R5 is requeued unblamed |
| 36 | The causing landing is named | 5 lane landings in the range; T passes on the first two and fails twice on the third; a second armed file's search names the same landing | At most 4 trees run per search; class `SCHEDULE` naming the third landing; both entries share one episode and one fix task; nothing is written to the landing's task |
| 37 | Environment; a direct commit; record-only | (a) T also fails on the last green commit run now. (b) The search settles on a direct commit. (c) The causing move was made in `log` | (a) `ENVIRONMENT`. (b) `DIRECT_COMMIT`. (c) never `SCHEDULE`. None counts toward the stop rule; verifies pass over as for any entry |
| 38 | The rate trip and the way back | The eighth `SCHEDULE` row inside the window | Effective mode `log`; one trip row and one level-1 escalation; after a full window with fewer settled would-leaks than the trip count and no expired `SCHEDULE` entry, mode `on` again with a re-arm row; no person acted |
| 39 | Not temporary | (a) A `SCHEDULE` entry 24 hours old still failing. (b) An `ENVIRONMENT` entry the same age | Both: marked expired once, one level-2 escalation, verifies keep passing over, the lane is not halted. (a) also trips the schedule; (b) does not |
| 40 | The storm guard | 11 files armed by the control inside 24 hours | The book arms no more from the control and issues no cover for those entries; one level-1 escalation; the status call says so; this holds with the schedule off |
| 41 | The release cap | R released twice; its third verify is red on the same check | Today's path and one level-1 escalation; no third release; the count survived a restart |
| 42 | An alone request | A red batch on T could not be scanned; members verify alone; T's file is not in the next slice | Each solo verify's run set contains T's file; with no readable ids each runs full breadth |
| 43 | A docs-only merge over an owned red | T armed; a narrow-gate pass; the in-memory baseline also lists T | Not withheld; with a second known-failing id the book does not own, withheld as today |
| 44 | A batch lands on one verdict | A batch of 8 passes and its landing makes 8 advances; then the walk of another batch of 5 stops after 2 | The first is one move: the next tree is not forced to run every file the batch left out. The second is one move too, and it clears no entry |
| 45 | An armed test kills its worker | T is armed; in R's verify T's worker dies and the session ends with tests unrun | Nothing is subtracted; no file of the module is credited; the verdict is red as today |
| 46 | The fix task inside a batch | A batch of three contains fix task X; the armed test T still fails | The cover does not list T; the tree is red; X is blocked for T; the other members take the red-batch path they would for any member's failure |
| 47 | Helpers and root inputs | (a) A request changes module A's `conftest.py`. (b) A request changes the lock file. (c) A direct commit changes the lock file | (a) and (b) force nothing; the block records `helper_changed` and `root_input_changed`. (c) is recorded on the next tree's block and forces nothing |
| 48 | Controls in record-only | `merge_known_red.mode: log`; a red verify the arm would take | A detached control runs and writes a `control_run` row; nothing is armed, covered or released; no verify host is held |

## 8. Decomposition plan

Three phases. Phase A leaves nothing out at the merge gate. Phase B changes what happens on a red main and
leaves nothing out. Phase C leaves files out, and every leaf of it depends on gate C0.

A config change for dark_factory is its own leaf (A6, B2, B6, C3), because a key can only be set once the
running orchestrator knows it: each is a simple task that depends on a deterministic deploy task following its
code leaves (`docs/task-authoring.md`). Sizes follow the leaf-size bands of `.claude/skills/prd/project.md`; new
code is in new modules (D15).

**Phase A: the schedule in record-only.**

- **A1. The value model, the planner and the store.** `merge_test_schedule/model.py`, `plan.py`, `state.py`;
  the config block with `mode: off | log`; `orchestrator merge-test-schedule plan --tip <sha>`. Unlocks A2, A3,
  A4.
- **A2. Record at the gate.** `merge_test_schedule/record.py` and call sites: the dispatch (cursor, snapshot,
  selection, handed to the local runner and encoded into the spec), the remote's decode-and-report, the verdict
  (coverage), each advance of main (row, bound check, breach event), the `schedule` block on `merge_verify` and
  in `get_merge_halt_status`, would-leak rows. Depends on A1. Unlocks A3, A4, A5, A6, B3, B4. Scenarios 1, 2, 4
  to 10, the `log` half of 11, 13, 14, 44, 47.
- **A3. The daily fit.** `fit_model` wired to task 12332's store and this PRD's rows, as a background service.
  Depends on A2 and on task 12332. Signal: a `model_fit` row written by the service in production; the plan CLI
  shows its id, each class's hazard with the catches behind it and how many files are timed; the flake rate
  reads "absent" until executions exist. Scenario 3.
- **A4. The plan kind and the subset replay.** `ScopeKind.SCHEDULED`, `PlannedRun.excluded_targets`,
  `verify_cmd.py::with_ignored`, `derive_verify_plan(selection=)`, `merge_test_schedule/replay.py` and its
  offline-lane command. It is an evidence command: every file it leaves out was run by the merge verify it
  replays. Depends on A2. Unlocks A6. Signal: replay records on disk under the offline lane's records, each with
  its test-leg wall time beside an audit pass's, for each module's command form; a test that fails only in the
  subset reaches the lane's red path. Scenario 17.
- **A5. The readout.** `scripts/merge_test_schedule_readout.py`. Depends on A2, A3, A4. Unlocks A6. Signal: run
  on the live store it prints every section, or "no producer has written here".
- **A6. Switch record-only on for dark_factory.** One config change: `merge_test_schedule.mode: log` and the
  replay command. Depends on A2, A4, A5 and their deploy. Signal: real `merge_verify` rows carry the block;
  `file_coverage` rows were written by real verdicts; a remote verify's `ScheduleReport` shows a matching
  digest; the first dated readout, under `plans/rotating-merge-test-schedule-prd.measurements/`, has every
  section either measured or marked "no producer has written here".

**Phase B: the known-red path.** Every leaf depends on gate 10577 (ruling L2).

- **B1. The book and the control run.** `merge_lane/known_red.py` with its two tables, the storm guard and the
  release count; `merge_lane/root_control.py`; mode `log`, in which a detached control runs for every red verify
  the arm would take; `control_run` rows; `orchestrator known-red list | clear`; the `known_red` block in
  `get_merge_halt_status`. Depends on tasks 11049 and 11050. Unlocks B2, B3, B4. Scenarios 32, 40, 48.
- **B2. Switch control recording on for dark_factory.** One config change: `merge_known_red.mode: log`. Depends
  on B1 and its deploy. Signal: `control_run` rows from real red verifies, with their seconds; nothing armed.
- **B3. The red path and the pass over.** `RedVerifyContext`'s new fields, the arm in `red_verify_outcome`, the
  release through `_take_verdict` and `_finalize_inflight` with the new `InflightStatus` member, the cover to
  the local runner and in the spec, `verify_known_red.py`, evidence breadth and `ran_a_suite`, the baseline and
  withholding rules, the re-read before the advance, the delta on `docs/narrow-merge-gate.md`. Depends on B1
  and A2. Unlocks B4, B5, B6. Scenarios 18 to 22, 25 to 28, 31, 33 to 35, 41, 43, 45, 46.
- **B4. The causing landing, the leak rows and the audit hook.** `merge_lane/causing_landing.py`,
  `merge_test_schedule/leaks.py` (classes and rows), `merge_lane/known_red_audit_hook.py`, the covering-task
  lookup, the fix task's text. Depends on B1 and A2. Unlocks B6. Scenarios 24, 29, 30, 36, 37.
- **B5. Batching amendments.** The first three rows of section 6.12, in the files tasks 11051, 11052 and 11056
  created. Depends on B3 and on those three tasks. Unlocks C1. Signal: a scanned red batch whose root fails
  writes a `main_known_red` `armed` event with source `SCAN` and spawns no probe. Scenario 23.
- **B6. Switch the known-red path on for dark_factory.** One config change: `merge_known_red.mode: on`. Depends
  on B3, B4, their deploy, and a readout of B2's `control_run` rows (median seconds, share over budget) in the
  leaf's record. From here a merge whose only failures are armed lands, with the schedule still off. Signal: on
  the next real red main, `orchestrator known-red list` shows the entry, a `merge_main_red_release` row names
  the first merge to meet it, later `merge_verify` rows show `over_known_red`, one fix task exists naming the
  landing or the range, and the entry clears at the fix's landing. Main has gone red about twice a week since
  2026-11-09, so this does not wait for the schedule.

**Phase C: turning it on.**

- **C0. Leo's turn-on decision.** A decision task with a 14-day delayed milestone. It depends on A6 and on a
  predicate task that is done when `runs.db` holds a `main_known_red` `cleared` event with reason
  `PASSED_AT_LANDING`, the first red main the path handled end to end. It brings a fresh readout (section 6.5)
  set against the pass marks of section 3.1, and the episodes phase B handled. He rules L1, L3, L4, L5 and L6.
- **C1. Leave files out at the gate.** `on` joins the schedule's mode enum under the load-time condition of
  section 6.11; the remote excludes under `on`; coverage in `on`; S9 at the cache decision; `must_run` and
  `full_breadth` from the book and from alone requests; the stop rule wired to `mode_state` and its re-arm; the
  rows of section 6.12 marked C1; the deltas on `merge_verify_breadth`, `docs/task-role-pytest-floor.md` and the
  cache PRD; `OPERATIONS.md`. Depends on C0, A1 to A6, B1 to B6, and tasks 11049, 11051, 11052. Unlocks C2.
- **C2. The integration gate.** The boundary table end to end on a fixture repository with a planted defect that
  the schedule leaves out, a later verify finds, the control attributes, the lane passes over, the search names
  and the fix clears; the remote digest mismatch; a restart in the middle; the rate trip and re-arm. Depends on
  C1. Unlocks C3. Scenarios the `on` half of 11, 12, 15, 16, 38, 39, 42 and the whole table as a regression.
- **C3. Switch the schedule on for dark_factory.** One config change: `merge_test_schedule.mode: on`. Depends on
  C2 and its deploy. Signal: `merge_verify` rows with breadth `SUBSET`; the readout's measured share of
  test-seconds and wall time against record-only's prediction; the stop rule's state in
  `get_merge_halt_status`.

**Companion corrections at decompose.** Pointer notes only on tasks that have no plan yet: 8403, 8396, 12332,
11050. For 7921, 8411, 7922 and 7924, whatever ruling L2 says. On gate 10577 itself, a pointer to rows L2 and L7
above and to the evidence file's section 5, which gives for the six red-main episodes since 2026-11-09 what the
gate asks for: cause, hours red, verifies started and failed on the red, tasks blocked and lane-hours, and what
a hold would have added.

## 9. Design invariants, walked (G7, advisory)

- `contracts-machine-checked` (INV-1): the schedule's `mode` is a schema enum without `on` until C1; the two
  load-time conditions are schema checks; `SCHEDULED` and `excluded_targets` are checked by tests.
- `structured-facts-at-failure` (INV-2): the left-out set is a bitmap and digest; reasons, classes, leak classes
  and unavailable reasons are enums; a breach names path, count and N.
- `corroborate-before-acting` (INV-3): the remote checks the digest before excluding; exposure is computed from
  the ancestry of the tree being verified; the lane re-reads the cover before the advance (K6); a done fix task
  clears nothing (K7).
- `storm-escape-required` (INV-4): the book's storm guard and release cap, live from B1; unavailable plans and
  breaches are counted on the event; the stop rule's escalations are one per trip.
- `no-lockstep-duplication` (INV-5): one enumeration function on both hosts, checked by digest; one check
  vocabulary and one tree run, the batching PRD's; `LeakClass` defined once.
- `status-matches-liveness` (INV-6): a released request keeps its status and returns to the queue.
- `holds-owned-and-bounded` (INV-7): the design introduces no hold. A book entry has an owner (K8), a bound
  (`max_red_hours`) and a surface.
- `loop-thread-occupancy-bounded` (INV-8): the snapshot read makes one first-parent listing capped at
  `history_cap_commits` and one tree listing, groups files by covered commit, and runs off the loop thread; the
  planner is pure work over about 3,200 rows; the fit is a background service.
- `one-fact-one-home` (INV-9): D5, and section 5's row on task 12332.
- `guards-exercise-behaviour` (INV-10): the `--ignore` rendering, the bitmap round trip, the digest mismatch and
  the planted-defect drill are executed against fixtures.
- `no-silent-fail-soft` (INV-11): S1; a subset verdict says `SUBSET`; a trimmed list carries its count; a remote
  that cannot decode says so; the schedule cannot be on with the search off.
- `exceptions-owned-or-ratified` (INV-12): the book silences a failing test for other merges; every entry has an
  owning fix task and a bound. The schedule adds no allow-list.
- `readers-prove-their-producer` (INV-13): record-only runs the planner, the writers, the remote decode and the
  readout in production before anything is left out; controls are recorded before any holds a host; phase B is
  proven on real red mains before the schedule relies on it. Not proven before turn-on: `--ignore` on a remote
  host inside a real merge verify, and the stop rule's `SCHEDULE` rows. C2's fixture drill stands in for both.
- `sampler-vocabulary-one-table` (INV-14): does not apply; no load-sampler metric is added.
- `scheduling-state-survives-restart` (INV-15): coverage, moves, cursor, fit, would-leaks, leak rows and mode
  state are restored from `merge_test_schedule.db`; the book, the release counts and the storm state from
  `runs.db`.

## 10. Out of scope

- A red lint or type leg on main, and a task verify that inherits a red main: both keep today's path. Two of the
  28 episodes on record, 12% of their lane-hours, were of the first kind (evidence 5).
- A red main that shows only inside the full suite and passes in isolation: the control reads it as not main's;
  the main probe remains its only detector.
- Switching the main-tip sweep off and narrowing the audit: ruled on 2026-11-29, carried by gate task 10458.
- Reverting a landing; gating the fleet redeploy on a fully green main commit.
- Counting a green audit pass as coverage; using the verify cache's per-test tier to stop counting exposure for
  files whose inputs did not change. Both are later slices that record-only evidence can price.
- Re-sizing batches for a verify whose cost now grows with the batch (section 6.12).
- Rotating lint or type legs. They run as today.
- Selection at task verify (tasks 8396, 8397, 8400) and the cost-class work (task 8398).
- Other projects. The schedule and the known-red path are off by default.

## 11. Open questions (tactical)

1. **`--ignore` under parallel workers and from the repository root.** Proven by an executed test in A4 for each
   module's command form (`uv run --directory <module>` and `uv run --project shared` from the root).
2. **Whether the first merge to meet a leak can land without a second verify**, by finishing the gate in place
   once the control has cleared it. Saves about one verify per episode. Decide in B3 from B2's recorded
   controls.
3. **Whether a released request keeps its arrival age in the queue's order.** Read `_requeue_request`'s effect
   before B3; if it does not, "not blocked" still costs that one request a second wait.
4. **A typed home for the flake ledger's infrastructure reasons**, shared with the lane's own predicate, so "not
   an infrastructure red" has one definition. Decide in A2.
5. **`history_cap_commits` and the cost of the snapshot read** on the loaded host. Measure in A2.
6. **`tests/scripts` files run in two modules** (task 3383). The schedule decides per path and applies the
   exclusion in both.
7. **The false-red price K** rests on 7 blocking runs of 179; refit once task 12332 gives executions.
8. **Whether the audit's detect and confirm runs are on one main commit**, as K1 needs. If not, the hook arms on
   the confirm run's commit and runs one control there. Decide in B4.
9. **Whether each change to what a remote host is sent needs the remote rebuilt before dispatches are
   accepted**, and so how A2 and B3 deploy. Read the remote gate's identity check in A2.
10. **What pytest's exit status and report are after a worker's death** under the modules' no-restart setting.
    K4 relies on recognising it from the output; confirm by an executed test in B3.

## 12. META check

If this PRD is decomposed and queued without further oversight: phase A is complete and coherent on its own and
departs from no ruling. Phase B is complete to the recommendation in L2 and is parked behind the existing
decision task 10577; a different ruling changes one lane action, named in L2. Phase C is complete to the
recommendations in L3 to L6, each a single setting or class rule, and cannot start before gate C0. The questions
of section 11 are local: either answer leaves the design as described.
