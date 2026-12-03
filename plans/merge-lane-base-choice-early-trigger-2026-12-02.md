# Merge lane base choice: gate 12425 early trigger, 2026-12-02

Read-only investigation carrying out the SESSION BRIEF items 1-3 of gate task 12425 under its EARLY TRIGGER. Specimen: `esc-__merge_verify_base_divergence__-93` (member L1 `-92`). Nothing was filed or changed.

**In one paragraph.** Task 11002's dispatch-time rule re-anchored 8452 onto 10102's own merge commit. Ten seconds later 10102's verify finished building a deep chain of three requests that land before 8452. The rule reads "what a successor stacks on" from the entry's built chain, which is published only after the build. The merger's look-ahead waits for that publication; the base policy does not. 11002's one-re-anchor bound then lets 8452 verify on a tree that lacks three predecessors. Unlike the cases gate 12425 was filed for, this one lost a whole verify, not a merge: 75.0 min of host time, and about the same again in landing delay for 8452. It is the first `reanchor_onto_dead_tip` hit ever: the 38 earlier hits on three projects were all `off_frozen_tip`.

## 1. The specimen

Times are UTC on 2026-12-02. Rows are from `data/orchestrator/runs.db`; "journal" means `orchestrator-dark-factory.service`.

| Time | Event | Evidence |
|---|---|---|
| 21:33:21 | 8452 is stacked at depth 2 on `f257a1977b`, the tip of 10102's chain (10102 + 12420, 11488, 8420). It waits 58 min for a host. | 806195-6 |
| 22:30:38 | Head 10085 is red. The cascade cancels 10102's chain verify at 59% (57.4 min). | 807026, 807031 |
| 22:30:55 | 10102 is re-merged on main as `da36053ff0` (`no_tip`). Its re-dispatch reserves the same three links. | 807046 |
| ≈22:31:09.1 | 10102's verify task starts `build_chain`. | journal, `elapsed_ms=10126` |
| 22:31:10.59 | 8452's base is dead (`chain_released`). The policy takes the newest live entry, 10102, whose successor base still reads `da36053ff0`. 8452 is re-merged there (`live_tip`). | 807052-3 |
| 22:31:19.18 | The build publishes 10102's chain tip `1b1530c2c3`. | journal |
| 22:31:20.47 | The detector fires at 8452's verify start. | 807055 (L1 -92) |
| 22:31:20.64 | The merger stacks 6636 on 8452's new commit `4f8804f0e1`. | 807056-7 |

**Cause: the race is confirmed, with one refinement.** The first investigator was right that `remerge_base.py::_newest_live_base` read 10102 mid-build. The refinement is why it read the wrong value:
1. `verify_dispatch.py::VerifyDispatcher._place` reserves 10102's links at dispatch, and `_start_verify` stores them as `InflightEntry.chain_plan`.
2. The built chain reaches the entry only when the build returns, through `VerifyDispatcher._publish_build` → `types.py::InflightEntrySlot.publish_chain`.
3. Until then, `remerge_base.py::entry_successor_base` returns the entry's own commit.

The merger already handles this window: `worker.py::SpeculativeMergeWorker._dispatch_deciding` defers its look-ahead to the build (task 7824).

The first investigator's other two points are also confirmed:
- **Rule (e), one re-anchor per dispatch.** `VerifyDispatcher._dispatch_on_free_host` computes the anchor once. Nothing re-checks it after the awaits in `_launch` and `_place`.
- **The "dead" label is wrong.** `verify_base_detector.py::_kind_of` keys only on `anchor.speculative`, and `da36053ff0` was never dead.

**What happened to 8452's verify: it was thrown away, and 75.0 min of verify host time was lost.**
- 10102's chain passed and all four of its requests landed by 23:48:42.
- 8452's verify passed at 23:46:27 after 75.0 min. Its row reads `stacked`/`live_tip`, so the throughput instrument counts it as a good stacked verify.
- At 23:49:01 the gate rebased 8452 onto `1b1530c2c3`. The changes were disjoint, but the whole-tree gate (`merge_verify_breadth=full`) forced a full re-verify (row 808261).

Had 8452 been anchored on `1b1530c2c3`, it would have landed on its 23:46 verdict. Instead it lands about 75 min later, if it passes, and holds its fused-memory locks until then. Appendix D lists the rows.

**Knock-on.** The merger stacked 6636 on 8452's wrong-lineage commit, and the detector stayed silent because that commit was the frozen tip: the journal shows no §5.3 warning at 6636's 23:48:42 verify start. 6636's verify was cancelled after 25 s, `gate_reanchor` (808265). It was cheap only because 6636 got a host just before the gate.

## 2. Residual waste on code that contains task 11002

**Window.**
- Dark-factory: 16:15Z (run-8470c931ead8, `aa98c9a483`) to 22:45Z, 6.5 h.
- Reify: 14:42Z (run-73a76edb6041, `36e2fab744`) to 22:45Z, 8.0 h.

Both runs contain `5492f74791`. Gate 12424 has not fired (it is dated 12-10), so no weekly rate can be measured yet: these are counts over 14.5 project-hours.

| Figure | DF | Reify | Counting rule |
|---|---|---|---|
| Fresh dequeue built on main, then discarded `not_on_live_tip` | 0 of 1 | 0 of 2 | `merge_dequeued` with no `speculative_merge`, followed by a `speculative_discard` with reason `not_on_live_tip`. All three dequeues had an empty frontier, so 0 merge seconds were lost. |
| Main-based verify beside another verify, by anchor_reason | 0 | 0 | `merge_verify` rows at depth ≥ 1 whose `base_relation` is not `stacked` or `rebased_head`. All 11 main rows are heads or gate re-verifies. No `no_permit` row appears. |
| Gate re-anchor cancels | 0 | 1 (7792: 36.8 min; `fraction` is null) | `merge_verify_cancelled` with `cause=gate_reanchor`; all elapsed time counts as lost. For scale, 11-04 to 12-02 (mostly pre-11002): DF 81 cancels / 16.5 h, reify 24 / 10.8 h. |
| Cascade fall to main, verified beside a live entry | 0 | 0 | A fall-to-main void whose next verify is at depth ≥ 1. All five fell-to-main items verified as heads. |
| **New: re-anchor onto a tip whose chain was still being built** | 1 of 4 | 0 of 4 | A `live_tip` dispatch re-anchor whose anchor owner then verified a chain with a different tip. |

**Exposure to the new class.** It needs a red head that leaves two items to re-dispatch, where the first one chains and the second dispatches during that chain's build (6.7 s and 10.1 s in this window). A red head frees both hosts at once, so the timing condition is the normal case.
- On 11002 code, a red head left two items to re-dispatch 3 times on dark-factory and once on reify. Only the specimen's first item chained.
- Over four weeks, 20% of dark-factory's 1,383 verifies chained; the mean verify was 38 min.
- The weekly rate needs gate 12424's week.

## 3. Architecture and code quality

Cited against `docs/code-quality.md`.

- **"Two places answer what a request is built on, with two liveness rules." Confirmed, and there are now three readers.**
  - The merger: `speculation_controller.py::SpeculationController._attachable_base` treats an owner as live while its result future is not done.
  - The dispatch policy: `remerge_base.py::choose_remerge_base` requires not dead, not vacated, verify alive and chain intact.
  - The third reader, new here: the look-ahead hold knows about the chain-build window; `entry_successor_base` does not.
  - Heuristics: 11 (SPOT) and 3 (the "chain pending" dimension is handled in one consumer only). Also heuristic 1: the function gives a confident, false answer during the build, and `reanchor_onto_dead_tip` names a tip that was live.
- **"The merger carries base state that goes stale." Confirmed.**
  - `spec_base`, `pending_spec_base` and `pending_predecessor` outlive a dequeue.
  - Task 11616 names two producers. The specimen adds a third. The merger's look-ahead had been held on 8452 since 21:33, with no dequeue for 58 min. It took 8452's replacement as its base, through `worker.py::SpeculativeMergeWorker._dispatch_deciding`, and D2's `_reanchor_merger_on` re-points to the same commit. So 6636 inherited the wrong lineage.
  - Heuristics 7 and 5.
- **"At most one mid-finalize is reported, not enforced; about 30 warnings per teardown." Confirmed, and it still fires on 11002 code.**
  - Pre-11002 dark-factory: episodes of 8 to 53 warnings per minute; 35 in 12 s at the 14:29Z gate teardown.
  - On 11002 code: 33 at reify's 20:19Z cascade, and 0 at three dark-factory cascades and one reify gate teardown.
  - The invariant's only home is the docstring of `worker.py::SpeculativeMergeWorker._finalizing_head_entry`, which says it is "NOT enforced elsewhere". That fails heuristic 10's "uniformly". The previous review-all's stream S6 (lifecycle as the operative state) is the structural cure.
- **"Would one base-choice rule remove the class?" Partly.**
  - It would remove 11616's producers.
  - It would not fix this specimen unless the rule can answer "pending".
  - It does not touch 10730, which is about ordering.
  - 11545 item 1 looks delivered by 11002's walk-back; gate 12424 checks that.
  - 8976 is narrowed: the cascade passes `main_sha=''` for dead-chained followers.
  - 7358's followers of a voided head now park and re-anchor at their own dispatch, so 11002 has probably delivered 7358 already. A lane scene should check that.
- **Other.**
  - `worker.py` is 15,951 lines (heuristic 14).
  - 11002's scenes assert `merge_deep.chain_cap=0` (`orchestrator/tests/test_merge_lane_stacked_dispatch.py`), while production runs 6, so no test re-anchored beside a chain being built.

## 4. Options and their ramifications

Every option touches files under the merge-lane ratchet (`orchestrator/tests/merge_lane_ratchet_baseline.json`); any growth needs `scripts/merge_lane_metrics.py --authorize-raise`.

| Option | Cost and risk | Tests and guards | Permits | Makes closable |
|---|---|---|---|---|
| (a) Leave it | About 1 verify per occurrence, at an unknown rate | none | none | none |
| (b) Keep a torn-down chain member buffered for its head | The cascade path already does this (the 3 links stayed reserved); only the gate path re-dequeues | needs 9404 item 2's seam | unchanged | part of 9404 |
| (c) No dequeue in the head's gate window | About 10 s of merger stall per gate; misses this specimen | a new scene | unchanged | 9404 item 1 |
| (d) Offer the parked gate's rebased commit | Detector must accept it; needs a path for a head that never dispatches | rebased-landing scenes | unchanged | 9404 item 1 |
| (e) Walk back after a dead newest build | Small; fixes the -86/-88 class only | `test_merge_speculation_controller.py` pins | unchanged | part of 11616 |
| (f) One policy at dequeue and dispatch | Largest; retires the merger's carried base | many merger pins | prefetch path must stay audit-clean | 11616, 11545(1) |
| (g) Fold into 11058 phase 2 | No code now | — | decided there | decided there |
| **(h) A "pending" answer that dispatch waits for** | Small. If the anchor's owner has a `chain_plan` but no chain, wait for the build (≈7-10 s, before any lease), then anchor on the tip. Closes the window by construction: the plan is reserved synchronously (task 7824). | A new `chain_cap>0` scene. `lookahead_hold` allows one waiter per id, so dispatch needs its own signal. | The item keeps its permit and nothing is re-merged early, so permits are unaffected. | none outright; it is step one of (f) |
| (i) Re-check the anchor at verify start | A second merge, and rule (e)'s bound widens; a later-starting build still slips through | 11002's test 6 | as now | none |
| (j) Correct the detector's kind label | Trivial | detector tests | none | folds into 9482 |

## 5. Recommendation

**Do (h) now as one small task, and fold (j) into 9482. Leave (b)-(f) for the post-capstone sitting or for 11058, as Leo ruled.** The evidence chain:
1. Leo deferred the source fix because, with 11002 in place, it "saves only a throw-away merge per occurrence".
2. That premise fails here. 11002's own rule picked the wrong anchor and its bound forbade a correction. 8452 lost a passed 75-min verify to a full re-verify that only the whole-tree gate required, and neither the detector nor the `merge_verify` row records the loss as such (§1).
3. The fault is one function's missing "pending" state, which the merger already waits on (§1, §3). So (h) reuses a mechanism already decided, takes no permit or lease, and moves toward one rule (SPOT) rather than adding a special case.
4. The exposure is real but unmeasured: 1 occurrence in 6.5 dark-factory hours, with 20% of verifies chaining (§2).

If Leo prefers to wait, add this class to gate 12424's brief at least. Its instrument records the class as `stacked`, so the week's figures would not count it.

## 6. Open questions for Leo

1. Should (h) be filed now, or wait for gate 12425's post-capstone sitting?
2. For (h): should dispatch wait in place (finalize stalls about 10 s) or re-park and retry on a "chain decided" signal?
3. Should "pending" also cover a head inside its gate-decision window? That would make (c) and 9404 item 1 the same mechanism.
4. Should 9482 rename or split `reanchor_onto_dead_tip`?
5. Should the merger's look-ahead and D2 re-point keep following a re-anchored replacement (the 6636 knock-on)? Under (h) the replacement's base would be correct, so this matters only if (h) is not done.

## Appendix

**A. Tasks read.** 12425; 11058 (pending, not ruled); 9482; 11002; 10851; 9404; 11545; 11616; 10730; 7358; 8976; 12424; 6698 (not fired, so there is no new review-all of `merge_lane`).

**B. Detector history.** `escalation_created` rows with `task_id='__merge_verify_base_divergence__'`:
- dark-factory: 26 `off_frozen_tip` (11-15 to 11-30), plus this one;
- reify: 10;
- solar-challenge-platform: 2.

**C. Method.** The race-shape counter is at `/tmp/claude-1000/race_shape.py`. Journal reads were bounded windows.
- Invariant warnings by `grep 'Invariant violation'`.
- Chain build times from `build_chain:` lines.
- Four-week cancel totals:
  - DF: cascade 266 (77.4 h), gate_reanchor 81 (16.5 h).
  - Reify: cascade 49 (13.8 h), gate_reanchor 24 (10.8 h).

**D. 8452 outcome, read at 23:49Z.** Rows from `runs.db`:
- 807936: 10102's chain verify passed (54.4 min, laptop, `chain_items: 4`).
- 807998, 808060, 808152, 808243: 10102, 12420, 11488 and 8420 landed.
- 808207: 8452 passed (75.0 min, local, `stacked`/`live_tip`).
- 808261: 8452's gate ordered a full re-verify of `42240b35b5`.
- 808265: 6636 was cancelled after 25 s (`gate_reanchor`).

After 22:45Z, so not counted in §2: 6636's cancel makes the dark-factory gate re-anchor count 1 on 11002 code, and this class caused it.
