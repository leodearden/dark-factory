# Capability manifest: rotating merge-test schedule

PRD: `plans/rotating-merge-test-schedule-prd.md`. Sidecar twin: `plans/rotating-merge-test-schedule-prd.capability-manifest.yaml` (every `task_id: null` until `commit_planning` stamps it; signal leaf C2, the integration gate).

Date: 2026-12-02. As of main `c950ce4abd`.

Every `grep:` pointer was resolved against `main` as written (path present, dotted name defined at module level or as `Class.method`). Rows that say `built here` are checked by their `delivered_check` instead; each such grep was measured to match nothing on main today, so it gates the leaf that builds it. Rows binding `producer:... upstream` carry no check of their own: the upstream task check gates it. The leaves list is the PRD labels only; the lead-added live gates, `R_A` and `P` are not blocks. Producer extents of the out-of-batch tasks were read from their task text on 2026-12-02; two were short as filed (A3 on 12332, B1 on 11050) and were resolved at decompose: A3 derives per-file seconds from 12332's per-test rows, B1 adds a public single-tree wrapper if 11050 lands without one, and pointer notes on both tasks record the need. No binding is FAIL.

## A1. The value model, the planner and the store

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| schedule-inputs-on-main | `grep:orchestrator/src/orchestrator/verify_plan.py::_is_collectable_test_file` `grep:shared/src/shared/whole_tree_guard_family.py::is_whole_tree_guard_module` `grep:orchestrator/src/orchestrator/merge_lane/tested_tree.py::TestedTree` `grep:orchestrator/src/orchestrator/flake_ledger.py::read_occurrences` the enumeration predicate, the guard predicate, the tree root and members and the flake ledger red rows the snapshot reads all exist on main | PASS | none (binding only) |
| model-and-planner | built here — orchestrator/src/orchestrator/merge_test_schedule/model.py (FileClass, value, fit_model) and orchestrator/src/orchestrator/merge_test_schedule/plan.py plan_selection, the pure model and planner of sections 6.1 and 6.2 | PASS | grep `def plan_selection` present, `orchestrator/src/orchestrator/merge_test_schedule/plan.py` |
| schedule-store | built here — orchestrator/src/orchestrator/merge_test_schedule/state.py, the SQLite store merge_test_schedule.db with file_coverage and the other section 6.3 tables, written only through that module | PASS | grep `file_coverage` present, `orchestrator/src/orchestrator/merge_test_schedule/state.py` |
| config-block-mode-off-log | built here — orchestrator/src/orchestrator/config.py OrchestratorConfig field merge_test_schedule with mode off or log (no on until C1) and the section 6.11 keys | PASS | grep `merge_test_schedule[[:space:]]*:` present, `orchestrator/src/orchestrator/config.py` |
| plan-cli | built here — the orchestrator merge-test-schedule plan --tip command, printing a selection from the live store | PASS | grep `merge-test-schedule` present, `orchestrator/src/orchestrator/` |

## A2. Record at the gate: dispatch, remote report, coverage, moves, schedule block, would-leaks

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| planner-and-store-upstream | producer:A1 upstream — plan_selection, ScheduleSnapshot, read_snapshot and the store tables that A2 reads and writes through | PASS | none (binding only) |
| dispatch-path-sites | `grep:orchestrator/src/orchestrator/merge_lane/post_merge_verify.py::run_post_merge_verify` `grep:orchestrator/src/orchestrator/merge_lane/post_merge_verify.py::_PostMergeVerify._local_runner` `grep:orchestrator/src/orchestrator/verify_runner.py::LocalRunner.run_merge_verify` one selection is computed per dispatch in the wrapper and handed to the local runner through the constructor that already builds it; the runner reads constructor inputs and live config, not the spec | PASS | none (binding only) |
| wire-row-and-status-sites | `grep:orchestrator/src/orchestrator/verify_runner.py::MergeVerifySpec` `grep:orchestrator/src/orchestrator/verify_runner.py::run_merge_verify_on_worktree` `grep:orchestrator/src/orchestrator/verify_runner.py::VerifyRunnerPool.dispatch` `grep:orchestrator/src/orchestrator/harness.py::Harness.get_merge_halt_status` `grep:orchestrator/src/orchestrator/verify.py::VerifyResult.failing_test_ids_by_module` the spec a remote re-plans from, the remote entry that rebuilds the local runner, the dispatch that emits the merge_verify row, the status call, and the per-module failing ids that coverage credits from | PASS | none (binding only) |
| record-verdict-and-move | built here — orchestrator/src/orchestrator/merge_test_schedule/record.py record_verdict (coverage by the 6.3 table) and record_move (main_move row, bound check, breach), plus would-leak rows | PASS | grep `test_selection` present, `orchestrator/src/orchestrator/verify_runner.py` |
| wire-selection-and-remote-report | built here — WireSelection with encode and decode, MergeVerifySpec.test_selection and VerifyResult.schedule_report: the remote decodes and reports, excluding nothing under log | PASS | grep `class WireSelection` present, `orchestrator/src/orchestrator/` |
| bound-breach-event | built here — orchestrator/src/orchestrator/event_store.py EventType member merge_schedule_bound_breach, emitted by the bound check | PASS | grep `merge_schedule_bound_breach` present, `orchestrator/src/orchestrator/event_store.py` |

## A3. The daily fit service

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| fit-model-and-plan-cli-upstream | producer:A1 upstream — fit_model, ModelFit and the plan CLI that A3 extends to show the fit; reached through A2 | PASS | none (binding only) |
| per-file-run-seconds-and-executions | producer:task-12332 upstream — per-test outcome store; A3 derives per-file seconds per run from the per-test-id summed seconds and executions over a date range (query 1 of task 12332), grouped by the test file stored beside each id; a 2026-12-02 pointer note on task 12332 records the need | PASS | none (binding only) |
| fit-inputs-from-this-prds-rows | producer:A2 upstream — would_leak rows, main_move rows and class exposure that the fit reads; the flake gate rows come from `grep:orchestrator/src/orchestrator/flake_ledger.py::read_occurrences` and `grep:orchestrator/src/orchestrator/flake_ledger.py::FlakeVerdict` | PASS | none (binding only) |
| background-service-seam | `grep:orchestrator/src/orchestrator/harness.py::Harness._build_lifecycle_registry` `grep:orchestrator/src/orchestrator/background_service.py::BackgroundService` the registry that registers each BackgroundService, where the fit service is added to run off the loop thread | PASS | none (binding only) |
| daily-fit-service | built here — a background service calling fit_model once a day and writing one model_fit row | PASS | manual: the PRD fixes no module or service name, and a grep on fit_model or model_fit already matches A1 own model and store, so it would gate nothing. A reviewer confirms the service is registered in the lifecycle registry and that a model_fit row appears in production after the deploy. |

Note: The check on the service is manual: A1 already defines fit_model and the model_fit table, so a mechanical grep would be vacuous.

## A4. The plan kind, the --ignore rendering and the subset replay

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| selection-upstream | producer:A2 upstream — MergeTestSelection computed per dispatch and handed to the planner (the type is A1, reached through A2) | PASS | none (binding only) |
| plan-and-pytest-command-substrate | `grep:orchestrator/src/orchestrator/verify_plan.py::derive_verify_plan` `grep:orchestrator/src/orchestrator/verify_plan.py::_derive_full_suite_runs` `grep:orchestrator/src/orchestrator/verify_plan.py::PlannedRun` `grep:orchestrator/src/orchestrator/verify_plan.py::ScopeKind` `grep:orchestrator/src/orchestrator/verify.py::_executed_module_configs_from_plan` `grep:orchestrator/src/orchestrator/verify_cmd.py::_PYTEST_VALUE_FLAGS` `grep:orchestrator/src/orchestrator/verify_cmd.py::_EMITTED_VALUE_FLAGS` `grep:orchestrator/src/orchestrator/verify_cmd.py::_append_value_flag` a full-breadth merge plan is one whole-suite run per module on the module own command; --ignore is parsed as a value flag and is not yet emitted | PASS | none (binding only) |
| offline-lane-red-path | `grep:orchestrator/src/orchestrator/offline_lane_pass.py::run_pass` `grep:dark-factory-orchestrator.yaml` the lane pass that handles a red command (a test failing only in the replay reaches it) and the project yaml whose git.offline_lane_commands holds the verify-cache-audit command the replay imitates | PASS | none (binding only) |
| scheduled-plan-kind | built here — ScopeKind.SCHEDULED and PlannedRun.excluded_targets, and derive_verify_plan(selection=) | PASS | grep `SCHEDULED` present, `orchestrator/src/orchestrator/verify_plan.py` |
| ignore-rendering | built here — orchestrator/src/orchestrator/verify_cmd.py with_ignored, appending one --ignore pair per excluded path | PASS | grep `def with_ignored` present, `orchestrator/src/orchestrator/verify_cmd.py` |
| subset-replay-command | built here — orchestrator/src/orchestrator/merge_test_schedule/replay.py and the merge-schedule-replay offline-lane command (runs only in log mode, writes no coverage) | PASS | grep `merge-schedule-replay` present, `orchestrator/src/orchestrator/merge_test_schedule/replay.py` |

Note: The offline-lane registration of the replay command is A6, downstream. A4 signal must be observed by running the command directly (fixtures), not through the lane in production.

## A5. The readout script, including --live-check

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| reads-a2-rows | producer:A2 upstream — merge_verify schedule block, file_coverage, main_move and would_leak rows that the readout sections print | PASS | none (binding only) |
| reads-a3-fit | producer:A3 upstream — the model_fit row, per-class hazards with their catch counts and the timed-file count | PASS | none (binding only) |
| reads-a4-replay-records | producer:A4 upstream — replay records with test-leg wall time beside an audit pass | PASS | none (binding only) |
| open-debt-reader | `grep:orchestrator/src/orchestrator/flake_ledger.py::read_open_debt` D14 second list names each flaky file open de-flake task from the flake ledger, or no owner | PASS | none (binding only) |
| readout-script | built here — scripts/merge_test_schedule_readout.py, printing every section or the phrase no producer has written here | PASS | grep `no producer has written here` present, `scripts/merge_test_schedule_readout.py` |
| live-check-mode | built here — the --live-check mode of the readout: exit 0 only when merge_verify rows carry the schedule block, file_coverage was written by real verdicts and a remote ScheduleReport shows a matching digest | PASS | grep `live[-_]check` present, `scripts/merge_test_schedule_readout.py` |

## A6. Switch record-only on for dark_factory

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| mode-key-exists | producer:A1 upstream — the merge_test_schedule.mode key (off or log) that the yaml sets to log | PASS | none (binding only) |
| replay-command-exists | producer:A4 upstream — the merge-schedule-replay command that the yaml registers; it lives in `grep:dark-factory-orchestrator.yaml` under git.offline_lane_commands beside verify-cache-audit | PASS | none (binding only) |
| readout-exists | producer:A5 upstream — the readout script that makes the first dated readout under plans/rotating-merge-test-schedule-prd.measurements/ | PASS | none (binding only) |
| schedule-block-in-project-yaml | built here — dark-factory-orchestrator.yaml top-level merge_test_schedule block with mode: log | PASS | grep `^merge_test_schedule:` present, `dark-factory-orchestrator.yaml` |
| replay-command-registered | built here — dark-factory-orchestrator.yaml git.offline_lane_commands entry named merge-schedule-replay | PASS | grep `name: merge-schedule-replay` present, `dark-factory-orchestrator.yaml` |

Note: The check on the block header cannot see the value log: a same-line grep cannot tie mode to its block, and merge_known_red.mode: log (B2) would satisfy a mode-only pattern.

## B1. The known-red book, the control run and mode log

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| check-vocabulary | producer:task-11049 upstream — Check, CheckKind and the verdict facts in shared/src/shared/merge_evidence.py; B1 adds only the test file path beside a Check (FileCheck) | PASS | none (binding only) |
| single-tree-run | producer:task-11050 upstream — run_control is the single-tree run (TreeRun, CheckStatus) applied to one commit; a 2026-12-02 pointer note on task 11050 asks for it as a public function, and B1 adds the smallest public wrapper in merge_lane/culprit_scan.py if 11050 lands without one (stated in the B1 task text) | PASS | none (binding only) |
| red-path-and-status-sites | `grep:orchestrator/src/orchestrator/merge_lane/verify_failure_outcome.py::red_verify_outcome` `grep:orchestrator/src/orchestrator/merge_lane/tested_tree.py::TestedTree` `grep:orchestrator/src/orchestrator/harness.py::Harness.get_merge_halt_status` `grep:orchestrator/src/orchestrator/event_store.py::EventType` the red-verify site where log mode starts a detached control (the root comes from TestedTree.root_commit), the status call that gains known_red, and the event vocabulary | PASS | none (binding only) |
| known-red-book | built here — orchestrator/src/orchestrator/merge_lane/known_red.py KnownRedBook with the main_known_red and main_known_red_release tables, the storm guard and the release count | PASS | grep `class KnownRedBook` present, `orchestrator/src/orchestrator/merge_lane/known_red.py` |
| control-run | built here — orchestrator/src/orchestrator/merge_lane/root_control.py run_control and FileCheck, writing one control_run row per control | PASS | grep `def run_control` present, `orchestrator/src/orchestrator/merge_lane/root_control.py` |
| operator-surface | built here — the orchestrator known-red list and clear commands | PASS | grep `group\([^)]*known-red` present, `orchestrator/src/orchestrator/` |
| end-to-end-check-script | built here — scripts/known_red_end_to_end_check.py, read-only on runs.db: exit 0 when a main_known_red event records a cleared transition with reason PASSED_AT_LANDING | PASS | grep `PASSED_AT_LANDING` present, `scripts/known_red_end_to_end_check.py` |

Note: Seven capabilities: B1 also delivers the predicate script that gate P runs. RedVerifyContext fields are split: B1 adds root_commit and book (its log-mode control needs the root), B3 adds stale_files and member_task_ids.

## B2. Switch control recording on for dark_factory

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| mode-key-and-control-exist | producer:B1 upstream — the merge_known_red.mode key (off, log or on), the detached control in log mode and the control_run rows it writes | PASS | none (binding only) |
| known-red-block-in-project-yaml | built here — dark-factory-orchestrator.yaml top-level merge_known_red block with mode: log | PASS | grep `^merge_known_red:` present, `dark-factory-orchestrator.yaml` |

Note: The check on the block header cannot see the value log: see the A6 note.

## B3. The red path, the release, the cover and the pass over

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| book-control-and-coverage-upstream | producer:B1 upstream — KnownRedBook, FileCheck and run_control; producer:A2 upstream — file_coverage and last_green_main_commit (stale files at the root), effective_mode (A1 module state.py) | PASS | none (binding only) |
| lane-release-sites | `grep:orchestrator/src/orchestrator/merge_lane/verify_failure_outcome.py::red_verify_outcome` `grep:orchestrator/src/orchestrator/merge_lane/verify_failure_outcome.py::RedVerifyContext` `grep:orchestrator/src/orchestrator/merge_lane/inflight_verify.py::InflightVerifyRun._take_verdict` `grep:orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker._finalize_inflight` `grep:orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker._requeue_request` `grep:orchestrator/src/orchestrator/merge_lane/types.py::InflightStatus` the red-outcome arm, the verdict-to-result step, the finalize that requeues and the status enum that already has REQUEUED | PASS | none (binding only) |
| runner-and-verdict-sites | `grep:orchestrator/src/orchestrator/verify_runner.py::LocalRunner.run_merge_verify` `grep:orchestrator/src/orchestrator/verify.py::apply_merge_flake_suppression` `grep:orchestrator/src/orchestrator/verify.py::VerifyResult.is_whole_tree_evidence` `grep:orchestrator/src/orchestrator/verify.py::_shows_xdist_worker_death` `grep:orchestrator/src/orchestrator/merge_lane/post_merge_verify.py::_PostMergeVerify._withheld_partial_pass` `grep:orchestrator/src/orchestrator/merge_lane/post_merge_verify.py::_PostMergeVerify._seed_main_baseline` subtraction goes before the flake gate in the local runner; worker-death recognition, the whole-tree-evidence test, the withholding rule and the baseline seeding are the existing sites the new breadth and pass-over rules edit | PASS | none (binding only) |
| red-main-ruling | producer:task-10577 upstream — decision task; this leaf is written to the L2 recommendation (re-scope: record, one fix task, no hold) | PASS | none (binding only) |
| main-red-release-status | built here — InflightStatus.MAIN_RED_RELEASE beside REQUEUED, and the MainRedRelease return of red_verify_outcome | PASS | grep `MAIN_RED_RELEASE` present, `orchestrator/src/orchestrator/merge_lane/types.py` |
| cover-subtraction | built here — verify_known_red.py subtraction, VerifyResult.over_known_red and breadth, MergeVerifySpec.known_red | PASS | grep `over_known_red` present, `orchestrator/src/orchestrator/verify.py` |

## B4. The causing landing, the leak rows and the audit hook

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| book-control-and-state-upstream | producer:B1 upstream — KnownRedBook and run_control for the searches; producer:B3 upstream — the arm and the red path in the same files; producer:A1 upstream — state.py left_out_at (reached through A2) | PASS | none (binding only) |
| offline-lane-and-fix-owner-sites | `grep:orchestrator/src/orchestrator/offline_lane_pass.py::lane_pass_outcome_hooks` `grep:orchestrator/src/orchestrator/offline_lane_filing.py::covering_lane_task` `grep:orchestrator/src/orchestrator/offline_lane_episode_state.py::Episode` `grep:orchestrator/src/orchestrator/main_health_fix_owner.py::MainFixTaskFiler` the hook seam the audit hook joins, the covering-task lookup that accepts an owner of a book entry, the per-test first-red and last-green heads, and the one fix-task owner path | PASS | none (binding only) |
| red-main-ruling | producer:task-10577 upstream — decision task; written to the L2 recommendation | PASS | none (binding only) |
| leak-classes | built here — orchestrator/src/orchestrator/merge_test_schedule/leaks.py LeakClass, the single home of the leak classes and rows | PASS | grep `class LeakClass` present, `orchestrator/src/orchestrator/merge_test_schedule/leaks.py` |
| causing-landing-search | built here — orchestrator/src/orchestrator/merge_lane/causing_landing.py find_causing_landing and the pure classify | PASS | grep `def find_causing_landing` present, `orchestrator/src/orchestrator/merge_lane/causing_landing.py` |
| audit-hook | built here — orchestrator/src/orchestrator/merge_lane/known_red_audit_hook.py, added to lane_pass_outcome_hooks in offline_lane_pass.py | PASS | grep `known_red_audit_hook` present, `orchestrator/src/orchestrator/offline_lane_pass.py` |

## B5. Batching amendments: 6.12 rows 1 to 3

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| scan-verdict-and-probe-site | producer:task-11052 upstream — the scan in the lane: ScanVerdict.main_failed acted on in InflightVerifyRun._take_verdict, and the deferred main-health probe it spawns when the root fails (the code B5 replaces with an arm) | PASS | none (binding only) |
| released-twice-and-batch-state | producer:task-11052 upstream — BatchState.apply_scan counts a release and sends the second one alone; producer:task-11051 upstream — BatchState and the alone red set | PASS | none (binding only) |
| lane-evidence-readout | producer:task-11056 upstream — scripts/merge_evidence_readout.py, which row 3 extends to show passes over a known red, releases, leaks by class and landed requests later named as a cause | PASS | none (binding only) |
| book-and-red-path-upstream | producer:B3 upstream — red_verify_outcome arm and the cover; producer:B1 upstream — KnownRedBook.arm and ArmSource | PASS | none (binding only) |
| scan-arms-the-book | built here — a scanned red batch whose root fails arms the book with ArmSource.SCAN and spawns no probe | PASS | grep `ArmSource\.SCAN` present, `orchestrator/src/orchestrator/merge_lane/` |

## B6. Switch the known-red path on for dark_factory

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| mode-on-and-red-path-upstream | producer:B3 upstream — merge_known_red.mode on: the red path, the cover, the release and the re-read; producer:B1 upstream — the mode key and the book | PASS | none (binding only) |
| search-and-audit-hook-upstream | producer:B4 upstream — the causing-landing search, leak rows and the audit hook that the on path relies on | PASS | none (binding only) |
| control-rows-readable | producer:B1 upstream — control_run events in runs.db carry the control seconds and whether it ended over budget, from which the median and the share over budget are computed; they exist only after B2 is live (producer:B2 upstream, through G_B2) | PASS | none (binding only) |
| red-main-ruling | producer:task-10577 upstream — decision task; written to the L2 recommendation | PASS | none (binding only) |
| mode-on-in-project-yaml | built here — dark-factory-orchestrator.yaml merge_known_red.mode: on | PASS | grep `^  mode: on` present, `dark-factory-orchestrator.yaml` |

Note: The A5 readout script is not upstream of B6; the readout of B2 control_run rows is computed from the control_run events directly.

## C0. Leo's turn-on decision

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| fresh-readout | producer:A5 upstream — the readout script that C0 brings fresh and sets against the section 3.1 pass marks (through the lead-added gates R_A and G_A6, A6 and A5) | PASS | none (binding only) |
| phase-b-handled-a-real-red-main | producer:B6 upstream — the known-red path on, and the predicate gate P that is done when runs.db holds a main_known_red cleared event with reason PASSED_AT_LANDING | PASS | none (binding only) |
| leo-rules-l1-l3-l4-l5-l6 | built here — the ruling on L1, L3, L4, L5 and L6 is Leo own, a recorded decision | PASS | manual: A human decision, not a tree property: the ruling is recorded on the C0 decision task with the readout it ruled on, and the settings it chose (bound, leak price, accepted rate, guard rule) are the values C1 and the config leaves use. |

## C1. Leave files out at the gate: on joins the enum, remote excludes, S9, must_run, stop rule

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| schedule-and-book-machinery-upstream | producer:C0 upstream — the ruling; producer:A1 upstream — mode enum and config; producer:A2 upstream — wire selection, remote decode, coverage; producer:A4 upstream — SCHEDULED plan and with_ignored; producer:B1 upstream — the book; producer:B3 upstream — the cover and breadth; producer:B4 upstream — leak classes and rows; producer:B6 upstream — the known-red path on | PASS | none (binding only) |
| batching-prd-upstream | producer:task-11049 upstream — FailingChecks.complete and VerdictFacts (breadth, over_known_red); producer:task-11051 upstream — BatchState alone with its red set (must_run, full_breadth); producer:task-11052 upstream — the cleared rule | PASS | none (binding only) |
| cache-decision-site | `grep:orchestrator/src/orchestrator/verify_cache/replay.py::_module_decisions` `grep:orchestrator/src/orchestrator/verify_cache/policy.py::decide` the site that passes never_cache into the decision; S9 makes a merge-role pytest unit a miss with reason scheduled while the effective mode is on | PASS | none (binding only) |
| on-mode-and-load-time-condition | built here — on joins the schedule mode enum; config load refuses on unless merge_known_red.mode is on and merge_known_red.search is true; the remote excludes only when the selection it is sent says on | PASS | manual: The enum and the load-time condition live in files the PRD does not fix (A1 places the config), and a grep on an enum member would match merge_known_red own mode enum. Executable evidence is the C2 drill; a reviewer confirms the load-time refusal by a config test. |
| stop-rule-wiring | built here — the stop rule wired to mode_state, a merge_schedule_trip event and the self re-arm | PASS | grep `merge_schedule_trip` present, `orchestrator/src/orchestrator/event_store.py` |
| doc-deltas | built here — dated deltas on docs/task-role-pytest-floor.md, plans/verify-result-cache-prd.md, the merge_verify_breadth comment in orchestrator/src/orchestrator/defaults.yaml and OPERATIONS.md, each citing this PRD | PASS | grep `rotating-merge-test-schedule` present, `docs/task-role-pytest-floor.md` |

## C2. The integration gate: the boundary table end to end on a fixture repository

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| on-mode-stack-upstream | producer:C1 upstream — on mode, remote exclusion, S9, must_run, stop rule; everything below C1 is in its closure (A1 to A6, B1 to B6, tasks 11049, 11051, 11052) | PASS | none (binding only) |
| drill-seams-on-main | `grep:orchestrator/src/orchestrator/merge_lane/post_merge_verify.py::run_post_merge_verify` `grep:orchestrator/src/orchestrator/verify_runner.py::run_merge_verify_on_worktree` `grep:orchestrator/src/orchestrator/harness.py::Harness.get_merge_halt_status` `grep:orchestrator/src/orchestrator/git_ops.py::GitOps.ephemeral_worktree` `grep:orchestrator/tests/_merge_lane_fakes.py::make_lane` the gate entry, the remote entry for the digest mismatch drill, the status surface, real worktrees for the fixture repository and the lane scene whose fakes answer by tree | PASS | none (binding only) |
| planted-defect-drill | built here — the boundary table as a regression and the planted-defect drill: left out, found by a later verify, attributed by the control, passed over, named by the search, cleared by the fix; the digest mismatch; a restart in the middle; the rate trip and re-arm | PASS | manual: The test file name and the drill helpers are not fixed by the PRD. A reviewer confirms the suite runs scenarios the on half of 11, 12, 15, 16, 38, 39 and 42 against a real git fixture repository, not against faked verdicts for the planted defect. |

## C3. Switch the schedule on for dark_factory

| Capability | Evidence | Verdict | Delivered check |
|---|---|---|---|
| on-mode-accepted-upstream | producer:C1 upstream — on is a value of merge_test_schedule.mode and the load-time condition is enforced; producer:C2 upstream — the drill passed | PASS | none (binding only) |
| known-red-on-and-search-upstream | producer:B6 upstream — merge_known_red.mode is on, and merge_known_red.search is true by default, so the load check passes | PASS | none (binding only) |
| mode-on-in-project-yaml | built here — dark-factory-orchestrator.yaml merge_test_schedule.mode: on | PASS | manual: A same-line grep cannot tell merge_test_schedule.mode from merge_known_red.mode: the pattern for mode: on is already satisfied once B6 has landed, so a grep would gate nothing. A reviewer confirms the value in the yaml; the live signal is merge_verify rows with breadth SUBSET after the deploy. |
