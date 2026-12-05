# Cost-class baseline, 2026-12-05

- Command: `python scripts/cost_class_baseline.py --root /home/leo/src/dark-factory --tree /tmp/8404-main-tree-amend --date 2026-12-05 --json orchestrator/tests/cost_class_baseline.json --summary plans/quality-metrics/cost-class-baseline-2026-12-05.md`
- Measured tree at `5a5a6aa0b23b6eae7ab001d09fc614c7a2d0ae41`
- Evidence: `data/verify-logs/*/attempt-*.junit-*.xml.gz`, 2054 artefacts, 2027 runs, 2026-11-25T14:27:35Z .. 2026-12-05T15:01:24Z
- Unresolved records (junit cases naming no defined function, unreadable junit files): 92811; tests under no verify module: 0; tests classed by their module's marks alone: 72

A report, not a gate: the design note below says why. The committed numbers are orchestrator/tests/cost_class_baseline.json.

## Per module

| module | small tests | small s | medium tests | medium s | large tests | large s | host tests | host s | total tests | total s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| client-feed | 374 | 38.258 | 486 | 278.125 | 1 | 13.792 | 0 | 0.000 | 861 | 330.176 |
| cockpit | 356 | 13.129 | 160 | 65.188 | 4 | 7.771 | 0 | 0.000 | 520 | 86.088 |
| dashboard | 2682 | 330.243 | 1312 | 716.713 | 57 | 115.768 | 0 | 0.000 | 4051 | 1162.725 |
| escalation | 1692 | 195.056 | 936 | 336.608 | 0 | 0.000 | 0 | 0.000 | 2628 | 531.664 |
| fused-memory | 20367 | 3434.832 | 9382 | 3305.515 | 14 | 123.363 | 17 | 23.527 | 29780 | 6887.238 |
| orchestrator | 14668 | 3085.597 | 17890 | 12713.151 | 147 | 613.011 | 79 | 183.132 | 32784 | 16594.892 |
| sampler | 283 | 17.851 | 0 | 0.000 | 0 | 0.000 | 0 | 0.000 | 283 | 17.851 |
| scripts | 3352 | 218.631 | 5641 | 2898.866 | 2 | 1.013 | 8 | 24.737 | 9003 | 3143.247 |
| shared | 4486 | 41.464 | 2711 | 243.171 | 24 | 31.768 | 0 | 0.000 | 7221 | 316.402 |
| tests/repo_guards | 29 | 5.343 | 354 | 78.453 | 0 | 0.000 | 0 | 0.000 | 383 | 83.795 |
| tests/scripts | 823 | 21.794 | 2825 | 2008.776 | 46 | 147.323 | 0 | 0.000 | 3694 | 2177.894 |

## Per class, across modules

| class | tests | case s | share of case s | p50 s | p90 s |
| --- | --- | --- | --- | --- | --- |
| small | 49112 | 7402.197 | 23.6% | 0.026 | 0.310 |
| medium | 41697 | 22644.567 | 72.3% | 0.087 | 1.189 |
| large | 295 | 1053.810 | 3.4% | 2.200 | 7.620 |
| host | 104 | 231.397 | 0.7% | 1.536 | 4.686 |

## Suite-wide top 10 by per-pass case-seconds

| rank | test | module | class | case s | runs | total s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `tests/scripts/test_spawn_claude.py::test_live_claude_without_transcript_is_not_flagged_when_payload_is_not_the_launchers_descendant` | tests/scripts | medium | 199.189 | 284 | 58173.605 |
| 2 | `fused-memory/tests/test_write_triage_m3_levers_committed.py::TestTheCommittedLeverReport::test_each_lever_arm_reproduces` | fused-memory | small | 165.896 | 174 | 44071.257 |
| 3 | `fused-memory/tests/test_scripts_cli_boundary_wiring.py::test_an_unrecognized_flag_still_exits_two` | fused-memory | medium | 84.727 | 174 | 17020.795 |
| 4 | `fused-memory/tests/test_check_bare_magicmock_config.py::TestAllScannedTestDirsClean::test_every_scanned_tests_directory_exits_zero` | fused-memory | medium | 82.292 | 228 | 20114.619 |
| 5 | `dashboard/tests/test_payload_budget_sweep.py::test_request_is_within_its_budget` | dashboard | medium | 68.263 | 174 | 13973.035 |
| 6 | `orchestrator/tests/test_merge_queue_unchained_mark_restart.py::TestMarksSurviveARestart::test_marked_requests_dispatch_alone_after_a_restart_until_their_verdict` | orchestrator | medium | 57.873 | 186 | 12853.232 |
| 7 | `orchestrator/tests/test_session_registry.py::TestStdlibOnlySelfContainment::test_forbidden_import_is_rejected` | orchestrator | medium | 57.516 | 186 | 11711.577 |
| 8 | `orchestrator/tests/test_cost_class_lane_placement.py::test_off_gate_marks_run_on_exactly_one_lane_entry` | orchestrator | medium | 55.349 | 3 | 209.449 |
| 9 | `orchestrator/tests/test_archive_sole_locator_gate.py::test_durable_archive_path_is_the_sole_archive_locator` | orchestrator | medium | 53.964 | 249 | 14384.220 |
| 10 | `orchestrator/tests/test_code_default_hatch_guard.py::test_no_unhatched_code_default_assertions` | orchestrator | medium | 52.740 | 249 | 16237.521 |

## Design note

This is a committed REPORT, not a gate: what each test cost class costs per verify module, priced from the retained verify junit archive. Nothing reads it to refuse a landing. Leo's ruling of 2026-11-04 (the test-selection follow-up of the 2026-11-01 portfolio review, §7.2 enforcement item 3 and §9 option 4) adopted the cost-class taxonomy and its runtime raiser and DEFERRED refusal power, so a rise here blocks nothing.

HOW IT IS MEASURED: a test FUNCTION's per-run cost is the sum of its parametrized cases' junit seconds in that run. Its per-pass cost, case_seconds, is the median of that over the archived runs that timed it; total_s is the window-wide sum. It counts once, under the verify module owning its FILE (the longest directory holding an orchestrator.yaml that prefixes its path), however many gate legs ran it. Its class is the MAX of the cost marks the MEASURED tree declares on its module, its enclosing classes and itself, read statically at the commit evidence.measured_tree_sha names. An inherited method is not located in the class that runs it, wherever its base is defined, so it takes its module's class alone: neither its own decorators nor its class's marks are seen, and its class is a lower bound. evidence.module_class_fallback_tests counts the tests classed that way. A cell's case_seconds is the sum of its tests' per-pass costs, one full pass of that module x class; p50_s and p90_s are the median and inclusive 90th percentile of those per-test costs, and top lists the 10 costliest. A test the window never timed is absent. A junit case naming a function the measured tree does not define, and an archived junit file that cannot be read, each count once in evidence.unresolved_records; a test under no verify module counts in evidence.unattributed_tests.

THE SHAPE A RATCHET WOULD FREEZE: the ratchet block, {module: {class: case_seconds}}, written by the same renderer from the same cells as modules, never by hand. Every module carries all four classes, so a 0 -> N rise of large or host in a module is a changed value, not a new key.

HOW A RAISE WOULD BE AUTHORIZED, if refusal is ever ruled in: the merge-lane ratchet's convention, reused. A raise is recorded with --write-baseline <path> --authorize-raise <task-id> --reason "<why>", which writes ONE append-only file per authorization into a sibling raises directory, as orchestrator/tests/merge_lane_ratchet_raises/_README.json describes. None of it is built: there is no --authorize-raise flag and no check mode.

OPEN QUESTIONS such a ratchet needs ruled first. (1) scripts/merge_lane_ratchet.py ratchets integer counts, but case-seconds are noisy floats that move with host load and parallelism, so a refusal needs a tolerance, and choosing it is a decision. (2) large and host run off the gate since task 8398, so once this window rotates out their cells are priced only if the offline lane's junits, written under each pass's own directory, are read too.

Written by scripts/cost_class_baseline.py (docs/test-cost-classes.md, "Measuring what each class costs"): regenerate it, never hand-edit it.

## Caveats

- Function granularity: a parametrized function's cases fold into one per-run sum, so a cell counts functions, not junit cases.
