# Cost-class baseline, 2026-12-05

- Command: `python scripts/cost_class_baseline.py --root /home/leo/src/dark-factory --tree /home/leo/src/dark-factory/.worktrees/8404 --date 2026-12-05`
- Evidence: `data/verify-logs/*/attempt-*.junit-*.xml.gz`, 2049 artefacts, 2032 runs, 2026-11-25T14:27:35Z .. 2026-12-05T13:43:55Z
- Unresolved testcases: 93328; tests under no verify module: 0

This is a report. Nothing reads it to refuse a landing: Leo's ruling of 2026-11-04 on the test-selection follow-up of the 2026-11-01 portfolio review (§7.2 enforcement item 3, §9 option 4) adopted the cost-class taxonomy and its raiser and deferred refusal power. The committed numbers are orchestrator/tests/cost_class_baseline.json.

## Per module

| module | small tests | small s | medium tests | medium s | large tests | large s | host tests | host s | total tests | total s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| client-feed | 374 | 38.147 | 486 | 277.358 | 1 | 13.998 | 0 | 0.000 | 861 | 329.503 |
| cockpit | 356 | 13.131 | 160 | 65.286 | 4 | 7.752 | 0 | 0.000 | 520 | 86.169 |
| dashboard | 2682 | 330.296 | 1312 | 716.502 | 57 | 115.674 | 0 | 0.000 | 4051 | 1162.471 |
| escalation | 1692 | 195.249 | 936 | 336.462 | 0 | 0.000 | 0 | 0.000 | 2628 | 531.710 |
| fused-memory | 20367 | 3440.956 | 9382 | 3306.396 | 14 | 123.047 | 17 | 23.524 | 29780 | 6893.923 |
| orchestrator | 14665 | 3053.982 | 17890 | 12688.186 | 147 | 612.967 | 79 | 183.132 | 32781 | 16538.268 |
| sampler | 283 | 17.797 | 0 | 0.000 | 0 | 0.000 | 0 | 0.000 | 283 | 17.797 |
| scripts | 3352 | 216.379 | 5641 | 2886.711 | 2 | 1.013 | 8 | 24.737 | 9003 | 3128.840 |
| shared | 4486 | 41.464 | 2711 | 243.171 | 24 | 31.768 | 0 | 0.000 | 7221 | 316.402 |
| tests/repo_guards | 29 | 5.343 | 354 | 78.453 | 0 | 0.000 | 0 | 0.000 | 383 | 83.795 |
| tests/scripts | 822 | 24.003 | 2824 | 2003.893 | 46 | 147.323 | 0 | 0.000 | 3692 | 2175.220 |

## Per class, across modules

| class | tests | case s | share of case s | p50 s | p90 s |
| --- | --- | --- | --- | --- | --- |
| small | 49108 | 7376.744 | 23.6% | 0.026 | 0.309 |
| medium | 41696 | 22602.417 | 72.3% | 0.087 | 1.185 |
| large | 295 | 1053.543 | 3.4% | 2.200 | 7.614 |
| host | 104 | 231.393 | 0.7% | 1.536 | 4.686 |

## Suite-wide top 10 by per-pass case-seconds

| rank | test | module | class | case s | runs | total s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `tests/scripts/test_spawn_claude.py::test_live_claude_without_transcript_is_not_flagged_when_payload_is_not_the_launchers_descendant` | tests/scripts | medium | 199.104 | 283 | 57851.766 |
| 2 | `fused-memory/tests/test_write_triage_m3_levers_committed.py::TestTheCommittedLeverReport::test_each_lever_arm_reproduces` | fused-memory | small | 167.591 | 176 | 45125.988 |
| 3 | `orchestrator/tests/test_cost_class_lane_placement.py::test_off_gate_marks_run_on_exactly_one_lane_entry` | orchestrator | medium | 97.395 | 2 | 194.790 |
| 4 | `fused-memory/tests/test_scripts_cli_boundary_wiring.py::test_an_unrecognized_flag_still_exits_two` | fused-memory | medium | 84.727 | 176 | 17193.654 |
| 5 | `fused-memory/tests/test_check_bare_magicmock_config.py::TestAllScannedTestDirsClean::test_every_scanned_tests_directory_exits_zero` | fused-memory | medium | 82.923 | 230 | 20303.792 |
| 6 | `dashboard/tests/test_payload_budget_sweep.py::test_request_is_within_its_budget` | dashboard | medium | 68.263 | 176 | 14143.773 |
| 7 | `orchestrator/tests/test_session_registry.py::TestStdlibOnlySelfContainment::test_forbidden_import_is_rejected` | orchestrator | medium | 57.467 | 185 | 11517.718 |
| 8 | `orchestrator/tests/test_merge_queue_unchained_mark_restart.py::TestMarksSurviveARestart::test_marked_requests_dispatch_alone_after_a_restart_until_their_verdict` | orchestrator | medium | 57.293 | 185 | 12710.290 |
| 9 | `orchestrator/tests/test_archive_sole_locator_gate.py::test_durable_archive_path_is_the_sole_archive_locator` | orchestrator | medium | 53.924 | 248 | 14318.327 |
| 10 | `orchestrator/tests/test_code_default_hatch_guard.py::test_no_unhatched_code_default_assertions` | orchestrator | medium | 52.240 | 248 | 16141.493 |

## Design note

This is a committed REPORT, not a gate: what each test cost class costs per verify module, priced from the retained verify junit archive. Nothing reads it to refuse a landing. Leo's ruling of 2026-11-04 (the test-selection follow-up of the 2026-11-01 portfolio review, §7.2 enforcement item 3 and §9 option 4) adopted the cost-class taxonomy and its runtime raiser and DEFERRED refusal power, so a rise here blocks nothing.

HOW IT IS MEASURED: a test FUNCTION's per-run cost is the sum of its parametrized cases' junit seconds in that run. Its per-pass cost, case_seconds, is the median of that over the archived runs that timed it; total_s is the window-wide sum. It counts once, under the verify module owning its FILE (the longest directory holding an orchestrator.yaml that prefixes its path), however many gate legs ran it. Its class is the MAX of the cost marks the MEASURED tree declares on its module, its enclosing classes and itself, read statically. A decorator on a method inherited from another file is not seen, so that class is a lower bound. A cell's case_seconds is the sum of its tests' per-pass costs, one full pass of that module x class; p50_s and p90_s are the median and inclusive 90th percentile of those per-test costs, and top lists the 10 costliest. A test the window never timed is absent. A junit case naming a function the measured tree does not define counts in evidence.unresolved_testcases, and a test under no verify module in evidence.unattributed_tests.

THE SHAPE A RATCHET WOULD FREEZE: the ratchet block, {module: {class: case_seconds}}, written by the same renderer from the same cells as modules, never by hand. Every module carries all four classes, so a 0 -> N rise of large or host in a module is a changed value, not a new key.

HOW A RAISE WOULD BE AUTHORIZED, if refusal is ever ruled in: the merge-lane ratchet's convention, reused. A raise is recorded with --write-baseline <path> --authorize-raise <task-id> --reason "<why>", which writes ONE append-only file per authorization into a sibling raises directory, as orchestrator/tests/merge_lane_ratchet_raises/_README.json describes. None of it is built: there is no --authorize-raise flag and no check mode.

OPEN QUESTIONS such a ratchet needs ruled first. (1) scripts/merge_lane_ratchet.py ratchets integer counts, but case-seconds are noisy floats that move with host load and parallelism, so a refusal needs a tolerance, and choosing it is a decision. (2) large and host run off the gate since task 8398, so once this window rotates out their cells are priced only if the offline lane's junits, written under each pass's own directory, are read too.

Written by scripts/cost_class_baseline.py (docs/test-cost-classes.md, "Measuring what each class costs"): regenerate it, never hand-edit it.

## Caveats

- A test the window never timed is absent: it costs nothing here, whatever it costs when it runs.
- Large and host rows thin out as the archive rotates: those classes run off the gate since task 8398, and the offline lane writes their junit under each pass's own directory, which this reader does not read.
- Function granularity: a parametrized function's cases fold into one per-run sum, so a cell counts functions, not junit cases.
