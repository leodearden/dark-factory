# Capability manifest: declared links, overtaken claims and task recall routes (fused recall, plan 2)

**PRD:** `plans/fused-recall-relations-and-routes-prd.md` · **Sidecar:** `plans/fused-recall-relations-and-routes-prd.capability-manifest.yaml`
**Code anchors** verified against main `f7cf796a39` (2026-12-02). Cited by symbol.

Each task's signal (and, for an intermediate, its own check) is bound to the capabilities it asserts. Each `grep:`
pointer was resolved against main itself: the path with `git cat-file -e main:<path>`, the name by parsing
`main:<path>` for a module-level or class-level definition. Each built-here check was run against main with
`git grep -E` (or `git cat-file -e` for a path check) and with the polarity linter
(`shared/src/shared/delivered_check_polarity.py::lint_delivered_checks`), given each label's PRD file list. All are
in the not-yet-delivered state today and the linter reports no findings. The four removal checks of η and the one
of α match only inside their own task's files.

**One binding failed at first and was resolved in the PRD before filing.** The first draft of C7 made the
calibration record a row in `data/reconciliation/overtaken_claims.db`. `data/` is untracked, so λ, which delivers by
merge, could not write it and nothing else did. C7 now makes the record an entry in a tracked file,
`fused-memory/calibration/overtaken_claims_calibration.json`, which the sweep reads and λ commits beside the
config switch. No binding fails now.

**Producers outside this batch.** Task 10085 (plan 1's η, the write echo, in progress on 2026-12-02) is bound as
`producer:task-10085 upstream` in prose. The schema has no capability-level producer field. `external_task_id` is
for another project's registry, so it does not apply to a local task. The edges η→10085 and α→10085 are wired at
filing.

**Rejection signals (G6 branch 4).** α's rejections build on a path that exists and fires on main today. An
`entities` entry carrying `relation`, or a `{'kind': 'file', 'path': …}` entry, sent to
`server/entities_gate.py::entities_gate` returns `error_type: 'ValidationError'` through the closed key set in
`utils/referent_resolution.py::_declared_referents`. This was observed by calling the gate with main's code. The new
rejections (a word outside the four, two relations on one task, a bad path, a file entry naming `dual_write`) are
built here and checked by rows B3, B4, B7 and B8. The forgery refusal (B5) has no existing mechanism:
`memory_metadata.py::SERVER_STAMPED_KEYS` is a census set and strips nothing by itself. The only per-key strip on
main is `memory_service.py::_stamp_unverified_claim`, so α builds the strip. η's "files no escalation" and "commit
claim still tagged" are behavioural rows (B16, B17).

**Field population (G6 branch 3).** β and ζ read stored declarations, and their producer α is upstream of both.
ε's three blocks read γ's and δ's tools, both upstream. π's live checks read stores that ω's leaves write. θ's
packet reads ζ's live ledger through π, and β's reading counts through ω and π.

**`signal_leaves` = ω, π.** ω proves the boundary table on the merged tree. π records the goal signals live (a
declared reading in search, the three briefing blocks, the shadow report, task-search use). θ and λ follow a
month of shadow and λ may be cancelled by the ruling, so neither can carry the PRD's goal.

**Gate and deploy leaves.** These follow plan 1's ω and two other tracked manifests:
`plans/client-feed-prd.capability-manifest.yaml` (σ5, a human gate, "milestone delayed 30 days") and
`plans/canonical-build-path-shared-cache-prd.capability-manifest.yaml` (operator gates bound "built here (by the
operator)"). Each binds its upstream producer and a `kind: manual` check with a reason.

**Release precondition (not a capability).** ε waits on R1's briefing re-measurement. File ε behind a measurement
gate task if the fleet has not restarted onto task 10084's code.

## η — retire the completion-claim check's task part
| Capability | Binding | Verdict |
|---|---|---|
| The gate in the write tools | `grep:fused-memory/src/fused_memory/server/tools.py` (`_completion_claim_gate`, `_claim_task_statuses`, nested in the tool registration; called from `add_memory` and `add_episode`) | PASS |
| The verifier with its task, ticket and commit arms | `grep:fused-memory/src/fused_memory/services/completion_claim_gate.py::verify_claims` | PASS |
| The tag stamp | `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService.add_memory` (calls `_stamp_unverified_claim`) | PASS |
| The policy row's table | `grep:escalation/src/escalation/authority.py::_MOVED_ROWS` (`completion_claim_true`) | PASS |
| Audit script and documents | `grep:fused-memory/scripts/audit_unverified_completion_claims.py` `grep:docs/escalation-standing-policy.md` `grep:skills/escalation-watcher/SKILL.md` | PASS |
| The reply echo of live task facts | producer:task-10085 upstream (out of batch) | PASS |
| `_verify_task`, `_claim_task_statuses`, the task-status probe and the policy row gone | built here; four greps that must become absent | PASS |
| Task claims dropped, commit and ticket claims kept | built here; manual (B16, B17) | PASS |

## γ — task reads for briefings
| Capability | Binding | Verdict |
|---|---|---|
| The facts read and its three outcomes | `grep:fused-memory/src/fused_memory/server/task_facts_reply.py::_contained_field` `grep:fused-memory/src/fused_memory/middleware/task_facts.py::Lookup` | PASS |
| The task search path | `grep:fused-memory/src/fused_memory/middleware/task_interceptor.py::TaskInterceptor.search_tasks` `grep:fused-memory/src/fused_memory/middleware/task_curator.py::TaskCurator.search_corpus` | PASS |
| A task's stored vector, addressable by point id | `grep:fused-memory/src/fused_memory/middleware/task_curator.py::TaskCurator._corpus_point`; qdrant-client 1.17.1 `query_points` accepts an existing point id as the query | PASS |
| The per-row read journal | `grep:fused-memory/src/fused_memory/services/write_journal.py::WriteJournal.log_write_op` (consults `keeps_read_row`) | PASS |
| Caller identity, as `search` takes it | `grep:fused-memory/src/fused_memory/server/tools.py` | PASS |
| The orchestrator's task-search caller | `grep:orchestrator/src/orchestrator/chronic_flake.py::SchedulerChronicFlakeTaskClient.search_tasks` | PASS |
| The reviewed tool list | `grep:fused-memory/tests/_fused_memory_tool_surface.py::REVIEWED_FUSED_MEMORY_STAGE_SAFE` | PASS |
| `get_task_facts`, `similar_to`, `NoStoredVector`, `search_tasks` kept per row, caller passed, tool reviewed | built here; six greps absent today | PASS |
| The hit summariser | built here; manual (B19) | PASS |

## δ — the landed-files index
| Capability | Binding | Verdict |
|---|---|---|
| The schema ladder | `grep:fused-memory/src/fused_memory/backends/sqlite_task_backend.py::_migrate` `grep:fused-memory/src/fused_memory/backends/sqlite_task_backend.py::_SCHEMA_VERSION` | PASS |
| Protocol and pass-through | `grep:fused-memory/src/fused_memory/backends/task_backend_protocol.py::TaskBackendProtocol` `grep:fused-memory/src/fused_memory/middleware/task_interceptor.py::TaskInterceptor` | PASS |
| The merged-commit check at the done write | `grep:fused-memory/src/fused_memory/middleware/task_interceptor.py::TaskInterceptor._apply_status_transition` `grep:shared/src/shared/task_metadata.py::DoneProvenance` | PASS |
| Tool registration and reviewed list | `grep:fused-memory/src/fused_memory/server/tools.py` `grep:fused-memory/tests/_fused_memory_tool_surface.py::REVIEWED_FUSED_MEMORY_STAGE_SAFE` | PASS |
| Table, protocol method, writer, read tool, reviewed entry, rebuild script | built here; five greps and one path check, absent today | PASS |
| Rows, ranking and gap fields | built here; manual (B20–B22) | PASS |

## ε — briefings print dependencies, similar tasks and tasks that changed your files
| Capability | Binding | Verdict |
|---|---|---|
| The dependency line | `grep:orchestrator/src/orchestrator/agents/briefing.py::BriefingAssembler._format_task` | PASS |
| The plan-briefed roles | `grep:orchestrator/src/orchestrator/agents/briefing.py::_plan_scope` | PASS |
| The recall call path and its ten-second limit | `grep:orchestrator/src/orchestrator/agents/briefing.py::BriefingAssembler._get_memory_context` `grep:orchestrator/src/orchestrator/agents/memory_recall.py::MemoryRecall._call_tool` | PASS |
| The title limit | `grep:orchestrator/src/orchestrator/agents/live_task_status.py::TITLE_LIMIT` | PASS |
| The three task reads | producer:γ upstream, producer:δ upstream | PASS |
| Both headings and the three reads in the orchestrator | built here; five greps absent today | PASS |
| The one-line forms | built here; manual (B22, B23) | PASS |

## α — keep the declared links on every memory
| Capability | Binding | Verdict |
|---|---|---|
| The gate and the rejection path it extends | `grep:fused-memory/src/fused_memory/server/entities_gate.py::entities_gate` `grep:fused-memory/src/fused_memory/utils/referent_resolution.py::_declared_referents` | PASS |
| The gate's call sites | `grep:fused-memory/src/fused_memory/server/tools.py` | PASS |
| Every notes write path | `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService.add_memory` `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService._dual_write_callback` `grep:fused-memory/src/fused_memory/server/tools.py` (the write-triage child) | PASS |
| The per-key strip precedent; the census set | `grep:fused-memory/src/fused_memory/services/memory_service.py::_stamp_unverified_claim` `grep:fused-memory/src/fused_memory/memory_metadata.py::SERVER_STAMPED_KEYS` | PASS |
| `update_memory` | `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService.update_memory` | PASS |
| The consolidation mint | `grep:fused-memory/src/fused_memory/services/consolidation_ops.py::apply_retain_arm` `grep:fused-memory/src/fused_memory/reconciliation/consolidation_auto_executor.py::run_auto_consolidation` | PASS |
| The graph write site and the registry it imitates | `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService._execute_graphiti_write` `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService.initialize` | PASS |
| The write journal row | `grep:fused-memory/src/fused_memory/services/write_journal.py::WriteJournal.log_write_op` | PASS |
| Lookup by a list member | `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService.get_memories_by_metadata` | PASS |
| The writing guidance | `grep:orchestrator/src/orchestrator/agents/roles.py::_MEMORY_INSTRUCTIONS` `grep:.claude/commands/memory.md` `grep:CLAUDE.md` | PASS |
| `Relation`, `DeclaredLink`, `declaration()`, the stamped keys, the registry module, the guidance word; `declaration_recorded` gone | built here; six present checks absent today, one grep that must become absent | PASS |
| The new rejections | built here; manual (B3, B4, B7, B8) | PASS |
| Forgery dropped, `update_memory` refused, consolidation union | built here; manual (B5, B14, B15) | PASS |

## β — recall reads declared links
| Capability | Binding | Verdict |
|---|---|---|
| Stored declarations | producer:α upstream | PASS |
| The result model | `grep:fused-memory/src/fused_memory/models/memory.py::MemoryResult` | PASS |
| Graph hits by episode provenance | `grep:fused-memory/src/fused_memory/services/memory_service.py::MemoryService._search_graphiti` | PASS |
| The binder and the reply field | `grep:fused-memory/src/fused_memory/middleware/recall_annotation.py::_result_links` `grep:fused-memory/src/fused_memory/server/task_facts_reply.py::_contained_field` | PASS |
| The search journal summary | `grep:fused-memory/src/fused_memory/services/read_telemetry.py::summarize_search_results` | PASS |
| The orchestrator's reader, renderer and merge | `grep:orchestrator/src/orchestrator/agents/memory_recall.py::reported_task_facts` `grep:orchestrator/src/orchestrator/agents/memory_recall.py::_live_task_status` `grep:orchestrator/src/orchestrator/agents/live_task_status.py::combine_task_facts` | PASS |
| The fixture both renderers share | `grep:shared/tests/fixtures/task_facts/c3_field.json` | PASS |
| `declared_links`, `relation_reading`, the reading words, `ResultLink`, the unavailable key, the orchestrator's relation words, fixture cases | built here; seven greps absent today | PASS |
| Readings follow the task | built here; manual (B9–B13) | PASS |

## ζ — the overtaken-claim adjudicator, in shadow
| Capability | Binding | Verdict |
|---|---|---|
| Declaring notes | producer:α upstream | PASS |
| Landed files, task facts | producer:δ upstream, producer:γ upstream through δ | PASS |
| Direct scan of the notes store | `grep:fused-memory/src/fused_memory/maintenance/link_heal_defaults.py::qdrant_census` | PASS |
| An offline sweep that writes through the server | `grep:fused-memory/scripts/link_heal.py::_sweep` `grep:fused-memory/src/fused_memory/maintenance/link_heal_store.py::server_tool_caller` | PASS |
| Judge batching and parsing | `grep:fused-memory/src/fused_memory/maintenance/link_adjudicator.py::ConfiguredAdjudicator.__call__` | PASS |
| The alarm filer | `grep:fused-memory/src/fused_memory/maintenance/link_heal_executor.py::FoldedEscapeFiler` | PASS |
| The amendment form and the grouped read | `grep:fused-memory/src/fused_memory/server/grouped_read.py::group_search_results` `grep:fused-memory/src/fused_memory/server/grouped_read.py::AMENDMENT_KIND` `grep:fused-memory/src/fused_memory/server/grouped_read.py::CONTESTED_METADATA_KEY` | PASS |
| Link-heal leaves hand-declared contests alone | `grep:fused-memory/src/fused_memory/maintenance/link_heal.py::_deterministic_row` | PASS |
| The main-branch rule | `grep:fused-memory/src/fused_memory/middleware/done_provenance.py::validate_done_provenance` | PASS |
| The config home it imitates | `grep:fused-memory/src/fused_memory/config/schema.py::LinkHealConfig` `grep:fused-memory/config/config.yaml` | PASS |
| Four modules, the script, the units, the expected-timer entry, the config block and schema, the ladder row | built here; three path checks and four greps, absent today | PASS |
| Shadow, writes, re-check, reopen, file markers, alarms | built here; manual (B24–B30) | PASS |

## ω — integration gate
| Capability | Binding | Verdict |
|---|---|---|
| Everything it runs | producer:β, ε, ζ, η upstream (and through them α, γ, δ) | PASS |
| B1–B30 pass on the merged tree | built here; manual | PASS |

## π — deployment (operator leaf)
| Capability | Binding | Verdict |
|---|---|---|
| The merged code | producer:ω upstream | PASS |
| The rebuild script, the units and installer | producer:δ upstream, producer:ζ upstream | PASS |
| The task-search journal | producer:γ upstream | PASS |
| The five live observations | built here (by the operator); manual | PASS |

## θ — gate: rule on turning writes on (human decision)
| Capability | Binding | Verdict |
|---|---|---|
| Live shadow verdicts | producer:π upstream | PASS |
| How often readers met an overtaken reading | producer:β upstream through ω and π | PASS |
| The packet (agent rater, agreement figure) | built here (by the gate's handling session); manual. No task builds it, so θ's description must assign it | PASS |
| The ruling | built here; manual | PASS |

## λ — apply the ruling
| Capability | Binding | Verdict |
|---|---|---|
| The ruling | producer:θ upstream | PASS |
| The writes-on path | producer:ζ upstream | PASS |
| `overtaken_claims.writes` as ruled | built here; manual (the kinds are the ruling's) | PASS |
| A calibration record in the tracked calibration file | built here; one grep absent today (`fused-memory/calibration/overtaken_claims_calibration.json`) | PASS |
