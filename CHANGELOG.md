# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Changed

- `submit_task` now stamps a filing whose origin project differs from the project it goes into: `metadata.filed_from_project` is set to the origin, and the description opens with a cross-project provenance sentence naming both projects. The origin is the in-flight reconciliation run named by `metadata._causation_id` (`ReconciliationHarness.project_of_run`), else the declared `filed_from_project`. Before, a Stage 2 filing from one project's reconciliation into another read as the target project's own work. The Stage 2 prompt now tells reconciliation agents to write a cross-project filing in the target project's terms and to set `filed_from_project`. Only the `submit_task` MCP tool stamps; a direct in-process `TaskInterceptor.submit_task` caller gets no stamp (`docs/task-authoring.md` §1 "Filing into another project") (task 4868; tasks 3428, 3432).
- The five park-stop trip knobs (`park_stop_enabled`, `park_stop_parked_threshold`, `park_stop_parked_window_hours`, `park_stop_streak_threshold`, `park_stop_streak_window_secs`) are now hot-reloadable (green tier), like their `digest_ewa_*` siblings. A widened window does not restore transitions already evicted. A park-stop trip or streak record (agent_role `orchestrator-park-stop`) no longer counts toward the EWA numerator: it joins the starvation watchdog's and the EWA trip's own reports in `digest._OBSERVATION_ROLES` (task 12749).
- `consolidate_memories`' retain arm now refuses a peer already stamped into another topic instead of silently moving it off that topic's scroll: the peer is left untouched and reported in `retain_failures` as `RetainedPeerInOtherTopic`, with its `current_topic`, while the other peers are still tagged. This matches the automatic consolidation path's `member_different_topic`; both read one predicate, `fused_memory/topic_marker.py::is_stamped_with_other_topic`. A deliberate re-home is one `update_memory` `metadata_patch` (task 5967).
- A main-health fix task is now pinned at the head of the scheduler's pin queue with `reserve_now` when its filer files it, re-releases a half-filed one, or adopts it while pending, so it dispatches ahead of every operator pin and critical candidate, and parks immediately behind a held module lock at pin rank. A held lock is still never preempted: the fix takes the module first when its holder releases. The pin is a new override owner, `main_health_fix` (`OverrideStore.pin_main_health_fix`): every other pin moves back one place, an operator's row or unpin of the task stands, and a starvation-watchdog pin is taken over with its TTL dropped. The pin survives dispatch and is cleared by the existing terminal sweep when the fix is done or cancelled. `get_pin_queue` can now report `source: 'main_health_fix'`. Rationale: `docs/main-health-fix-run-slot-reserve.md` §7 (task 10399).
- A held follow-up is now promoted when any waiting task depends on it (`in-progress`, `blocked`, `review`, `merge-deferred` or `infra-hold`, not only `pending`), and when a dependent starts waiting by any landing (a reopen of a `done` or `cancelled` task, or `deferred → blocked`), not only `deferred → pending`. Before, such a dependent waited silently on its held dependency. `followup_hold.WAITING_STATUSES` is now the one waiting set the promotion triggers and the startup backfill share, with `followup_hold.waits_on_its_dependencies` and `followup_hold.starts_waiting` beside it (task 11407; `plans/follow-up-filing-shape-prd.md` §9 open question 7).
- `scan_memory_content` now reports records containing a caller-supplied needle. Before, every walked record was re-checked with the tool-call-leak detector, so a custom-needle hunt never reported a match and came back as a clean, complete scan (false absence). Custom needles are now the verdict, as a literal, case-sensitive substring match, and they are honoured with `exhaustive=True`, which now skips only the prefilter. The MCP tool's default `limit` is 1000 (pass `null` for an uncapped walk), and each match's `metadata` omits `data`/`memory`/`content`; `get_memory_by_id` returns the full body. A match's `excerpt` is now a window centred where its earliest matched fragment begins, with `…` on each elided side, not always the first 240 characters. An empty-string needle is rejected with a `ValueError`, since every record contains it. A prefiltered custom-needle scan is complete only while `data` has no text index; `exhaustive=True` does not depend on that. The Mem0 content-key tuple and its text reader have one home, `fused_memory/utils/mem0_content_keys.py` (task 4857).
- The starvation watchdog's `esc-__starvation_auto_pin_cap__` L1 now reports a CHANGE in the capped cohort, not the standing backlog. It is filed only on a new non-live holder, a new module behind a non-live holder (a live holder's lock turnover is never news), or growth past `max(10, 50%)` of the last announcement. It is refreshed in place while open, and resolved when the cohort drains or every holder is live. It is filed only when some blocker's holder is non-live, or when no waiting task has a recorded blocker while locks are held: a progressing holder, including one just dispatched or finishing, never files it. A tick with no lock held (the first ticks after a restart) leaves an open L1 as it is. A cap alarm parked at L2 for a human counts as open: no L1 is filed beside it, it is never rewritten, and it is resolved with the rest. The watchdog's refusal counts, waiting cohort, per-task announcements and last announcement now survive restarts in `scheduler_eligibility.db`, so a restart no longer re-announces the cohort a day later. A hot-reload that stops the cohort firing, or disabling the watchdog, drains it and resolves the L1. The cap stays 3, and the interim `skip_threshold: 150` stays until task 10578. Amends PRD D9 (Leo, 2026-11-13 and 2026-11-16) (task 9636).
- A task whose starvation-watchdog pin lapsed unstarted can now be pinned again. Before, it was never pinned again while it stayed pending, because the watchdog skipped every task it had announced. The override TTL sweep now records a lapsed watchdog pin, one still pinned when its TTL ran out, of a task still pending and not in flight (so an operator's Unpin of a watchdog pin is not undone when its TTL passes), and the watchdog reconsiders that task when it fires a pinning gate and no override row stands for it. A freed slot goes to the waiting task never pinned first, then the least recently pinned, then the oldest. A re-pin files no second per-task escalation and never joins the cap cohort or its L1. Each task's latest pin (its time, and whether it lapsed) survives restarts in a new `watchdog_pins` table of `scheduler_eligibility.db`; the tasks already announced when it is created count as pins that lapsed then. The cap, TTL, thresholds and tail pin position are unchanged. Amends PRD C4 "Bounds" (task 12331).
- `update_task` with none of `prompt`, `metadata`, `title`, `description`, `details`, `priority` or `dependencies` now raises `NoFieldsToUpdateError` (wire `error_type='NoFieldsToUpdateError'`) instead of bumping `updated_at` and returning `updated: True`; `dependencies=[]` and `metadata='{}'` still write (task 4867).
- fused-memory's primary and recon-report MCP servers now refuse a tool call naming an argument the tool does not declare, instead of silently dropping it: a structured `ToolError` with `code='unknown_argument'`, each unknown name with its `closest_declared` name (a spelling guess, so no ready-to-resubmit call is offered) and the `declared` list. Nothing runs, and the server logs one WARNING per refusal. The declared set is read live from the tool's schema; the guard lets the call through unchecked when there is no usable schema. Fixed the in-repo callers that relied on the drop: the dashboard's Unpin no longer clears the whole override row (it sent `fields`; now one `field` per call), and its pin-queue reorder sends `ordered_task_ids` (task 4867).
- fused-memory's task-mention scan (`fused_memory/utils/canonical_labels.py::scan_content`) now refuses digits glued to a letter or underscore (`task 8c7e163fcf` and `reify:8c7e163` yield nothing, no longer Task 8 and reify:8), reads every number of a `tasks A, B and C` / `tasks A/B` list after the plural task word (not only the first), and, given a project registry, reads `Reify task N` and `in reify, task N` as `reify:N` instead of the local Task N. Write-time derived referents (`utils/referent_resolution.py::resolve_referents`) change accordingly; without a registry the project-name reading is off (task 10082).

### Added

#### The later gates age a task from its first-eligible stamp (task 9934)

The scheduler keeps each task's first-eligible stamp in a new `first_eligible`
table in `scheduler_eligibility.db`, taken the first tick the task is a dispatch
candidate and never later than the task's held watchdog anchor. Dispatch,
re-pend, metadata writes and restarts leave it unchanged. It is dropped only
after a live status read answers `done` or `cancelled` for a task gone from
the active fetch: one `get_statuses` read per tick, never on absence alone.

- `Scheduler.task_priority` answers the stamp as `age_anchor`, so
  `merge_queued.age_from` is `anchor` for a task the scheduler has ranked.
- A one-time start-up step, `2c0-first-eligible-seed`, runs before `2c`/`2d`
  and seeds the table once per project (`first_eligible_seed` marker table).
  Candidates are seeded from their watchdog anchor, or from their first
  dispatch when a re-pended task's is older. In-progress, review,
  merge-deferred and blocked tasks are seeded from their first `lock_acquired`
  or `task_started` event, whichever is earlier, across runs; failing that,
  all but blocked ones from `updatedAt`. Seeded rows carry `seeded_from`, and
  one INFO line logs the count per source. A failed seed, including an absent
  or unreadable dispatch history, fails the step (an L1). Ticks of that run
  still stamp, and the next start's seed moves any such stamp earlier where
  older evidence exists, never later
  (`orchestrator/src/orchestrator/eligibility_clock.py::EligibilityClock.seed`).

#### The filing curator can combine two candidates of one batch (task 8416)

The curator may now combine two candidates the worker drains in one batch,
lifting batch rule 2: `action='combine'` with `batch_target_index=<B>`,
`target_id` null, `target_fingerprint` set to B's title and a
`rewritten_task`. B must itself be created. It is then rewritten through the
ordinary combine path, under every combine guard.

- A combine whose target sibling was not created (dropped, combined, failed
  or refused) is created on its own with a reason starting
  `batch-target-not-create`. It also writes a combine-audit refusal row with
  `refused_reason: batch-target-not-create`. A combine onto a parked sibling
  parks with it, as a drop does.
- A within-batch drop onto a sibling now writes a combine-audit row. That row
  records the target unchanged: `new` equals `old`, and `items_after` equals
  `items_before`.
- Every combine-audit row carries `action` (`combine` or `drop`). A row
  without the key predates it and was a combine.
- The parser keeps `batch_target_index` only on a batch edge. A drop or
  combine that sets both `target_id` and `batch_target_index` degrades to
  `ambiguous-<action>`.
- The curator prompt harness is now `curator-v2`. Heuristics artifacts pinned
  under `curator-v1` stop resolving, and the in-code baseline is used until
  they are re-pinned.

#### A status-count read for census callers (task 9309)

- fused-memory's new `get_status_counts(project_root, tag=None)` MCP read returns `{'counts': {status: n}, 'total': n}` from one SQL `GROUP BY`. A `NULL` status counts as `'unknown'`. It is the preferred census read for count-only callers, who before had to page the whole `get_statuses` map (task 9309).

#### Held follow-ups are promoted (task 8418)

A held follow-up now leaves the hold by promotion: one write drops its holder
edge and stamps `followup_hold.promoted {by, at, ref}`, and every held task it
depends on is promoted with it. `pending_since` is left as it is. See
`docs/task-authoring.md` §3.4.

- Triggers: an edge from a pending, unheld task (`add_dependency`, a
  born-with dependency, an `update_task` replacement); a landing on `pending`
  from `deferred` (`commit_planning`, `set_task_status`, the deferral sweep);
  a citation (`x_finding_key` or `prd_path` written by `update_task`); a
  combine of a candidate outside the hold rule; a human
  `remove_dependency(task, holder)` or replacement dropping the holder id; and
  `release_holder=True`, which promotes every active held follow-up before
  targeted reconciliation runs, so a cancel-release no longer files one L1
  per held follow-up.
- Two new event types: `followup_promoted {task_id, by, ref}` and
  `followup_promotion_deferred {task_id, by, ref, guard, reason}`.
- Two new refusals: `followup_holder_edge_strip_refused`, for a machine-role
  `update_task` replacement that drops the holder edge, and
  `followup_promotion_deferred`, for a human removal a guard defers.
- A promotion guard hook, `followup_hold.py::register_promotion_guard`; none
  is registered by default. A guard that raises counts as a deferral.
- A promotion that another write set off never fails that write: its error
  is reported in `post_write_warnings` (`post_create_warnings` on a filing),
  and the write's event and reconciliation still run. `release_holder=True`
  on a holder already at the release status releases whatever is still
  held, so a release that stopped partway can be finished.
- `update_task` keeps a held task's `followup_hold` record: a write that
  would drop or rewrite it, a `replace` included, carries the stored record.
- `TaskInterceptor.hold_emit(project_root)` gives a caller outside the
  interceptor the journaling `emit` every promotion function takes.

#### New `park_refused` event and `park_refused_emit_interval_secs` (task 6328)

**Old behaviour.** Only the scored scan's top candidate earns skips and fairness
parks. A candidate below it that was refused its locks by a same-tier (or
lower-tier) park earned nothing and left no trace: no skip, no park, no event. It
waited as long as the park's owner did. 6040 waited about 70 h behind 5221's
critical park, while 5221 waited on 3096's hold of `harness.py`.

**New behaviour.**

- **New `park_refused` event** for a dispatch candidate refused by parks alone, none
  of which outranks it. Higher-tier fairness parks (fairness working as designed),
  pin reservations (they report through `pin_blocked`) and any held blocker are out
  of the class. Payload `{task_id, priority, episode_secs, blockers: [{module, owner,
  kind}], park_owners: [{owner, source, tier|pin_order, park_age_secs,
  waiting_on}]}`; `waiting_on` is the owner's own blockers, or `null` when the owner
  is not in the tick's task list. Dispatch decisions are unchanged.
- **New config key `park_refused_emit_interval_secs`**, default `1800`, `gt=0`,
  green tier. The first event comes once the refusal has lasted one interval, then at
  most once per interval. A dispatch, a refusal by anything else, or the task leaving
  the dispatch candidates ends the episode; a scoped tick (task 8480) does not.
- **New read `ModuleLockTable.top_park_rank(owner)`**: the strongest rank among the
  stack tops the owner holds.

The operator lever is to pin the waiting task: OPERATIONS.md §5, "A task waiting on a
peer's park". Why visibility rather than an automatic reservation:
`plans/scheduler-dispatch-scoring-and-lock-layer-prd.md` §7, "Annotation (task 6328)".

#### Low follow-ups are held behind a per-project follow-up holder (task 8417)

`submit_task` now files a low or polish agent follow-up or reviewer suggestion
already held: it is created with a dependency edge on its project's follow-up
holder, a never-dispatching deterministic gate minted on first need, so it is
never ready on its own. Tasks carrying `execution_class`, `prd_path`,
`x_finding_key` or `human_decomposed` (every planning-mode birth) are not held.
Promotion, which releases held tasks one at a time, is task 8418. See
`docs/task-authoring.md` §3.4.

- New config key `followup_hold.backfill_enabled`, default `true`,
  restart-only. The first fused-memory start after deploy holds the existing
  pending follow-up stock of every known project before serving, except a
  follow-up that an active, non-deferred task in any known project waits on,
  directly or through other stock follow-ups. A second start holds nothing.
- `set_task_status` gained `release_holder` (strict bool, default `false`).
  `done`, `cancelled` or `deferred` on a holder is refused with
  `followup_holder_protected` unless it is the literal `true`, because each of
  them releases every held follow-up. `update_task` refuses, with the
  same error, a write that strips the holder's `followup_holder` or
  `deferred_watch` or sets its `trigger_met`. Until task 8418 lands, a
  cancel-release also makes targeted reconciliation file one L1 escalation
  per held follow-up, or block each one when the orchestrator is stopped.
- A held filing's stored ticket outcome (`result_json`) carries `held_by`, the
  holder's id. `resolve_ticket` does not return it.
- A holder's mint journals `task_created` with `source:
  'followup-holder-mint'`.
- Three new event types: `followup_held {task_id, holder_id}` per held filing,
  `followup_hold_backfilled {project_id, count}` once per project per start
  (count possibly 0), and `followup_holder_protected {holder_id,
  attempted_status, protection, held_count}` per refusal.
- `followup_holder` and `followup_hold` are registered metadata submodels in
  `shared/src/shared/followup_hold_records.py`, written only by fused-memory.

#### Cross-graph leak census (task 6849)

`python -m fused_memory.maintenance.cross_graph_leak_census [--group-id G] [--json]`
counts, per graph and per label (`Entity`, `Episodic`), the nodes whose `group_id`
names another graph or no graph at all: task 2115's cross-graph leak. Every
group-scoped read is blind to such nodes, so this restores the leak signal task 5662
removed from the task-family census. It is read-only, and it exits non-zero when any
graph was not read whole, not when leaks are found. The per-node manifest and the
remedy stay with `fused-memory/scripts/migrate_cross_graph_leak.py`'s dry run.

Both censuses now share one completeness rule, `graph_sweep.sweep_complete`. A sweep
that read no graph at all, such as an empty listing from a wrong `FALKORDB_URI`, now
reports `complete=False` and exits 1. This is a change for
`python -m fused_memory.maintenance.task_family_census`, which used to exit 0 there.

Baseline: the CLI was not run against the live store, because ad-hoc access to
production FalkorDB is `redis-cli` reads only. This is the architect's measurement,
taken on 2026-11-17 with read-only `GRAPH.RO_QUERY` via `redis-cli` inside
`docker-falkordb-1`. Leaked `Entity` nodes: 0 in each of reify, dark_factory,
know_live, knowlive, market_predictor and pump_web_ui. Foreign `Episodic` residue
(CGL's EPISODIC_SKIP): dark_factory 78, reify 114, know_live 39.

#### Weekly duplicate-cluster report with a consecutive-run regrowth diff (task 3136)

A new systemd user timer, `scripts/fused-memory-duplicate-audit.timer` (Sun 06:30),
runs `fused-memory/scripts/duplicate_cluster_report.py`. That script runs the
detector once per project and category, read-only, with `--no-metrics`. It saves each
plan, writes `report-<STAMP>.json` and `summary-<STAMP>.txt` under
`fused-memory/data/duplicate-cluster-reports/<project>/`, and diffs each report against
that project's previous one. The diff covers cluster lineage by member overlap
(`new`/`grew`/`shrank`/`split`/dissolved), splits added members into re-emitted and
pre-existing, and lists per-category `incomparable_reasons`. Regrowth is also totalled
per category, and the headline leaves out categories the previous report did not
sweep. Each category's detector stderr is kept beside its plan as
`plan-<STAMP>-<category>.stderr.log`. A previous report that cannot be read is
refused before that project's sweep starts. The report is
`authoritative: false` and files nothing. Gate filing from the report is descoped by
the 2026-11-17 ruling (esc-10244-1), recorded as `recall_caveat.gate_filing_ruling`.
`--plan` mode rebuilds a report from saved plans with
no store access, which seeds the 2026-08-11 T0 baseline. Settings live in
`fused-memory/config/duplicate-audit.yaml`, including the recall caveat every report
carries. See OPERATIONS.md §12, "Weekly duplicate-cluster report (Sun 06:30)".

The detector (`fused-memory/scripts/audit_duplicate_memories.py`) changes in three ways:

- **Retention carve-out.** A cluster member carrying a non-empty `metadata.parent_id`
  (`child_record`) or `metadata.topic` (`topic_stamped`) is never a delete candidate,
  so `--apply` can no longer delete it. Such members are listed in the group's
  `retained_members`, and the plan's `retained_carveout` counts them. Before this, a
  stamped member of a mixed or differing-topic cluster could be deleted.
- **Report-feed fields.** The stdout plan gains per-group `members` facts (`id`,
  `created_at`, `topic`, `canonical`, `parent_id`, `kind`), a plan-level `child_counts`
  over every scanned child record, and `scan_coverage`. Existing keys keep their
  meaning.
- **One `created_at` reading.** Survivor ordering and the report's member ages both
  parse through `fused_memory.utils.created_at.parse_created_at`, which reads a naive
  timestamp as UTC. The detector used to read one as host-local time.

#### `mem0.persist_history` keeps mem0's change history off the shared DB (task 6100)

New restart-only leaf `Mem0BackendConfig.persist_history`. It defaults to True, and
under that default the config mem0 receives is byte-identical to before. At False,
each mem0 instance keeps its history in a private in-memory SQLite DB instead of the
process-shared `$MEM0_DIR/history.db`. The conftest `mock_config` and
`fused-memory/scripts/bake_off_storage_shape.py::run_bake_off` now turn it off, and no
longer patch mem0's private `instance.db.add_history`.

#### `consolidate_memories` teaches the write-time topic guard its topic (task 3135)

Removes the manual human hop that was supposed to teach `add_memory`'s topic guard a
recurring topic. Until now a consolidated topic kept growing paraphrased restatements
until someone hand-wrote a `ProceduralTopicCluster` into
`_default_topic_guard_clusters()`. `consolidate_memories` already holds every input
that derivation needs, so it now seeds the guard itself
(`docs/prds/memory-write-path-convergence.md` §9, leaf ζ).

- **Runtime store.** Once the fold has closed (a new step 7c), the op derives a
  `ProceduralTopicCluster` from three sources: the canonical's text, the superseded
  records' texts (taken from the pre-delete reads it already does), and the topic's
  other members (taken from the closure scroll it already does). Seeding costs zero
  extra reads. The cluster is persisted in
  `server/topic_cluster_store.py::TopicClusterStore` at
  `<reconciliation.data_dir>/topic_clusters.db`, keyed `(project_id, topic_id)`.
  `open()` re-validates every row through the real model. A corrupt row fails
  startup loudly, and the error names every bad row.
- **Merged at the one read, and scoped to one project.**
  `near_duplicate_guard.resolve_topic_guard_clusters` returns the config seeds first,
  then the WRITING project's derived clusters. A derived cluster whose `topic_id`
  collides with a config seed's is dropped: config wins. The config half matches across
  projects, a measured residual that was accepted. Derived clusters are served only to
  their own project, because their hint names that project's canonical.
- **`topic_id == canonical.metadata.topic` by construction.** The derived `topic_id` is
  the op's validated `topic` argument, verbatim. The seam invariant that task 3198's
  shared slug namespace exists for therefore holds with no minting step.
- **Conservative derivation that abstains.** The derivation uses deterministic n-grams.
  The rules are motivated by the retired `eval-worktree-plan-tools-missing` cluster, which
  fired 13 off-topic blocks out of 14 because its phrases were ordinary subsystem vocabulary:
  - a phrase must occur in at least two distinct texts;
  - a phrase is at least two words and never begins or ends with a closed-class word, so
    a lone identifier the whole project uses (`add_memory`, `project_id`, `plan.json`)
    can never qualify, whatever its shape;
  - it must contain a distinctive token: identifier punctuation, a digit, or a long
    word, but never a bare number or a run of punctuation;
  - no single occurrence may hold two phrases: neither nests in the other, and neither's
    end overlaps the other's start on a whole word, so `git merge-base --is-ancestor`
    cannot score `git merge-base` and `merge-base --is-ancestor` at once;
  - a cluster has at most six phrases, `min_phrase_hits=2` and never any
    `sufficient_phrases`;
  - fewer than two phrases produces no cluster.

  One residual remains: a multi-word construction common across the whole project can
  still qualify, because rejecting it needs a document-frequency check against the
  project's other memories, a read this zero-I/O derivation deliberately does not make.
  A replay over dark_factory's 81 consolidated topics measures it. The overlap rule cut
  non-member matches from 649 to 267. About half of those that remain are off-topic,
  roughly 1.2% of gated memories. The table is in PRD
  `docs/prds/memory-write-path-convergence.md` §10.

  A per-cluster hint shadows the guard's default hint, so the derived hint carries
  everything the writer needs: the canonical UUID, the `allow_near_duplicate` escape,
  and `update_memory`, offered only to the `recon-stage-`/`curator-` agent_ids that may
  amend content.
- **Kill switches.** New green-tier leaf
  `reconciliation.procedural_knowledge_topic_cluster_autoseed_enabled` (default
  `true`), read live at both the seed and the merge. `false` seeds nothing and ignores
  the stored rows at read time without deleting them. Its per-topic companion,
  `reconciliation.procedural_knowledge_topic_cluster_autoseed_retired`
  (`{project_id: [topic_id, ...]}`, default empty, also green-tier and read at both),
  retires one misfiring derived cluster with a config edit, the way a config cluster
  is retired. The stored row is kept, so deleting the entry restores it. A retired
  topic's seed reports `disabled`, and a non-slug entry fails config load, because it
  could never match.
- **Disclosed, never fatal.** The envelope gains `topic_cluster_seed`, with outcome
  `seeded`, `skipped`, `failed` or `disabled`. The key is present only when a store is
  wired. It sits OUTSIDE the status rule, for the same reason as the tombstone counts:
  `'partial'` invites a retry, and a retry writes a second canonical.
- **Not yet covered.** The auto-consolidation executor (task 5240) bypasses this tool.
  Wiring it to `seed_topic_cluster` is follow-up task 5881. The declined-merge trigger
  is sibling task 4493.

#### `_markup_rejections` — plan.json says how many of its own calls were refused (task 4597)

A plan-tools call carrying leaked tool-call envelope markup is REFUSED before the
tool body runs, which is the right disposition and leaves no trace at the one
artifact every later reader opens. `design_decisions: []` was therefore genuinely
ambiguous between "the architect never called" and "the architect called six times
and was refused six times" — in task 4528 a reviewer could tell only because the
architect happened to hand-file an info note.

The guard's fact channel now has a SECOND consumer alongside task 4744's journal.
`plan_tools._markup_fact_sink` fans each fact out to both, isolating them in
separate try/except arms — load-bearing rather than defensive, because
`MarkupGuardMiddleware._call_sink` wraps the whole sink in ONE try/except, so a
composed sink that let the journal's exception propagate would silently skip the
stamp. The journal runs first and keeps ownership of the return value.

The block lands under a top-level `_markup_rejections`, joining the document's
existing machine-written envelope (`_schema_version`, `_finalized_at`,
`_revalidated_at`). It carries `count`, a `by_tool` aggregate, the `first_at` /
`last_at` window bounds, up to 20 `{ts, tool, param, outcome}` events, an
`events_truncated` disclosure whose PRESENCE means something was cut, and one
static `note` so a reader who has never seen the key does not have to infer it.
`confirm_plan` additionally folds a compact `{count, by_tool}` summary into EVERY
response it can return — the success branch and all three error branches —
because that tool result is the architect's last, and the only surface where the
architect itself, still mid-session, can see that calls it believed it made were
refused. The ERROR branches are where that matters most: refused `add_plan_step`
calls are what leaves a plan stepless, and a refused `create_plan` is what leaves
it absent, so a leaking architect lands on an error exit rather than the success
one. The `No plan exists.` branch is served from the PENDING BUFFER, via
`plan_markup_stamp.session_summary` — "what this session refused" rather than
`summary`'s "what this plan records" — since a refused `create_plan` leaves no
document to carry a block at all.

- **It deliberately does not hold the matched pattern, the mis-close tag, or the
  raw payload.** Three independent measured reasons. (1) The pattern and mis-close
  ARE envelope markup, and plan.json is embedded verbatim into four
  architect-facing prompts and edited by agents — a literal there reproduces the
  exact over-consumption defect at the artifact a reader is told to open, which is
  why `markup_journal` escapes its own bytes and the specimen corpus escapes every
  literal. (2) `scripts/sweep_toolcall_markup.py` walks dead-lane plan.json
  RECURSIVELY, so a stored literal would be classified as fresh corruption and
  inflate the census the sweep exists to report. (3) The raw payload already has
  exactly one owner, the residue escalation, which is by contract the only
  surviving copy; a second weaker copy is the duplication the containment PRD rules
  against. `build_event` is an ALLOWLIST copy rather than a filtered one, so a fact
  that grows a field tomorrow cannot land in the plan by default.
- **A contract narrows, deliberately and loudly.** Tasks 4457/4744 pinned that a
  refused call leaves plan.json BYTE-identical. It now leaves every AUTHORED field
  identical, the block being the only difference. The byte pin was a proxy for a
  property about VALUES — `create_server`'s comment ("forwarding a repair would
  write a guessed-at document that every later reader inherits") and the middleware
  header ("no middleware-repaired value can ever reach plan.json") — and that
  property is preserved intact: `tool` and `param` come from the invoked tool's own
  registration and schema, `outcome` from the guard's closed vocabulary, `ts` from
  the clock. Four pins were amended in the same commit as the wiring that falsifies
  them, one renamed to say a rejection writes no CALLER CONTENT, and esc-4597-1
  records the narrowing.
- **A refused `create_plan` has no document to stamp**, so it is buffered in
  process-global state (the shape `plan_tools._REPORTED_REFUSALS` already
  establishes; one stdio subprocess is one agent session) and drained by
  `_create_plan`, which also carries any existing block FORWARD because it
  overwrites plan.json wholesale. Both are wrapped so bookkeeping can never fail a
  call — the counter is a legibility aid, the plan is the work.
- **A STORED block is re-projected on the way in, not merely shape-checked.** The
  allowlist and the per-field cap would otherwise hold only for the events this
  process builds: every merge re-emits what it read, so a hand-edited event
  carrying an envelope literal under an unfamiliar key — or a megabyte string under
  a familiar one — would survive indefinitely and be re-emitted by the very channel
  whose justification is that it holds neither. Stored events are projected through
  `STAMP_EVENT_KEYS` and capped; `by_tool` keys are capped too, and counts SUMMED
  when two overlong keys collapse onto one prefix. `_create_plan`'s carry-forward
  runs through the same algebra rather than copying the on-disk value raw, and an
  unrecoverable block is DROPPED rather than laundered into a present-and-zero key.
  For the same reason `summary` returns nothing for a present-but-empty block:
  `{count: 0, by_tool: {}}` on a confirm_plan response would announce a loss that
  did not happen, contradicting the contract that the key's PRESENCE is the signal.
- **The stamp is serialised against ITSELF, and the residue is pinned.** plan-tools
  registers sync tools, so FastMCP dispatches them on a thread pool and the emitter
  adds an `asyncio.to_thread` hop of its own; two batched refusals could read
  plan.json before either wrote, and the second write would land a block that never
  saw the first — an undercount in the one artifact whose purpose is to say how
  much was lost. A reentrant `_STAMP_LOCK` covers the sink's read-merge-write and
  every mutation of the pending buffer. It does NOT close stamp-against-an-accepted
  -tool-write: plan.json has no cross-writer lock anywhere, the ten plan-tools
  mutators already race each other the same way, and closing that needs the lock to
  live with `artifacts.write_plan` and be taken by every mutator — out of scope
  here, filed as follow-up. `TestTheCrossWriterWindowIsKnown` pins the window so
  the day it closes, the test that has to change says so.
- **`PLAN_SCHEMA_VERSION` is deliberately NOT bumped.**
  `workflow._can_skip_revalidation` is the only production branch on it, and a bump
  would decline the revalidation skip for every plan already on disk across the
  fleet — a real fleet-wide cost in exchange for nothing, since the key is purely
  additive and absent by default on the clean path.

#### Task-node families now collapse regardless of arriving spelling, and the residue is counted (task 5264)

**The write-path normalizer was keyed on the spelling that ARRIVED, not on the
family it belongs to, and had two structural blind spots because of it.**
`MemoryService._normalize_task_node_names` walked the nodes one episode's
extraction happened to mint, canonicalized each name, and then probed
`find_duplicate_entity_nodes` for exactly two exact names: the arriving variant
and the canonical form. Blind spot (1): `if canonical is None or canonical ==
name: continue` — when extraction happened to mint the already-canonical
spelling, the pass returned without a single backend call, so an episode that
DID touch a fragmented task could not heal it. Blind spot (2): even on the
bad-name path only those two exact names were ever looked at, so a third
spelling in the same family (`tasks 605`, `task #605`, `Task: 132`) was never
seen and a three-way split collapsed to two at best, then re-split on the next
differently-spelled extraction.

**(1) was the decisive one.** (2) makes the repair incomplete; (1) makes it
unreachable. A task whose canonical node already exists is exactly the task an
active episode is most likely to mention, so the arrival most likely to be able
to heal a family was the one guaranteed to do nothing. The old test suite pinned
that as intended behaviour — `test_already_canonical_name_is_noop` asserted
`find_duplicate_entity_nodes.assert_not_awaited()` — so the bug was encoded in
the tests, and fixing it required inverting that assertion rather than adding
one.

**The pass is now keyed on the FAMILY.** Every touched node name is mapped
through the new `task_naming.task_node_referent(name) -> Referent | None` and
de-duplicated on the frozen `Referent`, so an episode carrying both `Task 605`
and `task 605` probes once. Each family is probed by its VERBATIM DIGITS via the
new `GraphitiBackend.find_entity_nodes_by_name_substring`, and the candidates
that query returns are filtered back down to one family by
`task_naming.group_task_node_families`. Digits are naturally case-free and
highly selective, which is why no case-insensitive Cypher is needed; precision
stays at the one normative site, so `Task 6051`, `Task 1605` and the
cross-project `reify:605` are all rejected by the Python-side filter rather than
by the query. The outcome no longer depends on which spelling extraction
produced: the three-arrival test asserts the resulting rename/merge calls are
IDENTICAL for `Task 605`, `task 605` and the pluralized-container `tasks 605`.

**Survivor selection changed, and it changes which uuid survives.** The old
policy had a special case — a canonically-named node wins regardless of edge
count — whose only purpose was to avoid recreating the exact-name duplicate
`_dedup_episode_nodes` resolves. What rules that hazard out now is the ORDER of
the two writes, not family-keying: every other member is merged into the
survivor FIRST and the survivor is renamed onto `Task N` LAST. Renaming first
would leave the just-renamed survivor and the family's pre-existing canonical
member both carrying that name between the two awaits, and the pass is
best-effort by design — so a merge failing there would leave the exact-name pair
behind. `_dedup_episode_nodes` has already run by then, earlier in
`_reconcile_episode_identity`, and nothing later in the chain collapses it, so
the pair would survive until some future episode mentions that task again —
which for the fragmented families this repair exists for is exactly what may
never happen. Merging first cannot mint a same-name twin, and a failed rename
merely leaves one fully-collapsed node under a non-canonical name, which the
next episode touching that task renames. With the hazard handled by ordering,
one uniform rule replaces the two branches: the survivor is `family[0]` under
the backend's existing survivor-first ordering (most valid edges, then oldest,
then uuid), renamed onto the canonical name only if it is not already canonical,
with every other member merged into it. It degenerates to the old behaviour
whenever the canonical node genuinely is the best member. Where the two diverge
is the low-edge-canonical/high-edge-variant pair: the old rule made the low-edge
canonical node the survivor and dragged the variant's edges across, the new rule
keeps the high-edge node and moves fewer edges, then renames it. Fewer edges moved is less write amplification on a best-effort post-commit
pass. This is recorded explicitly because it is a change of surviving uuid, not
an implementation detail — and it is the mechanism doing its job, not an
adjudication of any specific family by hand.

**The residue that fix can never reach is now countable, and was counted: 296
fragmented families over 624 nodes.** No amount of correct write-path behaviour
collapses a family belonging to a task no future episode will mention again,
because nothing will ever trigger the write path for it — so
`fused_memory/maintenance/task_family_census.py` goes and looks. Measured
2026-09-19 against the live FalkorDB store with
`python -m fused_memory.maintenance.task_family_census --json`: every one of 154
graphs enumerated in full (`complete: true`, no per-graph failures, no
unconfirmed families, exit 0, 8.2s). Only 5 graphs hold any residue at all —
**reify 199** families over 421 nodes, **dark_factory 64** over 137,
**know_live 25** over 50, **solar_challenge 5** over 10, **autopilot_video 3**
over 6; the other 149 (test and probe leftovers) report 0. Of the 296, **235 are
split across more than one spelling** — the shape the write-path fix addresses
when such a task is next mentioned — and 61 are exact-name duplicate pairs only.
268 families hold 2 nodes, 27 hold 3, and one (reify `Task 2923`) holds 7 across
three spellings. **145 of the 296 have a survivor whose spelling is not the
canonical one**, which is the population where the survivor-selection change
above decides a different uuid than the old policy would have.

The store is live, so these are a measurement rather than a constant: an
earlier run the same day reported 297 over 626, and the difference is one
`solar_challenge` family that collapsed in between.

**The census is read-only by construction, and that is asserted rather than
promised.** It calls only `enumerate_entity_nodes`,
`find_entity_nodes_by_name_substring` and `list_graphs`, all `ro_query`-backed;
its tests assert every mutating backend method is never awaited AND that a run
through a real `GraphitiBackend` never touches the driver's writable `query`
channel, and they enumerate the argparse surface to prove no flag could mutate
anything. There is deliberately no `--dry-run`: `verify_zombie_edges.py` needs
one because it can delete, whereas every census run is already a dry run and
offering the flag would imply an unsafe mode exists. Completeness is carried
rather than smoothed over — a truncated or failed graph forces
`complete: false` and a non-zero exit, so a lower bound can never be mistaken
for a total by a script reading the exit status.

**The count is also guarded against its own two reads disagreeing.**
Membership comes from `enumerate_entity_nodes`, whose `MATCH (n:Entity)` carries
no `group_id` property predicate, while the per-family edge-count probe does —
that predicate is what keeps task-2115's cross-graph leak out of a collapse. A
leaked node therefore counts toward the "more than one node" threshold and then
vanishes from the probe, and the store being live means a concurrent write-path
collapse produces the same shortfall. A family that thins below two spellings in
between is recorded as an `UnconfirmedFamily` — canonical name plus both
membership counts — and excluded from the total, rather than reported as a
fragmented family holding one node or none. It does not move `complete` or the
exit code: the graph was read in full, and the count is honest precisely because
that family was left out of it. The measured sweep above reported zero.

Wiring the census into `_scan_duplicate_entity_names` and running an unattended
collapse sweep were both explicitly out of scope, and no family — including the
`Task 605` pair the task record names, present in `dark_factory` as `task 605`
(1 edge) and `Task 605` (0 edges) — was adjudicated by hand.

#### `merge_request` gained a `lane` parameter, and `merge_lane` is blessed into Tier-A (task 4888)

**`metadata.merge_lane` was inert for every MCP-submitted merge.** Exactly one
`MergeRequest(...)` construction in the repo passed `lane=` — the orchestrator's own
submit path, `workflow.py::TaskWorkflow::_submit_to_merge_queue`. The one in
`escalation/src/escalation/server.py::merge_request` omitted it and took the dataclass
default `'normal'`, so a main-health fix task carrying `merge_lane='high'` was silently
enqueued behind every routine merge whenever its merge came through the MCP tool.
`merge_request` now honours the key, and gained an explicit `lane` parameter to set one
directly. Precedence is **`lane` > `metadata.merge_lane` > `'normal'`**, and the argument
wins even when it EQUALS the default — `lane='normal'` deliberately holds a `'high'` task
back to the normal lane, the case a truthiness-based implementation gets wrong.

**The parameter is `lane`; the metadata key stays `merge_lane`.** Two namespaces, two
right answers. At the merge-queue boundary every existing name for this concept is the
bare word — `MergeRequest.lane`, `MERGE_LANES`, the `lane` field `get_merge_queue` emits
per queue item — so a submitter correlating its request against the queue would otherwise
have to translate. Task metadata is one flat global dict shared by every subsystem, and
this repo has at least three other things called lanes (warm, offline, merge-worktree); a
bare `lane` there would be ambiguous on sight. Renaming the metadata key to match was
rejected — it is machine-written at three live sites and buys nothing but a migration.

**An invalid CALLER-supplied lane is rejected loudly; an invalid INHERITED one still
normalises silently.** `lane='higgh'` returns `{error, code='invalid_lane', hint}` and
enqueues nothing; the same spelling in `metadata.merge_lane` still becomes `'normal'`.
The asymmetry is the point: an inherited value was written by another actor at another
time and a lane resolution must never be able to FAIL a merge submission, whereas the
argument is live operator intent and silently downgrading a main-health hotfix is exactly
the defect the parameter exists to remove. The caller-supplied check is deliberately NOT
routed through `_normalize_lane`, whose defining behaviour — map anything unrecognised to
`'normal'` — would reproduce that defect one level up; both halves still key on the same
`MERGE_LANES` tuple, so there is one vocabulary and no second normaliser. (This entry is a
dated release note and states the reasoning in full for a reader who has only the release
notes; the LIVE copy every in-tree surface cites is the module docstring of
`escalation/src/escalation/merge_lane_resolution.py`.)

**The parameter is not separately access-gated, because the tool carrying it already is.**
Measured, not assumed: `mcp__escalation__merge_request` appears in exactly ONE agent
role's `allowed_tools` — `roles.py::STEWARD` — which the SDK enforces as a ceiling, so no
rank-and-file agent role can reach the parameter to self-declare urgency. Task 1689's
anti-starvation reservation of `'high'` for the rare, gated hotfix/main-health class is
carried by that existing restriction plus attribution: the resolved lane and the source
that won it are echoed back as `lane`/`lane_source` on both the queued and the attached
submit response, and `get_merge_queue` already shows the lane per queue item. A third key,
`lane_applied`, makes the queued/attached difference machine-branchable: it is `True` on
the queued arm, where the lane rode the enqueued request, and `False` on the attached arm,
where the submission coalesced onto an in-flight entry that keeps its own lane — so a
`lane='high'` hotfix that coalesced cannot read as confirmed high-lane. That echo is
what closes the loop for a caller who passed no argument — without it there was no way to
learn whether the task's own `merge_lane` had been honoured, which is half of why the key
could sit inert unnoticed. It lands on the RESPONSE rather than on the `merge_queued`
event because `merge_queue.py` is frozen by the merge-lane quality PRD's ratchet
(`orchestrator/tests/test_merge_lane_ratchet.py`) against a line/prose/cognitive baseline
that one added line — or one added comment — would break.

Cost is bounded: the submit path's degeneracy probe and the new lane fallback share ONE
memoized task-metadata read, so the count per `merge_request` call is 0 or 1 and 2 is
unreachable; an explicit `lane=` skips it entirely, and a rejected typo pays nothing
because validation is pure and runs before any git or metadata work. The remaining single
read on a no-explicit-lane submission is accepted rather than engineered away — it is
unavoidable if the precedence rule exists at all, and it can degrade a lane to `'normal'`
but never fail a submission. The rule itself lives in a new pure module,
`escalation/src/escalation/merge_lane_resolution.py`, so it is testable without building a
server, a queue, a registry and a fake worker.

**`lane_source` has a fourth value, `'unavailable'` (task 5564).** `lane_source` is one of
`'argument'`, `'task_metadata'`, `'default'` (the task was read and asked for nothing) or
`'unavailable'` (the task-store read failed or timed out, so what the task carries is
unknown). Previously a failed read's `{}` was reported as `'default'`, so a main-health
hotfix relying on `metadata.merge_lane='high'` that was silently downgraded on a degraded
store looked identical to a healthy no-op submission. The lane itself is unchanged —
still `'normal'`, fail-open — only the reported provenance is more honest. The spelling
mirrors `TaskMetadataResult.unavailable`, and the value alone carries the "lane is
`'normal'` BECAUSE the read failed" fact, so no extra response key was added.
`resolve_merge_lane` takes the flag as `metadata_unavailable` and stays pure.

**`merge_lane` is now a Tier-A blessed metadata key**, so `parse_metadata` no longer emits
`code=unknown_key` on every carrier, and `docs/task-authoring.md` §8 states what the key
means and why `'high'` stays reserved. Blessed rather than promoted to a typed
`Literal['normal', 'high']`, despite the vocabulary being closed and tiny — which is the
fork `execution_class` (task 3780) is already recorded in that same §8 as the worked
example for. A `Literal` raises on
every metadata write to an out-of-vocabulary carrier under `direction='write',
enforce=True`, permanently, since terminal tasks are unrepairable under the
`done_provenance` write-authority floor; this task deliberately GROWS the carrier
population via the new parameter, so the form that cannot strand a future carrier is the
conservative one, and blessing can be tightened later where a raising `Literal` cannot be
loosened. The typo the stronger form would have caught is caller intent — and that path is
now guarded where it actually lives. The carrier census at blessing time (four tasks,
measured 2026-08-20) is recorded once, in the frozenset annotation itself, which also
records why the blessing ground here is LOAD-BEARING plus STABLE rather than corpus volume.

#### `consolidate_memories` — one transactional op for folding a duplicate cluster (task 3133)

Replaces the hand-rolled write-then-delete choreography that made consolidation a
**ratchet**: a canonical write plus unordered deletes with no verification nets +1
entry per failed pass, which is how a cluster ends up containing the consolidator's
own prior canonicals. The cure is ordering plus a closure that is CORROBORATED by a
live re-read, never inferred from "the delete call returned ok".

Ordering is the contract, and each step sits where it does because of what its
failure would cost: (1) fail-closed `metadata_patch` authorization, inherited from task
3088's resolver and run unconditionally — reparenting is only discovered after the
canonical exists, so a late denial would abort mid-transaction; (2) argument validation,
pure and free to refuse; (3) the same tool-layer citation gate `delete_memory`
runs, in its non-mutating `scan_only` pre-flight, so a set that cannot be cleared leaves
the corpus byte-identical; (4) the canonical write, before anything destructive; (5)
retained peers tagged, then per supersede read → re-home children → corroborate → delete;
(6) deterministic re-query; (7) tombstone; (8) structured report.

- **Retain-and-tag is the default arm**, ratified at gate 3200. Peers are stamped with
  the cluster's `topic` IN PLACE — never `canonical` (exactly one per project+topic) and
  never `parent_id` — so they keep their Qdrant point ids and every citation, parent
  pointer and supersedes edge already aimed at them stays valid. Retained ids never
  appear in the canonical's `metadata.supersedes`: they were not replaced.
  A peer is first PROVEN not to be a canonical already, and one that is gets refused
  with `RetainedPeerIsCanonical` rather than tagged. Not SETTING `canonical` is not the
  same as ensuring it is unset: the patch is a server-side payload merge, so a peer
  already holding the key would keep it and become a second claimant for
  (project, topic) — invisibly, since `_apply_canonical_uniqueness` runs only on the
  `add_memory` path. Refused rather than demoted, because a prior canonical in the
  retain list is usually what the caller should have put in `supersedes`; an unreadable
  peer fails closed the same way (`RetainCheckFailed`).
- **An id repeated within one arm is refused by name, naming both slots.** Not
  de-duplicated: silently rewriting the caller's set would make the op's own report
  describe a request nobody made — the reason the cross-arm overlap check refuses rather
  than picking an arm, and the reason `normalize_supersedes` never drops a member.
  Tolerating a repeat has three durable consequences, all avoidable for free at
  validation time: the delete arm awaits `delete_memory` TWICE for one record (a second
  `memory_deleted` event and a second WriteJournal row for a record already gone); the
  canonical's durable `metadata.supersedes` KEEPS the repeat, because the step (7)
  narrowing compares SETS and so never fires on a list differing only by duplication;
  `tombstones_written`/`tombstones_expected` BOTH count it while the recon ledger's
  five-part identity collapses the two rows into one, so the pair the envelope advertises
  as its audit-trail proof would overstate the ledger by one; and the single row that
  DOES survive is gutted — `victims_by_id` is keyed by id and reassigned per pass, so the
  repeat's pre-delete capture (running after the first pass already deleted the record)
  misses and overwrites the good capture with `metadata=None, created_at=None`, leaving
  the surviving tombstone stripped of exactly the victim-identity fields that make a dead
  id answerable. The last two are why this is refused rather than tolerated — an INFERRED
  count and a silently gutted audit row, in the op whose whole deliverable is corroborated
  facts.
- **`survivors` is the deliverable.** Computed only from a post-delete `get_memory_by_id`
  per id, so an id whose delete reported success but which still resolves is reported as
  a survivor, and an id whose delete raised but which is genuinely gone is not. Partial
  failure is a RETURNED envelope (`status='partial'` plus `failed_deletes`,
  `retain_failures`, `reparent_failures`), never a raise — `@mcp_tool_errors` would
  flatten an exception and destroy exactly those per-id dispositions.
- **Children are re-homed before their parent dies**, and a re-homing this call cannot
  PROVE complete refuses that delete instead of orphaning. The proof fails on a refused
  patch, on a truncated child listing (its count reads as a floor, "at least N"), or on a
  live post-reparent re-count that is still non-zero. The delete is never forced with
  `cascade=True`, which would destroy the children the re-homing exists to preserve.
  A truncated listing is decided BEFORE the re-homing loop runs, not after: truncation is
  known the instant the listing returns and refuses the delete unconditionally, so
  re-pointing the children that ARE visible first would buy nothing and cost a real write
  each — moving them onto the canonical while their actual parent stays alive and
  un-deleted, splitting that subtree across two live parents, with `reparented` reporting
  the moves exactly like ones that earned a delete. A refusal already determined costs
  zero mutations.
- **The delete arm stamps a task-3041 tombstone** per reaped supersede, carrying the new
  `absorbed_by` reverse pointer and the caller-supplied `run_id` as `deleting_run_id`
  (required whenever `supersedes` is non-empty; a delete that cannot be attributed is
  refused before anything is written). Tombstones are stamped ONLY for CONFIRMED-GONE
  victims — `deleted` minus `survivors` — because a tombstone over a record that still
  resolves would mint a durable audit row asserting a record is gone while it is alive.
  A shortfall is reported via `tombstones_written` / `tombstones_expected` and a WARNING;
  it deliberately does NOT flip `status`, since retrying a completed merge is the very
  ratchet this op ends.
- **The canonical claims only what it actually replaced.** `metadata.supersedes` is
  stamped at write time with the REQUESTED set — the write must precede every delete —
  so on a partial run it would name records that are still live. Step (7) patches it
  DOWN to the corroborated-gone set (the same set the tombstones are stamped for) and
  reports the narrowing as `supersedes_correction`; `canonical_supersedes` always shows
  what the record really carries, including when that patch itself failed. Nothing else
  in the system repairs this field, so an uncorrected claim would persist in the corpus
  pointing readers away from live records.
- **`partial` is not a retry signal, and there is no resume arm.** The op takes no
  existing canonical id, so re-running it for the same (project, topic) writes a SECOND
  canonical — censused but ADMITTED under the shipped warn-mode default, i.e. the very
  ratchet. The partial envelope therefore carries a `hint` with the by-hand recovery
  (fix what the failure lists name, then `delete_memory` per still-listed id, which runs
  the same citation gate and child guard, plus `update_memory` for any untagged peer).
  Related bound, stated rather than widened: "a refused consolidation leaves the corpus
  byte-identical" covers refusals from steps (1)-(4) only. The mutating citation repoint
  runs over the whole delete set right after the canonical write, so an id later refused
  for a non-citation reason has already had its citers rewritten onto the canonical while
  it is still in the corpus. Under `metadata.enforce=True` one shape refuses outright: a
  supersede that is itself the topic's incumbent canonical is still alive when the write
  probes uniqueness, so `CanonicalUniquenessViolation` names it and nothing is deleted —
  demote it (`metadata_patch={'canonical': False}`) and re-run, or leave it out of
  `supersedes`. Under the shipped `enforce=False` default the write proceeds and this
  op's own delete arm reaps the incumbent inside the same call.
- Closure reads are deterministic Qdrant work only (`get_memory_by_id`,
  `get_memories_by_metadata({'topic': T})`); `MemoryService.search` is never called and a
  test pins that negative. Registered in `DISALLOW_MEMORY_WRITES` (hence Stage 3) and in
  the orchestrator's dry-run `_DISALLOWED_TOOLS` in the same change that adds it.
- **No unguarded await after the canonical write.** Every Qdrant call here can propagate
  `TimeoutError` by contract, so each is guarded — otherwise one timeout would flatten the
  whole result to `{'error', 'error_type'}` and destroy the per-id dispositions for
  records already irreversibly gone. That covers the WRITE seams too: `update_memory`
  returns a structured rejection only for `MemoryNotFound` and re-raises every backend
  failure, so both the retain-arm tag and the reparent patch record a raise in the same
  per-id shape as a returned refusal (`retain_failures` / `reparent_failures`). The
  reparent patch matters most: it runs INTERLEAVED with the deletes, so a propagating
  raise would abandon already-deleted supersedes with neither a disposition nor a
  tombstone — un-attributable, i.e. indistinguishable from silent data loss.
- **A failed READ degrades the claim, never the envelope.** Enrichment reads degrade (a
  victim capture that fails still deletes and still tombstones, with `metadata`/
  `created_at` null; a closure scroll that fails reports `topic_members: []` with
  `topic_members_available: false`, so an empty listing is never misread as "this topic
  has no members"). Proof reads FAIL CLOSED (an unreadable child listing or post-reparent
  re-count refuses that delete with `ChildScanFailed` / `ReparentIncomplete` rather than
  reading silence as "no children"). A corroborating read that fails is a third outcome
  in its own `survivor_check_failed` list: the id is claimed neither alive nor gone, it
  is NOT tombstoned, and it makes the op `partial` — unlike a tombstone shortfall, an
  unprovable closure means the deliverable itself is missing.

Explicitly NOT claimed here: topic-cluster auto-seed (task 3135), `update_memory`'s
`_apply_memory_metadata_validation` bypass (task 3523 — this op validates the slug at
entry, bounding but not closing it), and `x_memory_citation_tombstones` on citing tasks
(task 3893 — a different object in a different store). The Stage-1 rewire and the
`recon-stage-*` guard-exemption retirement, listed here as unclaimed when this op
landed, have since landed under task 3134 (below).

### Changed

#### The starvation watchdog fires only on a stuck signal, and now acts on what it finds (task 3821, esc-4851-3)

Read `STARVATION_WATCHDOG` series from before and after this change under different
meanings. Before it, most firings measured backlog depth. The 488/741/915/1171-record
storms were all `skip_count=0`.

**Old behaviour.**
- The clock was an in-memory `first_seen`, stamped from the monotonic clock. A restart or
  a one-tick candidacy gap wiped it, so after every restart the whole backlog was
  stamped as one cohort.
- An `idle_only` gate fired on age alone (`idle_only_secs`, 72h), so that cohort, and
  every low task that later crossed 72h, fired together.
- A firing filed only a level-0 info escalation. It emitted no event and took no action.
- Every alarm advanced the EWA breaker's numerator.

**New behaviour.**
- **Durable eligibility clock.** One wall-clock `eligible_since` anchor per task, stamped
  at first dispatch candidacy, lives in `data/orchestrator/scheduler_eligibility.db`
  (`shared.project_layout.scheduler_eligibility_db`). Restarts and transient gaps keep
  it. Dispatch, leaving `pending`, or going terminal drops it.
- **Every gate needs the age floor AND an in-candidacy stuck signal.** Age alone never
  fires. The gate vocabulary is now `dual`, `lock_refused` and `park_blocked`, and
  `idle_only` is retired:
  - `dual`: top-candidate skips `>= skip_threshold` and age `>= idle_secs`. Unchanged,
    except that it now runs on the durable clock.
  - `lock_refused`: lock refusals `>= skip_threshold` and age `>= idle_only_secs`. A
    refusal is a scan in which the task was refused its locks while a lower-ranked
    candidate dispatched. PSI-deferred and no-winner scans count nothing.
  - `park_blocked`: the task's live park has a module held by another task, and the park
    is at least `park_blocked_age_secs` old (new, default 4h). It takes precedence over
    the other gates and names `blocking_holder` and `blocking_module`.

  The thresholds themselves are unchanged. `idle_secs` and `idle_only_secs` stay
  259200.
- **Corroboration and dedup.** A finding is delivered only if a live `get_statuses`
  read still shows `pending`. Open watchdog escalations are reloaded at startup, so a
  restart neither re-files an alarm nor leaves it unresolved.
- **`starvation_detected` event.** Every delivered firing emits it. The payload carries
  `gate`, `eligible_age_secs`, `skip_count`, `lock_refusals`, `blockers`,
  `auto_pinned`, `pin_order`, `source` and `disposition`. A `park_blocked` firing also
  carries `blocking_holder`, `blocking_module` and `park_age_secs`.
- **Bounded, owned auto-pin.** A `dual` or `lock_refused` firing pins the task at the
  tail of the queue. The pin's override row has `source='starvation_watchdog'` and
  `ttl_until` = fire time + `auto_pin_ttl_secs` (new, default 24h), and it also files a
  level-0 info trail. Watchdog pins are bounded:
  - At most `auto_pin_max_concurrent` (new, default 3) exist at once.
  - A firing past the cap is recorded as `cap_reached` and files no escalation of its
    own. Instead, one level-1 escalation under `__starvation_auto_pin_cap__` names the
    newly capped cohort. A capped task is not marked escalated: it is announced once,
    then pinned (with its level-0 trail) on the first pass that finds a slot free. The
    cap escalation is resolved once no capped task still waits on a slot.
  - An existing operator row is never touched, and that firing is recorded as
    `operator_override`.
  - A watchdog pin is released, whichever process created it, when its task dispatches
    or is seen in any status other than `pending`.

  `park_blocked` takes no pin. It files a level-1 info escalation.
- **`overrides.source`.** The overrides table gains `source TEXT NOT NULL DEFAULT
  'operator'`. Both `OverrideStore` and fused-memory's override tools add the column to
  legacy databases idempotently. Operator writes always take ownership, and
  `get_pin_queue` reports `source`.
- **EWA numerator.** `digest.counts_toward_ewa_numerator` excludes the watchdog's role
  (`orchestrator-starvation-watchdog`). Its alarms still advance the digest gate.

#### Only a pending owner whose dependencies are not known unsatisfied may hold parks (task 6518, esc-6040-7)

**Old behaviour.** Park GC expired a park only when its owner was terminal, missing from
the task read, or blocked by a LOCAL dependency. A blocked, deferred, in-review,
merge-deferred or running owner kept its parks indefinitely, and a cross-project or
delivered-check dependency was never consulted, because park GC ran before the phases
that fill those caches.

**New behaviour.** One owner-state predicate,
`orchestrator/src/orchestrator/scheduler.py::Scheduler._park_hold_refusal`, decides whether
an owner may hold parks, pin reservations included: it must be `pending`, and no
dependency may be known to be unsatisfied. An UNKNOWN dependency (resolver failed,
dependency absent from the resolver's answer, delivered check not evaluated this tick)
keeps the park.

- **New `reservation_expired` reasons**: `not_pending:<status>` (any status other than
  `pending`, terminal excepted), `deps_unsatisfied:external` (the resolver reports a
  cross-project dependency other than `done`, sentinels included) and
  `deps_unsatisfied:delivered_check` (a dependency's delivered check ran and failed).
  `deps_unsatisfied` for a local dependency, `terminal:<status>` and `missing` are
  unchanged. `LIKE 'deps_unsatisfied%'` catches every dependency expiry.
- **Park GC moved** after `external_dep_policy` and `delivered_check_gate` in
  `_TICK_PHASE_ORDER`, with the park-eviction drain still immediately ahead of it, so
  the dependency arm reads this tick's caches. It still runs before `reserve_now` and the
  dispatch loops, and on an idle tick.
- **`request_park_eviction`** is no longer refused (`live_owner`) for an owner park GC
  would expire: the drain evicts it first and emits `reservation_force_evicted`. It is
  refused exactly for the owners park GC keeps.
- **`reserve_now`** on an owner that fails the predicate installs nothing: its flag is
  consumed and the new `reserve_now_refused` event carries `{reason}` in the vocabulary
  above.
- **A released pin head** completes the fairness parks its skips earned only while it
  is still a dispatch candidate that tick, so a blocked or deferred head drops its whole
  footprint instead of re-parking it.
- Dispatch is unchanged: it still treats an unknown dependency as not satisfied. Dispatch
  and park GC read one tri-state dependency predicate,
  `orchestrator/src/orchestrator/dependency_verdict.py::deps_verdict`.

**Operator-visible signal.** `reservation_expired` rows with the new reasons in
`runs.db`, and no fairness `reservation_installed` for a non-pending owner. The design
note is the task 6518 amendment in `plans/scheduler-dispatch-scoring-and-lock-layer-prd.md`
§7.

#### Referent repair defers a degraded target lookup instead of minting off it (task 5191)

When zeta's lookup of a repair target fails, the finding carries
`uuid_lookup_degraded=True` (task 4506). The write-time repair pass (eta) now treats
"could not look" as neither "absent" nor "present". See
`fused-memory/src/fused_memory/services/memory_service.py::MemoryService._repair_edge_findings`
and `::MemoryService._record_referent_repair_pass`.

- **A degraded finding is recorded as `outcome='failed'` and nothing is written.**
  Previously it went through `ensure_entity_node` -> `reassign_edge` and was booked
  `minted=True`. So `nodes_minted` no longer counts backend errors as mints, and the
  whole-set-fallback plausibility guard no longer refuses with a "no node of that name
  exists" reason it could not check.
- **A repair pass with zero repairs and at least one `'failed'` record now leaves the
  per-group storm streak unchanged instead of resetting it.** This changes a rule task
  3672 pinned: a backend blip can no longer disarm an in-progress storm alarm. A
  `'failed'` record still never increments the streak, and a pass that both repaired
  and failed still increments.

#### Task-family census reads each graph once (task 5662)

`maintenance/task_family_census.py` now makes one backend read per graph instead
of one per fragmented family, and the structure that existed only to reconcile
its two reads is gone.

- The per-family `find_entity_nodes_by_name_substring` probe (one un-indexed
  `CONTAINS` scan per fragmented family, 296 of them on the 2026-09-19 sweep) is
  replaced by one group-scoped paged read per graph, the new
  `GraphitiBackend.enumerate_ranked_entity_nodes`. `enumerate_entity_nodes` is
  unchanged (task 5264, decision 7).
- Membership and edge counts now come from the same rows, so `UnconfirmedFamily`
  is unreachable and was deleted, and `FragmentedFamily` now raises `ValueError`
  below two variants. **Output shape change:** the JSON loses top-level
  `total_unconfirmed` and per-graph `unconfirmed`, and the summary line loses its
  `unconfirmed=` token. This supersedes the "two reads disagreeing" paragraph of
  the task-5264 entry above.
- `nodes_scanned` now counts same-group nodes only. A node whose `group_id`
  property names another project (task 2115's leak) is out of the census's
  scope and is counted nowhere in its output. The deleted `unconfirmed` count
  was the census's only trace of such a node. A separate read-only leak
  detector is proposed as follow-up ticket `tkt_0RVQ5JNVSFM3WGVERS1Q2BEHZ0`.
- The survivor ordering is now one structured spec in `graphiti_client.py`,
  `_PROVENANCE_RANK_KEYS`, rendered both as the shared Cypher `ORDER BY`
  (unchanged text) and as the Python sort. A unit test checks the Python sort
  against openCypher's `ORDER BY` semantics. A live-FalkorDB test, run only
  with `-m integration`, checks that the two agree on a real server. A rank
  column whose non-NULL values mix types that Python cannot compare fails that
  graph with `SurvivorRankTypeError`, which names the column and the types.

#### Store preflight refuses an existing-but-empty target, not just a missing one (task 5468)

The seven fused-memory store scripts that preflight their target now refuse an
EMPTY one as well as a missing one: an escalation queue directory with no entries, or
a `tasks.db` holding no tasks. That empty store is exactly the residue a mis-targeted
run leaves behind, because both substrates auto-create themselves. An unreadable
target still fails open. The wrappers are renamed `assert_queue_dir_populated` and
`assert_task_store_populated`, and the general `assert_target_store_exists` is gone.
See `fused-memory/src/fused_memory/utils/target_store_preflight.py`.

#### Pinned tasks earn a pin reservation; reservation events carry `source`; new `pin_blocked` (task 6040)

**Old behaviour.** A pinned task that failed `try_acquire` was skipped silently. It
earned no reservation, accrued no skip count and emitted no event. Every module that
freed up could be taken by whichever task scored next, so a pin on a hot file could
starve indefinitely. Task 3659 is the replay: pinned, behind a holder on one module and
a critical fairness park on it, while a medium task took its other module.

**New behaviour.**

- **Pin reservation.** The lowest-`pin_order` pins that are pinned, present, eligible,
  not landed-outbox gated, not deterministic and lock-blocked are HEADS. At most
  `pin_reservation_max_active` of them exist. A head reserves its current module set
  on the ordinary park stacks, at a pin rank band that sits above every priority tier
  and is ordered by `pin_order`. It installs inline in the pin loop, so a later pin or
  scored candidate in the same tick cannot take a module the head is waiting for. It
  shadows any fairness park, critical included, and restores it when used or released.
  The pin owner's own fairness park on a module stays beneath its pin reservation, so a
  release by the pin phase leaves that park exactly where it was; an owner whose skip
  count has reached its tier's threshold also completes, at release, the fairness parks
  the pin reservation had made redundant. It never preempts a HELD lock. A dispatch
  consumes it, and EASY-backfill borrows through it as through a fairness park. It is
  derived state, so the first tick after a restart rebuilds it. A pin still accrues no
  skip count from the pin loop.
- **`data.source` on every `reservation_*` event**: `'pin'` or `'fairness'`, derived
  from the park's rank. `reserve_now` parks read `'fairness'`. This is the only new key
  on `reservation_used`, `reservation_restored`, `reservation_expired`,
  `reservation_force_evicted` and `reservation_force_evict_refused`. Pin-sourced
  `reservation_installed`, `reservation_shadowed` and `reservation_install_blocked`
  carry `pin_order` IN PLACE OF the tier fields `priority` / `preempted_by_priority`:
  a pin rank lies above every tier, so the owner's tier would misdescribe it. On
  `reservation_restored`, `source` is that of the restored entries themselves.
- **New `reservation_expired` reasons** for releases decided in the pin phase:
  `unpinned`, `gated`, `ineligible`, `deterministic`, `pin_displaced` (outranked by a
  lower `pin_order` or past the cap) and `pin_reservations_disabled`. These remove only
  the owner's pin entries. Terminal, missing and deps-unsatisfied pins are released by
  park GC with its existing reasons, which remove every park the owner holds.
- **New `pin_blocked` event**, payload `{task_id, pin_order, head, blockers: [{module,
  owner, kind: held|parked}]}`. The blockers are read before the head's own
  reservation installs. It fires when a pin becomes blocked, then at most once per
  `pin_blocked_emit_interval_secs` while it stays blocked. Dispatching or leaving the
  pin queue resets it, and a PSI-held tick neither emits nor resets it.
- **New snapshot key `pin_reservations`**, `{task_id: {modules, installed_at}}`, in
  `get_state_snapshot()` and `scheduler_state.json` (so `get_scheduler_state` too).
  `parks` still reports every active top, pin owners included.
- **Three green-tier knobs**, hot-reloadable and read at tick time:
  `pin_reservations_enabled` (default `true`), `pin_reservation_max_active` (default
  `1`, `ge=1`) and `pin_blocked_emit_interval_secs` (default `3600`). The kill switch
  restores the pre-change pin loop: no reservation, no `pin_blocked`, and leftover pin
  reservations are released once with reason `pin_reservations_disabled`.

The design rationale is the annotation to
`plans/scheduler-dispatch-scoring-and-lock-layer-prd.md` §7 and the module docstring of
`orchestrator/src/orchestrator/pin_reservation.py`.

**Migration for historical series.** Consumers filtering `reservation_installed` (or any
`reservation_*` event) should add `json_extract(data, '$.source') = 'fairness'` to keep
post-change series comparable with pre-change ones. Pre-change rows carry no `source`,
and all of them are fairness. The change boundary is this task's merge commit.

#### The plan-target drop-guard judges the tip the merge commit merged, not the submitted worktree's HEAD (task 4956)

- **Plan-target drop-guard** — before: the guard took the task's HEAD from the submitted
  worktree. A worktree left on a foreign commit (a recycled lane, or a resubmit passing a
  checkout on main) made it cite files the branch never owned, against a speculative base
  that predated them. After: it reads the merge commit's second parent, the tip
  `GitOps.merge_to_main` actually merged, and fails open with a WARNING when there is
  none. Measured: reify task 6249 / `mr-f09b27f5`. Replaying the guard with task_head
  `995f13fd` (main just after a sibling landed) against the speculative base `433ebac3`
  reproduces exactly the two cited files; the true branch tip `238c380e` yields none.

**Operator consequence.** A `Merge commit is missing plan target files` block that cites
paths outside the task's `metadata.files` is no longer expected. Before this fix, the
correct response to one was to resubmit unchanged.

#### `consolidate_memories` lists its closure as `{id, canonical}` rows, and its step contract now numbers authorization first (task 5275)

- **Projection (wire-visible).** `topic_members` rows lose `content`, `created_at` and
  `metadata`; the ids and the `topic_members_total` / `topic_members_truncated` /
  `topic_members_available` qualifiers are unchanged. The envelope is the only record of
  an irreversible multi-delete, and 200 raw rows could exceed the ~62 KB documented-safe
  MCP response, which would lose every per-id disposition for records already gone. The
  projection lives in `server/consolidation.py::build_consolidation_result`, so the
  `execute_retain_consolidation` envelope gets it too; the topic-guard seed still reads
  the full closure rows.
- **Order.** The docs now match the code: (1) authorize, then (2) validate. Reordering
  the code instead was rejected because auth-first is the repo-wide posture
  (`update_memory`, `apply_retain_arm`). A test pins that an unauthorized caller with
  malformed arguments gets `Mem0UpdateNotAuthorized`, not `ValidationError`.

#### Fairness parks: `reservation_installed` never empty; new `reservation_install_blocked`; parks settled on every dispatch (task 5308)

**Old behaviour.** An install attempt that parked zero modules — every requested module
blocked by a same-or-higher-tier foreign park (INV-3) — still emitted
`reservation_installed` with `data.modules == []`. Those no-ops were **62% (DF) and 82%
(reify)** of all `reservation_installed` rows
(`plans/evidence/scheduler-scoring-2026-08-06/PARKING_MODEL_REPORT.md` §0 item 4). A
partial install was never completed: once an owner held any park, the `has_parks` guard
stopped every further attempt, so the modules it missed stayed unparked for the rest of
the episode.

**New behaviour.**

- `reservation_installed` fires only when an attempt NEWLY parked at least one module,
  and `data.modules` is that increment. A passed-over top past its skip threshold now
  re-attempts its remainder — every module it has not parked yet — on each qualifying
  skip, so one park episode can emit several rows: the initial install, then completions.
- New `reservation_install_blocked` event, payload `{requested, installed, blocked,
  attempts, skip_count, priority}`, emitted whenever an attempt parked fewer modules than
  it requested. Empty and partial installs are one signal. It is rate-limited to
  `attempts` in {1, 10, 100, 1000, 10000} on the owner's consecutive blocked-attempt
  streak; the attempt itself is not rate-limited.
- `reservation_used` is now also emitted for pin-loop and non-top scored dispatches.
  Those tasks' parks were previously kept while running and cleared silently at release,
  so `reservation_used` counts rise.
- reserve_now installs at the effective (boosted or inherited) tier, and `install_parks`
  never duplicates an owner's existing entry. An owner's lower-tier entry is re-ranked in
  place (and reported in `reserve_now_consumed`'s `data.modules`) unless a same-or-higher
  tier top blocks it; an entry is never downgraded. The skip-driven completion rule
  fills only unparked modules and does not re-rank.

**Migration for historical series.** Count pre-change real installs with
`json_array_length(json_extract(data, '$.modules')) > 0`; measure the install live-lock
after the change from `reservation_install_blocked`. The change boundary is this task's
merge commit. Audit: zero in-repo consumers filter `reservation_installed` — the only
references are the `event_store.py` enum, the scheduler producer, tests and `plans/`
docs.

#### The referent write path is finished: registry wiring, `.ambiguous` on the wire, and a pure verification layer (task 5262)

**The wire blob gained a third key, `'ambiguous'`, and `_decode_referents` now returns
three values.** Strictly additive, exactly as adding `'referents'` was: no
`payload_version`, no unknown-operation guard, no migration. An old consumer draining a
new row ignores one more unknown key; a new consumer draining an old two-key row finds
`'ambiguous'` absent, which decodes to `None` — the load-bearing sentinel meaning "the
producer did not tell us", distinct from `()` meaning "the producer told us: nothing was
ambiguous". `.conflicts` remains dropped, and that is a decision rather than an omission:
a conflict is a property of what the CALLER declared versus what the prose says, and the
verifier asks a different question. All-or-nothing degradation extends to the new key —
any unreadable element in either list degrades the whole blob, never a good `refs` beside
a dropped `ambiguous`.

**The verifier now reads the producer's ambiguity set OFF THE WIRE instead of re-deriving
it.** That re-derivation was a SECOND SCAN SITE — the INV-5 lockstep duplication
`canonical_labels` exists to prevent — and it was sound only while both scans were
parameterized identically. Producer narrowing (below) ends that: the producer scans at
ENQUEUE, the verifier runs at DEQUEUE on the far side of a durable SQLite queue, and a
restart with a changed `DASHBOARD_KNOWN_PROJECT_ROOTS` between them would desynchronize
the two sets silently — handing an AMBIGUOUS endpoint to the repair path as an
instruction, which is destructive edge surgery onto the wrong node. Threading the RESULT
rather than the INPUT makes the two sets incapable of disagreeing at all, which is
strictly stronger than narrowing both in lockstep. The fallback re-derivation survives for
legacy rows only, and is PERMISSIVE on purpose: a payload with no `'ambiguous'` key was
enqueued by pre-change code whose producer scanned permissively, so only a permissive
re-derivation reproduces it.

**`resolve_referents` gained `known_project_ids`, wired from
`MemoryService._known_projects` at all three producer call sites** (`add_episode`,
`add_memory`, `replay_from_store`), so junk qualifiers — `localhost:6379`, `INFO:1234`,
`redis:6379` — no longer mint referents. Measured over 3,229 real episode bodies (task
5262's corpus study): 91.14% unchanged, 6.81% narrowed, and the 2.01% that narrowing
would have PROMOTED are now held back, with all 26 genuine in-registry foreign refs
preserved. That last 2.01% is why narrowing is now STRICTLY SUBTRACTIVE in `scan_content`:
the allowlist `continue` fired inside the qualified-ref loop, so a dropped junk qualifier
never reached the candidate set and the ambiguity contest it created vanished with it —
promoting the bare number it had been suppressing out of `.ambiguous` and into `.refs`.
The contest is now decided against the PERMISSIVE candidate set while the emitted refs
stay narrowed, so the dropped candidate leaves the output entirely and only its contest
survives. Narrowing can therefore only ever remove a referent, never add one — an episode
that produces no referent set today, which every consumer no-ops on, can no longer become
one a repair path acts on. `set_known_projects` now logs one structured INFO line naming
the project count and whether narrowing is consequently `active` or `permissive`; the
permissive arm is logged too, because `MemoryService` is constructed before
`build_known_projects_map` runs and that window is otherwise invisible.

**The per-edge cited-fact scan stays PERMISSIVE — now a deliberate asymmetry rather than a
shared default.** It asks whether an edge's FACT names the node the edge landed on, and a
citation is evidence whether or not the factory knows that project; narrowing it would
drop the citation and turn a true negative into a false pairing finding. The
`server/entities_gate.py` call also stays permissive: the gate holds no registry, and it
rejects on CONFLICT and never on absence, so narrowing there could only subtract
rejections it currently makes.

**The pure verification policy/record layer moved to `utils/referent_verification.py` with
zero behaviour change** — `REFERENT_CHECKS`, `REFERENT_FINDING_AXES`, `ReferentFinding`,
`ReferentStats`, `_candidate_pool`, `_candidate_targets` and their siblings, re-imported by
`memory_service` so the check vocabulary `MemoryService.__init__` seeds its counters from
still lives at exactly one site. `_verify_episode_referents` — the behaviour — deliberately
stays in `memory_service.py`.

**Workstream D of this task required no work.** Deferring the per-edge fact scan until an
endpoint parses as a task label had already landed as commit `d266471409` under task
4506's A3 — the two were separate filings of the same esc-3671-1 suggestion. Noted so a
reader diffing the task description against the change set does not read it as an omission.

#### Both of `merge_gates.py`'s `--no-renames` diff gates are now rename-aware (task 5342)

**Behaviour change, two sites plus a message.** Both gates built a path-string set
operation on top of `--no-renames` diffs, which split a rename into two unrelated
strings. Each therefore read a *relocation* as a *disappearance* and blocked a merge
that had dropped nothing. The two sites need rename resolution on OPPOSITE ranges — the
branch side and the merge side — so both now go through one shared `_rename_pairs`
primitive (a single `git diff -M --name-status`, parsed with the tab-split idiom
`_rename_pair_for` already used), leaving the module with exactly one way to ask git
what was renamed between two trees.

- **Post-merge equivalence gate** — before: a branch-touched path was compared unless
  main touched *that exact path*. After: a path whose rename **source** main touched
  becomes a *candidate* for exclusion, and is excluded only once the branch's own delta
  is verified present in the merged blob. So relocating a file main concurrently edited
  at the old path no longer produces a false `Conflict resolution likely dropped or
  rewrote work` (measured: reify task 5694, merge `d1d857f43545`, esc-5694-5).
- **Plan-target drop-guard** — before: every apparently-dropped path the branch had
  changed was flagged. After: a path that is a rename **source** between task HEAD and
  the merge commit becomes a *candidate*, excluded only once the same content check
  confirms the branch's work is at the new name. So a sibling relocating a file the
  branch *modified* no longer produces a false `Merge commit is missing plan target
  files` (measured: reify esc-6436-4).

The content check is one shared primitive used by both gates, gathering evidence in
three ascending steps. First the merged path must **resolve to a blob** at all. Then, if
the merged blob is **byte-identical** to the one the branch produced (`git diff --quiet`
between the two blob revisions — it prints nothing, so it answers even for a payload
that cannot be decoded), the branch's content landed verbatim and nothing need be read. Only otherwise — main edited the same content on top —
is the branch's delta diffed blob-to-blob (`git diff <base>:<old> <after_rev>:<after_path>`)
and reverse-applied against the merged blob with `git apply --check -R`.

The existence step is load-bearing and comes first for a reason a later step cannot
cover: a **pure relocation**'s delta is *empty*, and an empty patch reverse-applies
against anything — including a resolution that deleted the file outright. On the
equivalence gate both halves of such a rename are otherwise invisible (the source is
discarded by the `main_touched` arm, the target by the suppression arm), so without it
the compare set is empty and the gate passes a merge that destroyed the branch's work.
Existence is the whole of a pure relocation's claim, so it is the whole of what is
checked there.

**A rename pair is not, by itself, evidence the work survived.** Git pairs renames at
~50% similarity, so a resolution that relocates a file and *discards* the branch's edit
still pairs (measured `R095`) — suppressing on the bare pair would turn both gates into
silent work-loss holes, and neither gate backstops the other on this case. Hence the
content check, and hence two deliberately *different* error directions: an unreadable
**rename map** fails **open** (uniform with each gate's four existing `rc != 0` arms —
the gate cannot tell a rename from a drop at all, so it degrades), while an unverifiable
**content probe** declines to suppress, falling back to pre-change flagging, which by
construction cannot introduce a false block relative to main. The probe is conservative
in the same direction throughout: `git apply` matches context with no fuzz, so a
main-side edit inside the branch hunk's context lines flags rather than silently passes.

**A binary payload must not take either gate out of that error model.** `git_ops._run`
decodes stdout as strict UTF-8, so reading a merged blob that is binary — or text in a
legacy encoding — raises `UnicodeDecodeError`, and neither gate catches it:
`classify_and_merge` re-raises after cleaning up the merge worktree, so the merge would
die with a traceback instead of failing open OR keeping the flag. The OID step settles
the common case without reading anything (a binary file only the branch touched
suppresses on identity), and the read that remains is guarded and flags. An earlier
draft of this entry claimed binary files "produce a patch `git apply` will not take" —
that was wrong: control never reached `git apply`.

`-C` is deliberately not passed, since a copy leaves its source in place. All five
pre-existing diffs are byte-identical; `--no-renames` on the equivalence gate's
main-touched diff is in fact load-bearing in the new design, because main's own rename
must stay decomposed for its source to appear in the set the branch's rename sources are
looked up in.

When a suppression fires, each gate logs one INFO naming the pairs and recording that the
content was verified at the new name, so a gate that passes says *why*. The complementary case — a block that survives rename
resolution — now names its triage command **and its direction**
(`git diff <tip12> <advanced12> -- <path>`, branch tip first) plus the `git log --follow`
a relocated path requires; reading that diff backwards, and a `--follow`-less history
that looked empty, are what steered the esc-5694-5 RCA to the opposite of the truth.

The merge-lane ratchet baseline is regenerated accordingly. `merge_gates.py`'s
`cognitive`/`lines`/`prose_lines` rise — the earned cost of the new behaviour, the content
probe and their docstrings. Extracting the adapters rather than inlining them actually
*lowered* both host functions (`_check_post_merge_equivalence` 25→24,
`_check_plan_targets_in_tree` 16→15), and the four new keys land at 5/8/11/11 against the
cognitive-15 new-key ceiling. The existence and byte-identity steps then take
`_branch_delta_survives` 5→10 — still inside that ceiling, and the smallest shape that
closes both holes: identity is asked with `git diff --quiet` rather than a pair of
`rev-parse` reads precisely so it costs one branch instead of two.

#### Stage 1 folds through `consolidate_memories`, and the `recon-stage-*` write exemption is retired (task 3134)

**Behaviour change, two sites.** Task 3133 shipped the op; this is the leaf that makes
the consolidator actually USE it and removes the write-path exemption that existed only
because it did not.

**The Stage-1 (`memory_consolidator`) prompt now advertises the op and directs folds
through it.** `mcp__fused-memory__consolidate_memories` is listed in `## Available
Tools` — the stage always HELD it (`STAGE1_DISALLOWED` never folds
`DISALLOW_MEMORY_WRITES`), but `--disallowed-tools` omits a denied tool from the agent's
listing rather than rejecting the call, so a held-but-unadvertised op is
indistinguishable from inside the stage from one it does not have. A new `## Executing a
Cluster Fold` section carries what a caller cannot succeed without: the two id arms
(`supersedes` deletes, `retain` tags in place), the REQUIRED `topic` — a positional
parameter, so a fold cannot mint an unstamped canonical and the vocabulary stamping stops
being a step a prompt can forget — the ordering (validate → authorize → `scan_only`
citation pre-flight → WRITE THE CANONICAL → tag peers → delete each supersede, with the
byte-identical guarantee stated honestly as covering only the first four steps),
`survivors` / `survivor_check_failed` as the corroborated closure signal, the no-resume
rule (`'partial'` is not a retry signal — a second call for the same (project, topic)
writes a SECOND canonical, which is the ratchet the op exists to end), and `run_id` as
the DELETING run rather than the victims' own. The TARGET END STATE brief from task
3112's `## Consolidation Gate` is CROSS-REFERENCED, never restated — a second normative
copy inside one assembled prompt is resolved arbitrarily by the reader. The shared
`STALE_KNOWLEDGE_ANNOTATION_NORM` (which renders verbatim into BOTH stage prompts) had
clause (d) rewritten for the same reason: it prescribed the hand-rolled amend-then-delete
choreography for a multi-record cluster, and now names the op, while KEEPING that
sequence for the two cases it is still right for — superseding a SINGLE record (where
`update_memory` preserves the survivor's id) and hand-finishing a `partial`.

**The `recon-stage-*` exemption is retired at BOTH write sites.** Previously a
`recon-stage-*` `agent_id` skipped the `add_memory` near-duplicate guards (cosine
near-duplicate, known-topic-cluster and sufficient-phrase) AND was force-stored by
`write_triage` without a retrieval round-trip. Both are gone: a recon-stage caller is now
soft-blocked exactly like anyone else where the guards are live
(`ProceduralKnowledgeNearDuplicateWriteRejected` /
`ProceduralKnowledgeKnownTopicClusterWriteRejected`), and ROUTED by band exactly like
anyone else where `write_triage.enabled` is on. The exemption's stated premise — a merged
canonical necessarily resembles the duplicates it replaces, with no ordering guarantee
that those duplicates are deleted first — is precisely what `consolidate_memories`
supplies, so it no longer holds. **The sanctioned path is unaffected**: the op writes its
canonical through `memory_service.add_memory`, the SERVICE method, not the guarded MCP
`add_memory` tool where the guard block lives, so it never meets that guard at all. The
retirement redirects Stage 1 onto the op rather than blocking it there too, and that
property is regression-pinned. The prompt states the consequence for the stage in the
same change: a soft-block is a SIGNAL that the cluster already exists — fold it, or amend
the incumbent in place — and NOT an occasion for a reflexive
`metadata={'allow_near_duplicate': True}`, which is how the cluster grew.

**Stage 1's delete discipline now teaches the post-3624 citation gate.** The gate is a
property of the RECORD, not of who is deleting, so it binds every caller — the prompt
said nothing about it, leaving a Stage-1 agent facing a plain drop with no stated way
forward. `metadata={'allow_dangling_citations': True}` is named as the ONE sanctioned
bypass, with the rules the server actually enforces: only the literal boolean `True`
counts (a truthy `'yes'`/`1`/`'true'` is IGNORED and the refusal stands), it is scoped to
a PLAIN DROP where nothing replaces the entry and `replacement_memory_id` cannot express
that, it is recorded at WARNING with every stranded citer named, and it is an
individually-reasoned decision per delete rather than a loop default. It is explicitly
WRONG for a consolidation, which has a survivor by definition and must name it —
`consolidate_memories` exposes no such escape at all, because its canonical IS the
repoint target by construction.

#### `related_tasks` blessed into Tier-A, and every Tier-B canonical key is now machine-checked (task 4303)

`related_tasks` was the **largest single `unknown_key` contributor in the
corpus** — and, unusually, the *canonical* Tier-B spelling that
`docs/task-authoring.md` §8 tells authors to migrate **toward**. So an author
who followed the documentation exactly still minted a census line, and the
drift signal could not distinguish "used a deprecated alias" from "used the
canonical spelling". It was the sole violation of an invariant the Tier-B
table already depended on: measured on the base tree, `prd_path`,
`prd_task_label`, `invariants` and `source_finding_id` — every other key in
the table's Canonical column — were already blessed.

**The reader trace came back NEGATIVE, and the key is blessed anyway. This is
the fact most likely to be misread later, so it is stated plainly.** There is
no code reader, no code writer, and `git log -S` across `orchestrator/src`,
`fused-memory/src`, `escalation/src`, `shared/src`, `dashboard`, `scripts`,
`hooks`, `skills` and `.claude` shows the key has **never existed in code** in
this repo's history. Unlike `related_memory_ids`, no live prompt instructs it
either — the empirical writer is an LLM prose convention. The blessing rests on
the **`esc-3796-1` corpus-dominance precedent**, under which the
finding-provenance family is Tier-A with no reader and no writer because *the
corpus is the usage*; `source_finding_id` was blessed at 120 tasks, this key at
469. A future reader who greps for a writer, finds none, and prunes the entry
as dead would be wrong.

**Retirement was measured, not assumed, to be impossible today.** 326 of the
469 carriers (69.5%) hold `done_provenance` and are unwritable under the
presence-only write-authority floor until task 3777 lands. Sweeping only the
writable ~30% is exactly the "fifth of the benefit" vocabulary fork §8 already
rules out for task 4302 — so retiring would have converted this task into a
block on 3777 while leaving live authoring guidance inverted for four spellings
in the meantime. Typing was ruled out on the same grounds that decided
`execution_class`: the corpus values are heterogeneous (432 list, 37 bare str),
so a `list[str]` field would raise on every metadata write to those 37 under
`direction='write', enforce=True`, permanently.

**A new structural guard closes the class of bug, not just this instance.**
`tests/scripts/test_task_authoring_tier_b_canonical_keys.py` pins the general
invariant *every key in the Tier-B Canonical column is Tier-A blessed*, so a
future table row whose canonical is unblessed fails the suite instead of
silently recreating this defect. It is a new file rather than an extension of
`test_task_authoring_blessed_keys_drift.py`, whose docstring explicitly forbids
extending that guard to the surrounding prose. Non-vacuity was measured by
hand, since its own RED was scaffolding-shaped: removing `'related_tasks'` from
the frozenset makes it fail naming the key.

**Two coverage holes in that guard were then closed, both falsified by hand.**
(1) The row filter keeps any row with a backtick *anywhere* in it, but names are
read out of the first cell only — so a row whose Canonical cell was written as
bare prose passed the filter, contributed zero names and was **silently
unpinned**. Measured on the live document: rewriting the real ``| `invariants` |
`inv` |`` row as `| the invariants key | `inv` |` left the guard reporting
**11 passed**; with the new per-row assertion the same edit fails **3 tests**
naming the offending row. That is the identical silent-narrowing shape as the
`` ` + ` ``-joined cell the file already guards against — one loses a key, this
lost a whole row. (2) The parser suite exercised only `direction='read'` with a
list value, so the **bless-not-type** ruling — which rests entirely on 37 corpus
carriers holding a bare `str` — was defended by prose alone. A parametrized
write leg now pins both shapes under `direction='write', enforce=True`, asserting
neither raises *and* neither is coerced. Falsified by adding
`related_tasks: list[str]` to `TaskMetadata`: exactly one case failed,
`[bare_str_value]`, with `Input should be a valid list [input_value='task-1']`,
while `[list_value]` stayed green. Neither mutation was committed.

**Deliberately deferred:** the marker-span extraction (`begin`/`end` counting,
inversion check, slice) is now duplicated between this guard and
`tests/scripts/test_task_authoring_blessed_keys_drift.py`. Extracting it to a
shared helper is only worth doing if *both* callers migrate, and the task-3780
guard is outside this task's lock set, so it is filed as follow-up rather than
half-done here.

The frozenset header comment's `related_task*` **wildcard** is narrowed to the
three literal aliases. It went false the moment the key was blessed, and was
independently hazardous: the glob sweeps in `related_task_ids`, a different key
— memory metadata, not task metadata — with a live reader in
`fused-memory/scripts/audit_duplicate_memories.py`.

**This does NOT empty the census, and should not be read as if it had.**
Measured before and after against the live store (4748 dict-metadata tasks,
2026-08-31): **1516 tasks → 1215** carrying at least one unknown key, **3130 →
2661** warning lines, **1028 → 1027** distinct spellings. The blessing removes
469 warning *lines* but clears only **301 tasks entirely**, because most
carriers also hold other unknown keys. `related_tasks` is now absent from the
census; the new #1 contributor is `merge_first_enqueued_at` at 209. The
remaining tail is deliberately left warning as a drift signal.

**`delivered_checks` (313 in a raw census) was investigated and is a
non-finding** — a measurement artifact, not a leak, and no code changed. It is
a registered submodel (`shared/src/shared/capability_manifest.py`) whose
registration is an **import-order side effect**, so a standalone script that
never imported `shared.capability_manifest` counts it as unknown. The live
write path does reach the registration, so no real write emits the warning.
Recorded in §8 with the operational corollary: import the submodel
registrations before running a task-metadata census, or you will measure
phantom leaks.

**Operator note:**
`fused-memory/scripts/migrate_task_metadata_to_x_namespace.py` now **refuses**
`related_tasks` as a Tier-A blessed key (`--force` overrides) — verified by
hand. That closes the retirement path in code, not merely in prose.

The historical task-4372 entry below, which reads "The largest single
contributor is `related_tasks` at 445 tasks — which is the *canonical* Tier-B
spelling, not drift", is left as written: it was true when written and is the
record of how this task was found. This entry supersedes it.

#### `execution_class` blessed into Tier-A, and the Tier-A listing is now machine-checked (task 3780)

**Two changes, and the second matters more than the first.**

**`execution_class` is now a Tier-A blessed metadata key.** It had eight
production read sites across seven modules — `execution_class_guard`,
`operational_routing_guard` (which coerces `operational`/`decision` to
`task_kind='deterministic'` + `always_escalates`, a real dispatch consequence),
`routing_intent_guard`, `operational_suggestion_guard`,
`operational_ask_registry`, the `task_interceptor` gate-marker set and the task
curator's decision-cache key — while still emitting `code=unknown_key` on every
read. Measured 2026-08-18: **336 of 4204 dict-metadata tasks carry it**
(`code_tdd` 196, `operational` 126, `decision` 12, `implementation` 2), so that
is 336 census lines removed.

Blessed rather than promoted to a typed `Literal`, despite `EXECUTION_CLASSES`
looking like a closed vocabulary. Its validity rule is conditional on
recon-stage caller identity, which no pydantic field validator can see; and the
vocabulary is not closed in the data — tasks 3623/3624 carry `'implementation'`,
and both are `done` carrying `done_provenance`, so a `Literal` would raise on
every metadata write to them and they stay unrepairable until task 3777 lands.
That acceptance is now pinned by a test, so the constraint cannot be silently
re-tightened into a stranding bug. `docs/task-authoring.md` §8 "Promoting a
convention" records the generalised rule.

**`docs/task-authoring.md` §8's Tier-A listing is now pinned to the frozenset**
by `tests/scripts/test_task_authoring_blessed_keys_drift.py`, anchored on a
`tier-a-blessed-keys-mirror` marker pair. This is the structural half. The
listing is what a task author reads before deciding whether a key they are about
to write will manufacture census noise, and nothing kept it in step with the
code. The failure is measured, not hypothetical: task 4372 blessed two keys the
day before, then mirrored them into the doc by hand in a *separate* follow-up
commit whose own message names the hazard — "hand-maintained prose with no sync
test, so it drifts silently if not mirrored by hand". Under-listing is the
dangerous direction: an author sees a blessed key absent, concludes it is
unblessed, and either `x_`-renames a machine-written key — forking the
vocabulary against every sibling task and blinding its live reader — or files a
redundant blessing task. The same file's frozenset header comment had meanwhile
gone stale across two blessings, claiming 39 keys against 42; that count is now
dropped rather than re-derived, since a hand-maintained denominator needs a hand
re-count on every future blessing.

**This does NOT empty the census, and should not be read as if it had.**
Re-measured after the change: **1622 tasks still carry at least one unknown
key** (down from 1688 — the blessing removes 336 warning *lines* but clears only
66 tasks entirely, because most carry other unknown keys too), spread across
**975 distinct spellings**, 725 of which appear on exactly one task. The largest
single contributor is `related_tasks` at 445 tasks — which is the *canonical*
Tier-B spelling, not drift. Blessing one key does not move that number much, and
the remaining tail is deliberately left warning as a drift signal.

Also splits out the corpus `x_` sweep that this task originally carried, as task
4302: 23 of its 29 target tasks carry `done_provenance` and are unwritable until
task 3777 lands, and sweeping only the 6 writable ones would fork the vocabulary
for a fifth of the benefit. §8's Known-gaps table is re-pointed and re-measured
accordingly; the `execution_class` row there is now closed.

#### `migrate_task_metadata_to_x_namespace.py`: a snapshot per run, and a recovery pointer on every post-write exit (task 4125)

**Behaviour change, operator-visible.** Two changes to the pre-write snapshot
`--apply` takes, and one to what a failed run tells you.

**The default `--backup-path` is now stamped per run** —
`/tmp/task-<id>-metadata-before-<UTC-stamp>.json` (`%Y%m%dT%H%M%SZ`, the stamp
the rest of the repo already uses) rather than one fixed
`/tmp/task-<id>-metadata-before.json`. It is resolved at write time, so a dry
run now prints that shape and `(resolved at write time)` instead of a concrete
name the later `--apply` — running in a different second — would never write. `docs/task-authoring.md` §8 prescribes a
mechanical per-task re-run of this script with different `--keys`, and under
the fixed path run 2 wrote its already-partially-migrated row straight over run
1's TRUE pre-migration row — silently destroying the one artifact the SAFETY
section exists to produce, at the only moment it is wanted.

**`write_backup` now REFUSES an occupied path** instead of overwriting it (an
exclusive create, so the existence check and the create are one atomic
operation with no window for a concurrent run). This is the behaviour change to
flag: an operator reusing an explicit `--backup-path` across runs now gets the
run refused — `FileExistsError`, which the existing `except OSError` turns into
"Refusing to write without a recoverable snapshot" and exit 1 *before*
`update_task` is called — where previously the earlier snapshot was lost with
no sign. Move the file aside, or pass a different `--backup-path`. A collision
on the *default* path (only reachable from two `--apply` runs inside one
second) is not an operator error and does not abort: the run steps aside to
`...-2.json`. The create is exclusive either way, so no existing snapshot is
ever replaced.

**Every exit that leaves the stored row unverified now names that snapshot** —
the read-back that crashed, and the write call that never returned. Both used
to unwind out of `main_async` as a bare stack trace: `_fetch_task` on an
unexpected payload (or `_coerce_metadata` on a non-dict blob), and — the
likelier one in practice — a transport timeout on the `update_task` POST
itself, where the client is an `httpx.AsyncClient(timeout=30.0)` and the
payload is a whole-blob replace of a row that runs to tens of KB, so no reply
means no way to tell landed from lost. The recovery pointer was printed only on
the reported-drift exit, so it was absent from exactly the paths where the
operator has least to go on. The sentence now has a single source
(`recovery_pointer`) that every such exit prints verbatim, and the traceback is
kept and printed first: the diagnosis is not traded for the instruction. An
explicit server REJECTION is deliberately excluded — the server replied and
refused, nothing committed, and there is nothing to recover.

Extends the SAFETY section added with the script itself in task 3697 (below).

#### `record_mem0_deletion_tombstone(s)` gained an optional `absorbed_by` keyword (task 3133)

Additive and keyword-only, defaulting to `None`. It records the surviving canonical id
that absorbed a victim — the REVERSE pointer, which is what makes "where did its content
go?" answerable from the DEAD id alone (the recon-gate-165 audit dead-end: the survivor
carried a forward `consolidated_from`, but probing the victim returned `{'found': false}`
with no tombstone at all). Written as a top-level payload field rather than through
`victim_metadata`, whose `_VICTIM_IDENTITY_KEYS` projection is deliberately what the
VICTIM recorded about itself. The two existing GC/trim sweeps absorb nothing, need no
edit, and now write `absorbed_by: None` — present, not omitted, so absence reads as
"nothing absorbed it" rather than "this row predates the field".

#### `update_memory`'s default allowlists now admit `curator-` on both arms (esc-3524-1)

**Behaviour change, operator-visible.** `Mem0UpdateConfig`'s
`content_amend_allowed_agent_prefixes` and `metadata_patch_allowed_agent_prefixes`
default to `['recon-stage-', 'curator-']` instead of `['recon-stage-']`. The
`curator-` prefix is the dedicated opt-in identity for the interactive
memory-consolidation sitting (`skills/curate-fused-memories`), granted both arms
by Leo's ruling (b) on esc-3524-1 (2026-08-11) and promoted from a per-machine
`config.yaml` override to an all-deployments schema default on 2026-08-12 — the
sitting skill does not work without it. `config.yaml`'s `mem0_update:` block is
fully commented out again; the premise tripwire in
`test_recon_amend_tool_advertisement.py` (which fired on the 2026-08-11 override
commit `65b011ed8c` and turned main red) is re-armed: it still fails on any
active YAML override of these leaves. No recon-stage capability changed;
`agent_id` remains self-reported (a misuse deterrent, not a security boundary).

#### `delete_memory`'s citation gate now applies to EVERY caller (task 3624)

**Behaviour change, operator-visible.** A `store='mem0'` `delete_memory` call
that succeeded yesterday can now be REFUSED with
`error_type='CitationRepointRequired'`. The pre-delete citation-repoint gate
(task 3108) was scoped to `recon-stage-*` callers; it now keys on the RECORD —
`store == 'mem0'` and a scannable registered project — because "will this delete
dangle a live task pointer?" is a property of the entry and the task DB, not of
who issued the delete. Under the old predicate the identical delete issued from
an interactive session landed unguarded, and a caller with no `agent_id` at all
was the *least* guarded one. This is what gates the 25-gate memory-consolidation
batch tracked by task 3524 / esc-3524-1, which is driven from an interactive
session rather than a recon-stage agent. An uncited entry is unaffected: the scan
finds nothing live and the delete proceeds as before.

**Migration note:** the remedy is unchanged — retry with
`replacement_memory_id=<the surviving entry's full 36-char UUID>` and the live
citers are repointed before the delete runs. For a delete with *no* surviving
entry to repoint to — a plain drop rather than a consolidation, which
`replacement_memory_id` cannot express — pass
`metadata={'allow_dangling_citations': True}`. Only a literal boolean `True`
counts, matching the `allow_mcp_markup` convention below; a truthy `'yes'` or `1`
does not unlock an irreversible delete — and does not vanish either: a supplied
value that is not a literal boolean comes back as `ignored_override` on the
rejection, with a `hint` sentence saying why, rather than leaving the caller to
retry the flag they believe they already passed. (A literal `False` is a
deliberate "no" and is honoured without comment.)

The `hint` names the escape, so it is discoverable from the rejection itself —
but only on `CitationRepointRequired`. The `CitationReplacement*` refusals
deliberately do **not** advertise it: those are reached by *naming* a survivor,
so the caller demonstrably has one and their fix is to correct the UUID. A
consolidation delete has a survivor by definition, which is exactly the case the
escape is wrong for.

Two deliberate differences from `allow_mcp_markup`. First, the override is not
silent: it is recorded at `WARNING` naming the deleted id, the `agent_id` that
asked, and every live citer it strands — an override that lands silently is the
same class of defect as the gate that never ran. The same enumeration is
returned to the caller (`dangled_citations`, `dangled_citation_count`), because
an MCP caller never sees the server's log stream and a bare
`{'status': 'deleted'}` would be silent from the only vantage point that matters
to them. Supplying a `replacement_memory_id` *alongside* the flag is
contradictory; the override wins, and the ignored value is named both in that
log line and as `ignored_replacement_memory_id` on the response rather than
dropped in silence.
Second, `allow_mcp_markup` is "stripped before persistence" whereas this flag
needs no strip at all: `delete_memory` discards `_extract_causation`'s cleaned
dict and `memory_service.delete_memory(...)` takes no `metadata` parameter, so
the flag structurally cannot reach the store.

The escape is a property of stated intent, not of identity — it is available to
recon-stage callers too, since a second caller-identity check would reintroduce
exactly the scoping this task removed. It deliberately does **not** unlock the
fail-closed path: an override plus an unreadable task DB is still
`CitationScanFailed`, because the flag means "I accept dangling the citers you
just showed me" and with nothing enumerated there is nothing to knowingly accept.

**Cost.** Every `store='mem0'` delete now pays one `task_interceptor.get_tasks`
read plus a whole-tree metadata walk, so a 25-delete batch pays it 25 times. The
snapshot is deliberately *not* cached across calls: it is the last read before an
irreversible delete, and a task that starts citing the doomed id after a cached
snapshot was taken would be invisible to the gate — trading its fail-closed
guarantee for a race, on the exact operation the gate exists to protect. The cost
is made observable instead: each scan logs its task count and duration at `DEBUG`
(`citation gate: scanned N task(s) ... in X ms`), so a project large enough for
this to matter shows up as a measurement.

#### Leaked tool-call XML: root cause, and the tooling to sweep the corpus (task 3083)

**This task ships no write-time guard.** Live rejection at the MCP write
boundary is delivered by `fused_memory/server/markup_tripwire.py` (task 3141 —
see "MCP writes carrying raw envelope markup are now REJECTED" below), which is
deliberately the only place in the package that enumerates the markup literals.
An earlier revision of this task added a second, parallel guard; it was retired
before merge as a duplicate enumeration of that invariant. If you need to write
content that legitimately quotes a fragment, the override is 3141's
`metadata={'allow_mcp_markup': True}` and the rejection is
`error_type = 'McpEnvelopeMarkupWriteRejected'`.

**What this task establishes: the fragments do not originate in this repo.**
There is no XML parser anywhere in `fused-memory/src/`. They are evidence that
the *harness's* tool-call parser terminated a string argument early at a literal
closing tag inside that argument's value, which also **silently swallows the
sibling arguments that followed**. A leaked fragment in `description` means
`priority` may never have reached the MCP boundary at all, in which case
`sqlite_task_backend.py`'s `priority or 'medium'` substituted a plausible wrong
value with no log. That sibling-argument loss is the part of the failure that is
otherwise invisible — a corrupted record looks merely untidy, not wrong.

**Added:** `fused_memory/utils/toolcall_xml_leak.py`, the shared detector for
*already-stored* content, now the single implementation behind the corpus sweep,
`scan_memory_content`, the redaction path, and `scripts/scan_task_toolcall_leaks.py`
(which previously carried its own inline copy of the pattern).

It is calibrated in the **opposite** direction from 3141's tripwire, on purpose:
the tripwire over-reports to maximise recall at write time, where a false
positive costs one retry; this detector under-reports to stay precise, because
it runs over already-stored content where a false positive would silently
rewrite something a user wrote. That asymmetry is why both exist, and why this
one must not adopt the tripwire's pattern list.

**Also added:** `scan_memory_content` (read-only literal substring scan over
Qdrant payload text — semantic `search` provably cannot find these),
`redact_episode_content` (neutralise a leaked Graphiti episode without
`delete_episode(cascade=True)` destroying its valid extracted edges), and
`fused-memory/scripts/sweep_toolcall_xml_leak.py` (the corpus sweep; dry-run by
default).

**What the sweep's repair preserves.** The memory **text** in full, plus the
**payload metadata** that is the record's only metadata-scoped retrieval axis —
carry-over rule `payload keys - _MEM0_OWNED_KEYS`, with the scope identities
threaded back as `agent_id=` / `session_id=` arguments and anything carried
nowhere *named* per-record in the report's `metadata_dropped`. Without that,
a repaired record would silently vanish from `get_memories_by_metadata` /
`count_memories_by_metadata`, which match payload keys by equality.

**The sweep verifies the re-add persisted** rather than trusting a non-raising
`add_memory`: the service swallows a Mem0 write failure into
`AddMemoryResponse.message` as `[mem0_error: ...]` and returns normally, so a
returned response is not evidence of a write. Three per-record outcomes exit
non-zero and need a human — `content_lost_in_flight` (the delete landed, the
re-add did not persist; the original text now exists only in the printed report,
restore it from there before re-running), `skipped_not_mem0_routed` (a
repairable record whose category does not route to mem0, left entirely untouched
because neither a plain re-add nor `dual_write=True` is safe), and
`record_error` (that record's repair aborted on an unexpected error, so whether
its delete landed is unknown).

**The report always survives an abort**, since for a `content_lost_in_flight`
record it is the only remaining copy of the original text. Each record enters
the report *before* any store mutation is attempted and its repair runs under
its own `try`, so one record's transport failure is recorded as `record_error`
on that record and the sweep continues instead of unwinding and discarding every
earlier entry. If anything escapes anyway, the CLI prints the **partial** report
— same shape, plus `"aborted": true` — before exiting `2`.

**Full root cause, evidence, and operator runbook:**
[`docs/mcp-toolcall-xml-leak.md`](docs/mcp-toolcall-xml-leak.md). Run the sweep
**before** any further large consolidation pass — consolidation deletes
corrupted entries as a merge side effect and destroys the specimens.

#### First live-corpus sweep: ~0.19% incidence, and `--apply` must not run sandboxed (task 3567)

Ran 3083's sweep against the live Mem0/Qdrant corpus. This ships no runtime
behaviour; the deliverable is committed evidence in
[`docs/toolcall-xml-leak-sweep-2026-08-05/`](docs/toolcall-xml-leak-sweep-2026-08-05/)
— verbatim report, provenance sidecar, and `investigation.md`.

**The incidence measurement**, the first anyone has had: an exhaustive walk of
**21,080 points** found **41 leak-carrying records (~0.19%)** — 1
`repairable_duplicate`, 40 `manual_review`, 0 `repairable_tail`. Read it as a
statement about what the sweep walked, not a clean ratio over the collection:
the corpus takes concurrent writes, consolidation *deletes* entries so the count
is not monotonic, and `scan_payload_text` scopes by `group_id` while a
collection count does not. Both 2026-07-27 specimens were already consolidated
away before the run — the evidence-loss risk that motivated running this now was
real, and it had already fired.

**All 40 `manual_review` records were adjudicated by hand** (nothing mutated),
each verdict re-derived by running the production detector over that record's own
content. They share one shape, and it is not the shape 3083 anticipated: a stray
closing tag followed by a `parameter` continuation naming a **sibling argument**
whose value is the swallowed remainder — manifestation #1 (sibling-argument loss,
the silent one) in live data at scale. 35 swallowed a short `priority`/`category`
value; 3 are nested double leaks that are functionally `repairable_duplicate` but
invisible to the detector; **2 need a human**, holding ~1KB of real prose and a
JSON blob that a tail-drop would destroy. A third repairable shape would make 38
of the 40 auto-repairable — filed as follow-up, not done here.

**`--apply` must not be run from a sandboxed agent session.** The gated apply run
repaired 0 records and **deleted one record from Qdrant with no re-add**
(`7d073281`, flagged `record_error`). The sandbox denies file *creation* under
`~/.mem0`, so SQLite cannot create its rollback journal and mem0's history write
fails with *"attempt to write a readonly database"* — while the Qdrant delete,
being a network call, succeeds. That splits delete-then-re-add down the middle.
The record's text survives **only because the dry-run report was committed
first**, which is exactly the ordering constraint the runbook prescribes; that
safety net fired on its first real use. Two lessons now in the runbook: read the
per-record flags rather than the exit code (exit 1 was overdetermined here, and
the exit code alone would have hidden the mutation), and run `--apply` from an
ordinary interactive shell. Recovery of `7d073281` from the committed report is
**tracked as task 3686**, together with the sandbox-policy decision it depends
on; the blocking escalation was auto-dismissed on timeout rather than
adjudicated, which is why the ask was converted into a task.

`fused-memory/tests/test_toolcall_xml_leak_sweep_artifacts.py` guards any
committed sweep artifact against fabrication: it re-runs the production
`classify_record` over each record's own stored content and requires a provenance
sidecar naming the collection, sha, argv and bracketing point counts. It also
requires every unrepaired live-corpus mutation to carry a `recovery-tracking.json`
entry naming a task owner — and re-runs the detector over the recoverable payload
to prove the documented recovery is still executable, so deleting the artifact
holding the only surviving copy fails loudly instead of silently. Hermetic — no
live store — so it stays green whether or not Qdrant is up.

#### `allow_mcp_markup` documented; `last_blocked_at` blessed (task 3697)

**`allow_mcp_markup` is now documented in `docs/task-authoring.md` §8** as the
correct move for a write that deliberately quotes the MCP envelope literals. The
guard (task 3141, below) has been live and working since it shipped; what was
missing was the convention around it, so authors reached for a workaround
instead — paraphrase the literals, then park the evidence under a bespoke
timestamped metadata key. That workaround manufactures *both* failure classes at
once: a `code=unknown_key` census line for every such key, and a bounced write
for every author who quotes the literals without the flag. It was
self-perpetuating because it was documented inside task 3083's own `details`.
The new section records the scope of the gate (text arguments only — never the
metadata blob), that only a literal boolean `True` enables it, and that it is
write-time-only and stripped before the merge, so it never persists into stored
metadata. It deliberately does not restate the literals: doing so would oblige
every future task write quoting that section to set the override, which is the
loop it exists to break.

**`last_blocked_at` promoted to the Tier-A blessed-key allowlist**
(`_BLESSED_METADATA_KEYS`, mirrored into the hand-maintained listing in
`docs/task-authoring.md` §8 in the same commit — that listing is a manual copy
with no drift test guarding it). It is written by the orchestrator on every
block and read back by the briefing stale-check, and 78 tasks carry it, so every
one of them was minting an `unknown_key` line. Promotion rather than an `x_`
rename, because renaming a machine-written key on one task forks the vocabulary
against its siblings and the orchestrator would re-add the canonical spelling on
the next block anyway.

**Added `fused-memory/scripts/migrate_task_metadata_to_x_namespace.py`** for
retiring ad-hoc metadata keys into the `x_` namespace. The gotcha it exists for:
**`metadata_mode='merge'` cannot retire a key.** `_merge_metadata` is a shallow
`{**old, **new}` with no deletion sentinel, so merge can add the `x_` spelling
but never remove the old one — both would coexist and the warnings would
persist. The script is dry-run by default (`--apply` required), requires an
explicit `--task-id`, refuses on a collision rather than clobbering, and runs a
mandatory read-back proving the `x_` keys landed, the old spellings are gone,
sibling keys are byte-identical, and `description`/`details` sha256 and `status`
are unchanged. Two guards cover what the read-back structurally cannot, since
it verifies *intent* (did the rename land) and not *safety* (should it have):
`--keys` is validated up front and refuses an already-`x_`-prefixed, typed
`TaskMetadata` or Tier-A blessed key (`--force` overrides), and `--apply`
writes the full pre-write row — metadata *and* `description`/`details` — to
`--backup-path` first, refusing to write at all if that snapshot cannot be
saved. The read-back also discounts the backend's own reserved control keys
(`append`, `metadata_mode`, stripped from every incoming payload in all modes),
so migrating a task that carries a leaked control key reports the drop as
information rather than raising a false corruption alarm after the write has
already committed.

**This task's stated signal — zero `unknown_key` lines on task 3083 — is
PARTIALLY MET, and is recorded as such rather than claimed.** Blessing
`last_blocked_at` took it from 7 to 6. The remaining 6 need a live metadata
write that is currently impossible: `update_task` rejects any metadata payload
containing `done_provenance` (a presence-only write-authority floor evaluated
before `metadata_mode` is resolved), so a whole-blob `'replace'` cannot run
against any `done`/merged task, and task 3083 is one. Task 3083 is unchanged and
undamaged — metadata still 20124 bytes / 18 keys, `description` and `details`
sha256 identical to the pre-migration snapshot, status still `done`. Ticket
`tkt_0RS4WVMH1RSTSY88N781E70F5S` owns the write-path decision and the re-run.
Two further pre-existing gaps are measured and recorded in the new "Known gaps"
table in `docs/task-authoring.md` §8, owned by
`tkt_0RS4XDWJQ9PR8MFXY5DKW950WS`: `execution_class` is read by two live guards
but is neither blessed nor typed (272 tasks), and the `x_` sweep has not been
run corpus-wide.

#### Plan-decision cross-pairing: a re-runnable scanner, and where it's documented (task 3967)

A `design_decisions` entry whose `decision` and `rationale` are each well-formed
prose but wrongly **paired** — a different damage class from the envelope
leakage above, and invisible to that detector by construction, not by
oversight (`shared.toolcall_markup.detect` cannot see a mis-pairing) — though
the two classes do co-occur on individual plans, which is why the scanner
reports an `envelope_leak` column rather than deferring to a second sweep.
The full account — the shape, why repair is impossible, why no deterministic
write-time predicate can contain it, and the containment measurement — lives
in [`docs/plan-decision-cross-pairing.md`](docs/plan-decision-cross-pairing.md).
Treat every prevalence figure there as a dated, strict lower bound, not a
number to trust — the corpus keeps growing — and re-run the scanner instead of
citing it.

**Added `scripts/scan_plan_decision_pairing.py`**, a read-only, re-runnable CLI
(`--root`, `--json`, `--fail-on-hit`, `--require-scanned`; no `--apply`, ever).
The invocation safe for an unattended gate (CI job, timer):

```bash
python scripts/scan_plan_decision_pairing.py --fail-on-hit --require-scanned 1
```

`--require-scanned` must accompany `--fail-on-hit`: alone, `--fail-on-hit` keys
only on hits, so a `--root` that is mistyped, not yet created, or unlistable
yields zero hits over zero scanned files and exits 0 — indistinguishable from a
clean corpus. `--require-scanned N` states the coverage floor instead and exits
**3** when fewer than `N` plan files were actually read, which outranks
`--fail-on-hit`'s exit 1.

### Changed (BREAKING)

#### MCP writes carrying raw envelope markup are now REJECTED (task 3141)

Four fused-memory MCP write tools — `add_memory`, `add_episode`, `submit_task`,
`update_task` — now **hard-reject** a write whose payload contains a raw MCP
tool-call envelope fragment.  Writes that previously succeeded (and silently
persisted the fragment) now fail.

**Rejected fields:** `content` for the memory tools; `title`, `description`,
`details` and `prompt` for the task tools — the same four-field set
`premise_lint_guard` already lints, since all four reach the same description
parser.

**Response shape** (the write does NOT reach the store or the interceptor):

```
error       : mcp_markup_write_blocked
error_type  : McpEnvelopeMarkupWriteRejected
field       : which field tripped
matched_pattern : the exact literal that matched
content_excerpt : first 200 chars of the offending text
hint        : remediation + the override key + DF 3083
storm       : present ONLY on a rejection burst (count/threshold/window_seconds
              /hint, plus escalation_id when one was filed)
```

**Why:** a harness serialization bug leaks envelope fragments into write
payloads.  Two observed vectors: memory `content` arriving with a closing-tag
tail (permanent specimens now sitting in the mem0 and Graphiti corpora), and
task text arriving with a `<parameter name=`-shaped fragment that the
interceptor's description parser then mis-parsed **silently** — one reify task
was filed `priority=high` and stored as `medium`.  Loud rejection at the
boundary is strictly better than either outcome.  Rejecting is deliberately
scoped to CONTAINMENT: DF task 3083 owns the root cause, the Qdrant payload
text-match read tool and the retroactive corpus sweep.

**Migration note:** if you write text that quotes envelope markup on purpose —
documenting this very leak, for instance — pass
`metadata={'allow_mcp_markup': True}`.  Only a literal boolean `True` counts,
and the flag is write-time-only: it is stripped before persistence, so it never
enters stored memory metadata or the task metadata vocabulary.  An accidental
serialization leak never sets an explicit flag; an author can.  The matcher is
deliberately a bare case-sensitive substring scan and therefore over-reports
relative to the retrospective `scripts/scan_task_toolcall_leaks.py`; the
authoritative pattern list and the reasoning behind the differing calibration
live in `fused-memory/src/fused_memory/server/markup_tripwire.py`.

**Also new:** a per-server rolling-window storm counter.  Three rejections
within an hour emit one greppable `markup_tripwire_storm` ERROR log line and
file a best-effort `mcp_markup_write_storm` escalation (level 1, deduped against
an open one), because a burst means the upstream leak is *active* rather than
that the tripwire is misfiring.  Escalation is purely additive — a queue
failure never changes a rejection's outcome.

#### `reservation_installed` (reason=reserve_now) → `reserve_now_consumed` (task 1230)

The reserve-now short-circuit path in the scheduler **no longer emits**
`reservation_installed` with `data.reason == 'reserve_now'`.  It now emits the
dedicated `reserve_now_consumed` event instead.

**Old behaviour (pre-task-1230):**

```
event_type : reservation_installed
data       : {modules, priority, reason='reserve_now'}
```

**New behaviour:**

```
event_type : reserve_now_consumed
data       : {modules, priority}
```

**Commits:** `4d45eecd9b` (add `reserve_now_armed`/`reserve_now_consumed`
`EventType` members) · `deb8f426ab` (replace `reservation_installed` with
`reserve_now_consumed` at the scheduler short-circuit emit site, steps 5-6).

**Migration note:**  Any downstream consumer (dashboard query, log filter,
reconciliation tooling, external subscriber) that was filtering on
`event_type = 'reservation_installed' AND data->>'reason' = 'reserve_now'`
must migrate to `event_type = 'reserve_now_consumed'`.

**Threshold-based reservation path is UNCHANGED** — the scheduler still emits
`reservation_installed` when the skip-count threshold is exceeded
(`scheduler.py:1593`); that event's data payload has never contained a
`reason` key (`data = {modules, skip_count, priority}`).  The two events are
now discriminated by **event name**, not by a `reason` field:

| Event | Path | Data keys |
|---|---|---|
| `reservation_installed` | threshold (skip_count ≥ threshold) | `modules`, `skip_count`, `priority` |
| `reserve_now_consumed` | reserve-now short-circuit | `modules`, `priority` |

**Dual-emit rejected:** Option (b) — emitting both `reservation_installed` and
`reserve_now_consumed` during a deprecation window — was evaluated and
rejected.  It would protect zero in-repo consumers (see audit below) and would
require reverting the deliberately-added, merged locked-in regression test
`TestReserveNowConsumedShortCircuit` (part b, `test_scheduler_state.py:191-197`)
from task 1230, contradicting a merged decision for no benefit.

**Audit result (task 1333) — in-repo blast radius: ZERO:**

An exhaustive search across all `*.py`, `*.md`, `*.sql`, `*.js`, `*.ts`,
`*.html`, `*.yaml`, `*.yml`, `*.json` files (excluding `.venv/`, `.git/`,
`uv.lock`) found the following `reservation_installed` sites:

- `orchestrator/src/orchestrator/event_store.py:75` — enum definition only
- `orchestrator/src/orchestrator/scheduler.py:1593` — **threshold-path emit**
  (unrelated to reserve_now; no `reason` key; UNCHANGED)
- `orchestrator/src/orchestrator/scheduler.py:2030` — code comment only
- `orchestrator/tests/test_scheduler_state.py:155,191-197` — task-1230
  locked-in regression test (asserts short-circuit emits `reserve_now_consumed`
  and no legacy `reservation_installed` with `reason=='reserve_now'`)
- `orchestrator/tests/test_scheduler.py:2019,2206,2230-2234,3899,3952-3955,4022-4025`
  — tests of the threshold `reservation_installed` path (unaffected)

Dashboard (`dashboard/`): all `reserve_now` references concern the override
*flag* (UI badges, clear-fields allow-list, POST body, scheduler-snapshot
reads) — the dashboard does **not** consume `reservation_installed` events from
the event_store.  No `scripts/`, SQL, JS/TS, or documentation file consumes or
filters the event.

No emit site in the current (post-task-1230) tree sets `data.reason` on
`reservation_installed`.  (Before task 1230 the reserve-now short-circuit did
emit `reservation_installed` with `reason='reserve_now'`; removed in
`deb8f426ab` — historical event-store rows predating task 1230 may still
contain it.)  The renamed event's pre-1230 form (`reservation_installed` +
`data.reason='reserve_now'`) had zero in-repo consumers.

### Fixed

#### Fairness parks can no longer deadlock pending owners (task 7799)

Two pending owners could each hold a partial park and need a key the other had parked.
Each one's acquire was refused by the other's park, and only the score-top ever retried
its install, so neither moved until someone deferred one of them or the orchestrator
restarted. solar_challenge hit this four times between 10-27 and 11-01, once for about
31 h. Park entries now have one order, `scheduler.py::_ParkKey`: rank, then older
numeric id, then id. A foreign park blocks a requester that owns parks only when its key
precedes the requester's best key, and install shadows or blocks by the same key. A
requester that owns no park is still blocked by every park. Every park wait therefore
points at a strictly smaller key, and no cycle can form. What an operator will see:
`reservation_shadowed` events now also occur between same-tier owners (the older id
shadows), and a park owner can pass a lower-key park on a key it has not parked.
`request_park_eviction` behaves as before. Rationale:
`plans/scheduler-dispatch-scoring-and-lock-layer-prd.md` §7, Amendment (task 7799).

#### resolve_escalation_shas reports git faults as failed_shas (task 7485)

- **A git fault is never read as "no twin".** `GitOps.resolve_rebased_citation` used to
  return None, the "already on main, not a commit, or no twin" answer, when git could not
  answer: a `project_root` that is not a git repository, an unknown main branch, or a
  failed `diff-tree`, `patch-id` or `log` mid-lookup. It now raises the new
  `GitQueryFailed` for each of these (`WorktreeMissing` when `project_root` no longer
  exists). Only empty output stays a fact.
- **Only tokens that name a commit count against the cap.** One `git cat-file
  --batch-check` (`GitOps.commits_named`) checks every cited token's object type before
  `MAX_CITED_SHAS_RESOLVED` is applied. UUID segments, digit runs and hashes are dropped,
  so they no longer push a real SHA into `skipped_shas`.
- **New response key `failed_shas: [{cited, error}]`**, in cited order, for each token git
  could not answer for. Nothing may be concluded about those tokens. Each fault is also
  logged at WARNING with its traceback. When git cannot check the tokens at all, every
  token counts against the cap, so the response stays bounded.

#### plan.json writers serialise on a cross-writer mutex (task 5745)

Every plan.json read-modify-write now holds `TaskArtifacts.plan_mutex`: the 13 plan-tools
mutators, the TaskArtifacts plan methods, `read_plan`'s normalization write-back, and the
markup stamp. It is a reentrant `fcntl.flock` on a `plan.json.mutex` sidecar, keyed on the
resolved plan path and honoured across threads and processes; the wait is bounded at 60s
and then raises `FileMutexTimeout`, a `RuntimeError` rather than an `OSError`. The write that
ends a read-modify-write, `write_plan(plan, mutex_held=True)`, verifies the calling thread
holds the mutex and otherwise raises `PlanMutexNotHeld` before writing, so a forgotten lock
fails loudly instead of losing an update. This closes the lost update task 4597 left pinned by
`TestTheCrossWriterWindowIsKnown`, now `TestTheStampSerialisesWithEveryPlanWriter`.
