# FalkorDB result-set cap: audit of every read in `graphiti_client.py`

This is the one place where the measured row counts, the paging cost, the per-read classification, the open residual and the ticket cross-references are written down. Source code points here and does not restate them, so a re-measurement is a one-file edit. The rationale for each mechanism stays next to its definition: in `fused-memory/src/fused_memory/backends/graphiti_client.py` (`_paged_ro_query`, `apply_incompleteness_policy`, `IncompleteEnumerationError`), and for the episode read in `fused-memory/src/fused_memory/backends/recent_episodes.py::read_recent_group_episodes`.

Every figure below carries its date. The figures rot: Entity nodes on `dark_factory` read 16038, then 16083, then 16262 over roughly 24 hours of task 4340. Each claim is stated with its reason so that it can be falsified rather than trusted.

History: first written as an in-source comment block by task 4340 (re-checked 2026-08-17). Task 4869 moved it here (2026-09-24) after paginating the four reads that audit had left at risk.

## The cap

FalkorDB returns at most `RESULTSET_SIZE` rows per query and truncates silently: no error, no marker. Nothing in this repo sets or overrides it.

- Measured 2026-08-17 against localhost:6379: `GRAPH.CONFIG GET RESULTSET_SIZE -> 10000`.
- Re-measured 2026-09-24 (task 4869 architect), same command, same answer: `10000`.
- Corroborated end to end on 2026-09-24 by the task-4869 live test (`TestStaleEmbeddingsLiveFalkorDB` in `fused-memory/tests/test_graph_read_pagination.py`). On a throwaway graph of 12000 embedded Entity nodes, the old unpaginated `query_stale_node_embeddings` returned 10000; the paginated one returns 12000. The same day the test was extended to a throwaway graph of 12000 embedded RELATES_TO edges. An unpaginated read of it returned 10000, and `query_stale_edge_embeddings` returned all 12000.

`_RESULTSET_SIZE` in `graphiti_client.py` encodes this value as an ASSUMPTION. That is why `_paged_ro_query` cross-checks every read against a server-side census instead of trusting it.

## Live row counts

### 2026-08-17 (task 4340), localhost:6379, RESULTSET_SIZE=10000

    graph          Entity nodes   valid-edge rows   an unpaginated read saw
    dark_factory       16083            25040                10000
    reify              23616            31659                10000

The same audit put the embedded populations at about 16083 Entity nodes on `dark_factory` (`query_stale_node_embeddings`) and about 15242 / 22392 edges carrying `fact_embedding` (`query_stale_edge_embeddings`, dark_factory / reify).

### 2026-09-24 (task 4869 architect), read-only `count(*)` probes against localhost:6379

    graph          Entity   directed RELATES_TO   with fact_embedding   Episodic in-group (on the label)
    dark_factory    19287         18380                  15216                3498 (3576)
    reify           25598         24174                  22345                4737 (4851)

Every Entity node on `dark_factory` carried `name_embedding`. The gap between the Episodic in-group count and the label count is rows whose `group_id` names another project. On `dark_factory` the gap is 78 rows, attributed to the task-2115 cross-graph leak. On `reify` it is 114 rows, which is the arithmetic difference and has not been separately attributed.

On these figures both stale-embedding reads were truncated on both graphs. `retrieve_episodes` stood at 35% (`dark_factory`) and 47% (`reify`) of the cap, and growing.

### 2026-10-26 (task 7502 architect), read-only `count(*)` probes against localhost:6379

    graph                     Episodic in-group (on the label)
    dark_factory              8509 (8575)
    reify                     7818 (7932)
    solar_challenge           8267
    solar_challenge_platform  3107
    scoping_intake            1694
    stream_touch               645
    know_live                  623 (662)
    autopilot_video            330
    pump_web_ui                 36

The label count is shown only where it differs from the in-group count. The in-group total across the nine graphs is 31,029.

## MEASURED COST

The following text is moved verbatim from the task-4340 comment block:

> MEASURED COST of paging, and the keyset rewrite it rules out.  Measured
> 2026-08-18 against localhost:6379, warm, 3 repeats, median reported; the
> whole enumeration (census + every page), page_size 5000:
>
>     graph          read          UNPAGINATED     PAGED       rows
>     dark_factory   entity nodes     860 ms      862 ms      16262
>     dark_factory   valid edges      771 ms     3301 ms      25382
>     reify          entity nodes    3326 ms     1498 ms      23671
>     reify          valid edges     3126 ms     3685 ms      31783
>
> The UNPAGINATED column is the OLD behaviour and returned 10000 truncated
> rows for its money, so it is a cost floor, not a comparable answer.  One
> full detect_stale_with_edges (both reads) costs ~4.2 s on dark_factory —
> about +2.6 s per reconciliation cycle — and ~5.2 s on reify, which is
> FASTER than the ~6.5 s the two truncated reads used to cost there.  Paging
> a large result set in 5000-row chunks beats transferring one 10000-row set.
>
> KEYSET/SEEK PAGINATION WAS TRIED AND DECLINED, on measurement rather than
> on taste.  The concern it answers is real in principle: ORDER BY ... SKIP k
> LIMIT n re-scans and re-sorts the whole matched population per page, so an
> enumeration is O(P * N log N) where a seek would be O(N log N).  For the
> node read the seek form is available — `WHERE n.uuid > $last ORDER BY
> n.uuid LIMIT k` over the RANGE index ensure_indices creates on
> Entity(uuid).  Measured head to head, running SEEK FIRST each round so any
> warm-cache advantage favoured it:
>
>     graph          node SEEK (keyset)        node SKIP (offset)
>     dark_factory   [781, 904, 862] ms        [796, 862, 1610] ms
>     reify          [1414, 1310, 1577] ms     [1814, 1498, 1214] ms
>
> Indistinguishable — identical medians on dark_factory, ~6% on reify, well
> inside the run-to-run spread.  The asymptotic argument does not bite at
> this N: 4-5 pages over ~16-24k rows, where the sort is not the bottleneck.
> So a second paging mode in _paged_ro_query would buy no measured latency
> and cost a second code path to keep correct.  Re-open only WITH a
> measurement showing the sort dominating — and note the edge read, which is
> the expensive one, cannot use it anyway: its ORDER BY is the composite
> (e.uuid, n.uuid) needed for a total order over ROWS.
>
> DOWNSTREAM FAN-OUT, the other cost this fix moved.  detect_stale_dry_run
> issues one get_valid_edges_for_node per non-empty-summary entity, and now
> runs over the COMPLETE node set instead of a truncated 10000.  Measured
> 0.70 ms/entity amortised at max_concurrency=10 on dark_factory (0.39 ms on
> reify), so the full fan-out is ~9.0 s against ~7.0 s before (dark_factory)
> and ~8.8 s against ~3.9 s (reify).  Seconds, bounded, and it is the price
> of the answer being right; it is not a liveness risk at these sizes.

### Task 4869's reads: paging cost UNMEASURED

`query_stale_node_embeddings`, `query_stale_edge_embeddings` and `query_edges_by_time_range` have no measured paging cost. All three are maintenance or cold paths (reindex, stale-edge cleanup). The architect tried a single-page timing probe against production `dark_factory` on 2026-09-24 (SKIP/LIMIT over `name_embedding`). It produced no output within 300 s and was killed (exit 124), and FalkorDB answered a trivial count in 4 ms right afterwards. The cause is unknown. Hypothesis: contention around a fused-memory service restart at 09:22:44 that day. Treat the cost as unknown until someone measures it. Do not estimate it from the 4340 tables.

The two vector reads cut each page in `WITH ... ORDER BY ... SKIP ... LIMIT` BEFORE `RETURN` projects the embedding. The intent is that each page's sort carries node or edge refs and materialises only `page_size` vectors, not every matched vector. This is REASONED, NOT MEASURED. The throwaway-graph live test confirms only that FalkorDB accepts both templates and pages correctly through them.

## Per-read classification (post-4869, re-audited 2026-09-24)

Method: `grep -n "ro_query(\|get_by_group_ids\|\.execute_query(" fused-memory/src/fused_memory/backends/graphiti_client.py fused-memory/src/fused_memory/backends/recent_episodes.py`, then classify every call site. No read fits none of the categories below, so none is AT RISK.

### PAGINATED via `_paged_ro_query` (SKIP/LIMIT pages plus a `count(*)` census)

- `get_all_valid_edges` -> `enumerate_all_valid_edges` (task 4340)
- `list_entity_nodes` -> `enumerate_entity_nodes` (task 4340)
- `query_stale_node_embeddings` (task 4869). A truncated read made an embedding-dimension migration look COMPLETE when it was not. The operator's evidence of success was the very read being truncated.
- `query_stale_edge_embeddings` (task 4869). It has no `invalid_at` filter, so it includes superseded edges, which still need re-embedding.
- `query_edges_by_time_range` (task 4869). It is bounded only by the caller's window, and its consumer (`CleanupManager.find_stale_edges`) feeds `bulk_remove_edges`.
- `enumerate_valid_edges_mentioning` (task 4851), the valid-edge population narrowed by a bound `e.fact CONTAINS $substring`. It is paged because a one-digit needle is unselective. Measured by the task-4851 architect on 2026-10-05 against `dark_factory`: CONTAINS '5' matched 7,435 rows; '4851' gave a 2-row census in ~0.2 s plus a ~0.2 s page; '142' gave 88 rows in ~0.45 s in total, against ~3.3 s for the full `enumerate_all_valid_edges`. Re-measured 2026-10-10 with read-only `count(*)` censuses, each ~0.23–0.32 s whatever the needle: `dark_factory` held 54,551 valid rows (entity×edge pairs), of which CONTAINS '5' matched 8,410, '20' 2,223, '2026' 1,185 and '4851' 2; `reify` held 46,853, of which '1' matched 9,959, '5' 8,533, '20' 1,549 and '142' 34. So a one-digit id reads a sixth to a fifth of the corpus and a date-shaped one a few percent. A second predicate requiring a task-reference head was measured and NOT adopted. `'task'` alone is not a superset of extraction, because `#N` and `df N` extract through `TASK_REF_RE` without it; `task`, `df` or `#` (case-insensitive) is the complete head set. That set trimmed `dark_factory`'s '5' to 6,260 rows, '20' to 1,378 and '2026' to 714. A 25–40% cut did not justify coupling this task-agnostic read to the extractor's lexical heads. The per-task sweep instead never overlaps another sweep of its project, so unselective reads queue rather than stack.
- `read_episode_toolcall_leaks` (task 3233), in `fused-memory/src/fused_memory/backends/episode_toolcall_leak_scan.py`, paged through `graph_access.paged_ro_query`. It reads group-scoped Episodic content, prefiltered by a bound `any(needle IN $needles WHERE e.content CONTAINS needle)` over `PREFILTER_NEEDLES`. `GraphitiBackend.scan_episode_toolcall_leaks` applies `apply_incompleteness_policy` to it, and the read dedups re-emitted boundary rows on `e.uuid`. Measured read-only on 2026-11-25 against `dark_factory`: the prefilter kept 12 of 14,456 group episodes, in ~13–19 ms.

All seven are policed by the shared `apply_incompleteness_policy`: STRUCTURAL kinds raise `IncompleteEnumerationError`, EMPIRICAL kinds warn and return. For the three `enumerate_*` reads the policy is applied by the caller (a shim, a checked read, or a consumer's own call site), never inside the method. The three 4869 reads and `enumerate_entity_nodes` dedup re-emitted boundary rows with `_first_row_per_uuid`; the two valid-edge reads share `_group_valid_edge_rows`, which dedups on the `(n.uuid, e.uuid)` pair.

### BOUNDED, below the cap by an enforced invariant

- `retrieve_episodes` -> `fused-memory/src/fused_memory/backends/recent_episodes.py::read_recent_group_episodes` (task 7502). One `ro_query`, `MATCH (e:Episodic) WHERE e.group_id IN $group_ids RETURN DISTINCT <graphiti-core's EPISODIC_NODE_RETURN> ORDER BY created_at DESC, uuid DESC LIMIT $limit`, with no range predicate and no paging. Its transfer is proportional to `last_n`, not to the group. Measured by the task-7502 architect on 2026-10-26 at LIMIT 500 on all 9 graphs in the 2026-10-26 table: 0.007 to 0.141 s each, and identical to a Python sort of every `(uuid, created_at)`.
  - WHY THE KEYSET READER WAS RETIRED. Task 4869's `_read_all_group_episodes` paged graphiti-core's `EpisodicNode.get_by_group_ids` with the cursor predicate `e.uuid < $uuid`. The Episodic(uuid) RANGE index serves that predicate, and it over-returns on a string `<`: see the section 'String < / <= on RANGE-indexed properties (task 7543)' below. On `dark_factory`, `uuid < '80000000-…'` gave 4860 rows where 4277 are true. On `know_live`, `uuid <` the group's minimum uuid returned 37 to 40 rows, the cursor among them, where 0 are true. So the cursor never advanced:
    - `know_live` raised `IncompleteEnumerationError` at max_pages=1000 with episodes_seen=37586, for 623 episodes.
    - The other graphs hit `TimeoutError` at the 30 s read budget.
    - `pump_web_ui` happened to be served exactly.

    Stage 1 therefore received no episodes on 215 of 238 full reconciliation runs from 2026-10-22: on each, `stage_reports['memory_consolidator'].stats['stage1_fetch_degraded'] == ['episodes']`. `fused-memory/tests/test_retrieve_episodes_bounded_read.py::TestRetrieveEpisodesLiveFalkorDB` reproduces the defect on a throwaway graph carrying production's RANGE index set. Against 30 episodes the keyset reader raised `IncompleteEnumerationError` with episodes_seen=30000; the bounded read returns the exact newest-first window.
  - It answers task 4869's three reasons for declining a bounded read ordered by `created_at`:
    1. The read would hard-code graphiti-core's projection and decoder. `EPISODIC_NODE_RETURN` and `get_episodic_node_from_record` are imported from graphiti-core, not copied, so an upstream change still flows through.
    2. The database would sort `created_at` as stored. All 31,029 in-group `created_at` values are fixed-width UTC `YYYY-MM-DDTHH:MM:SS.ffffff+00:00`, written by graphiti-core as `utc_now().isoformat()`, so lexical order is instant order. A microsecond-free `…SS+00:00` also sorts correctly, since `+` < `.`. The returned window is still re-sorted by `_as_sortable_utc` with the uuid tie-break, and graphiti-core's decoder rejects a missing `created_at`. The ordering cases of tasks 2055 and 2079 now live in `fused-memory/tests/test_retrieve_episodes_bounded_read.py`.
    3. Its correctness would rest on a bound living in `tools.py`. `retrieve_episodes` itself now enforces 1 <= `last_n` < `_RESULTSET_SIZE`, raising `ValueError` before any query. A real server cap below the assumed one would shorten the result to a correct newest-first prefix rather than select the wrong episodes, because `ORDER BY` runs before truncation.
  - History: task 4869 declined this read for the three reasons above, and task 7502 reopened it with the measurement and those answers.

### UNPAGINATED BY DESIGN, warns at the cap

- `find_entity_nodes_by_name_substring` (task 5264). Its survivor-first `ORDER BY` cannot double as the total `ORDER BY n.uuid` that SKIP/LIMIT paging needs, and a selective substring returns a handful of rows. It logs a WARNING when a result reaches `_RESULTSET_SIZE`.

### ASSESSED SAFE, with the reason (a bare list would not be checkable)

- Every uuid-keyed lookup: the key is unique, so the result is 0 or 1 rows. Examples: `redact_episode_content`, both probes in `reassign_edge`, the `delete_entity_node` pre-check, `get_node_text`, `get_edge_text`, `get_edge_invalid_at`, and the per-link existence probe in `redirect_node_mentions`, which also carries `LIMIT 1`.
- Every exact-name lookup: bounded by the duplicate-name count, which `find_duplicate_entity_nodes` reports in single digits. Examples: `resolve_entity_by_name`, `get_nodes_by_exact_name`, `find_duplicate_entity_nodes`.
- Every single-row aggregate: one row by construction. Examples: `count_foreign_relationships` (added 2026-08-25), `node_count`, and the `_census_count` probe itself.
- Server-side grouped or filtered aggregates that SCAN the whole graph but return a small RESULT set. The cap applies to rows RETURNED, not rows scanned, so a `count`/`collect` that folds 20k rows into a handful is safe. Example: `_scan_duplicate_entity_names`, one row per duplicated name.
- `CALL db.indexes()` (`list_indices`): one row per index, single digits.
- Every per-node neighbourhood read. `get_valid_edges_for_node` is named because task 4340 asked about it specifically. Its row count is ONE node's valid degree, and a single node would have to hold more than 10000 of the graph's ~12506 valid edges (2026-08-17) to reach the cap. It is left unpaginated deliberately. Others: `get_connected_entity_uuids`, `dedup_valid_edges_for_node`, and the MENTIONS enumeration in `redirect_node_mentions` (added 2026-09-21).
  - `redirect_node_mentions` is the one per-node read whose ceiling grows with the graph. Its row count is one entity's incoming MENTIONS, which cannot exceed the graph's Episodic population: 8575 on `dark_factory` and 7932 on `reify` (label counts, 2026-10-26: 86% and 79% of the cap). A truncated enumeration would leave links behind for the caller's DETACH DELETE to destroy. The label counts now approach the cap; `tkt_0RWAVRAYZEDHH4DS10XFX07JE0` under TICKETS owns the re-check.

## String < / <= on RANGE-indexed properties (task 7543)

The defect. When a RANGE index serves `<` or `<=` on a string property, FalkorDB returns a SUPERSET of the matching rows; `>` and `>=` are exact. Measured by the task-7543 architect on 2026-10-26 against localhost:6379, graph module 41800, with the ground truth computed client-side over every value. On `dark_factory`'s RELATES_TO edges, the window `valid_at >= '2026-10-01T00:00:00Z' AND valid_at <= '2026-10-10T00:00:00Z'` returned 23319 rows against a truth of 11107, and the bare `valid_at <= '2026-10-10T00:00:00Z'` returned every edge, 50651 against 30587. The `>=` bound alone was exact (31171). Rewriting the bound as `NOT (x > $b)` does not help: the planner folds it back to `<=` and it returns the same 23319. On a throwaway graph carrying production's RANGE index set, 33 edges dated 2026-09-30, every day of October and 2026-11-01 reproduce it deterministically: the window above returns 19 rows where 9 are true. Hypothesis, unverified: the fault is in FalkorDB's string index range iteration.

The remedy is `fused-memory/src/fused_memory/backends/falkor_string_bounds.py::exact_string_upper_bound`, which writes the bound as `(prop + '') <= $param`. The concatenation makes the operand an expression, so the comparison runs in a Filter and the `>=` lower bound keeps its index scan. Every new string upper bound sent to FalkorDB should be built with it.

Per-site verdicts:

1. `query_edges_by_time_range`: INEXACT, now FIXED. `_EDGES_IN_VALID_AT_WINDOW_MATCH` builds its upper bound with `exact_string_upper_bound`, and EXPLAIN still shows an Edge By Index Scan for the `>=` bound. The exact census takes 0.08 s against 0.03 s for the indexed form (3 runs). Its only consumer hands every returned uuid to `bulk_remove_edges`, so `fused-memory/src/fused_memory/maintenance/cleanup_stale_edges.py::CleanupManager.find_stale_edges` now also refuses the whole read, dry run included, when any returned edge's `valid_at` is missing or outside `[start, end]`. The CLI's default 2026-03-22 window returns 0 rows on `dark_factory`, `reify` and `solar_challenge`, so no past default-window run is implicated.
2. The uuid-prefix reads (`_ENTITY_UUID_PREFIX_MATCH`, `_EDGE_UUID_PREFIX_MATCH`): EXACT, UNCHANGED. 164 production cases on `dark_factory` and `reify`, entity and edge reads with prefixes of length 1 to 36, all matched the client-side truth, and 2930 two-sided `[P, P')` ranges on a throwaway graph showed 0 mismatches even without STARTS WITH. Only a one-sided `uuid < '80000000'` over-returns (24512 rows against 21806 in production). EXPLAIN puts `STARTS WITH` in a Filter above the Node By Index Scan, so it is the load-bearing exact predicate should the two-sided range ever over-return. Wrapping `< $upper` would cost the index-served plan and buy nothing measurable.
3. graphiti-core's previous-episode read: INEXACT, now FIXED. `Graphiti.add_episode` reads its extraction context through `self.retrieve_episodes`, which on FalkorDB runs `e.valid_at <= $reference_time ... ORDER BY e.valid_at DESC LIMIT 10`. On `dark_factory` the reference times 2026-04-10, 06-01, 08-15 and 10-20 each returned the graph's 10 newest episodes, all later than the reference time. Writes with past reference times do happen (Stage 1 retrospective episodes, arm_harness replay). `fused-memory/src/fused_memory/backends/exact_episode_window.py::ExactEpisodeWindowGraphiti` overrides `retrieve_episodes` with the same query bound through `exact_string_upper_bound`, and `GraphitiBackend._client_for`, add_episode's only client, constructs it. The exact read measured 0.02 to 0.19 s on `dark_factory`, `reify` and `solar_challenge`.
4. The sweep. A tokenizer pass over every string literal looked for Cypher comparisons, the reversed `$x >` / `>=` forms included, in `fused-memory/src`, `fused-memory/scripts`, `scripts/`, `dashboard/` and the `orchestrator`, `shared` and `escalation` sources. Only the three sites above were found; the other matches are SQLite. graphiti-core's other `uuid < $uuid` keyset cursors were reachable only through `_read_all_group_episodes`. Task 7502 removed that reader, so no graphiti-core keyset cursor is reachable from fused-memory.
5. Newer FalkorDB releases. The changelogs were checked up to v4.22.2 and v6.0.3. v6.0.2 lists string range-index fixes, but none describes this superset. Whether a newer release fixes it is NOT verified live; task 7548 owns that check and the retirement of the workaround. On 6.2.1-redis it is now verified: the raw form is exact and still index-served (plans/falkordb-6.2.1-soak-2026-12.md, "Step 5"). Retiring the workaround is still task 7548's call, and production still runs 4.18.0, where the superset remains.

## History: the task-4340 compounding hazard

Moved from the task-4340 comment block:

> FIXED HERE — both were measurably truncated, and they COMPOUND:
> ``detect_stale_with_edges`` calls them on consecutive lines and the two
> truncations were INDEPENDENT, so an entity surviving the node cut could
> still lose every edge to the edge cut, yielding a bogus "stale, zero valid
> facts" verdict that ``rebuild_entity_from_edges`` then WROTE BACK into
> ``n.summary``.  Corrupting, not merely under-reporting.
>   - get_all_valid_edges  -> enumerate_all_valid_edges
>   - list_entity_nodes    -> enumerate_entity_nodes
> The old names survive as thin shims with UNCHANGED signatures applying a
> SPLIT incompleteness policy: they RAISE IncompleteEnumerationError on a
> STRUCTURAL incompleteness (a read that was never validly performed — its
> emptiness or prefix is fabricated, and returning it is what let '' be
> written back over real summaries) and WARN-and-return on an EMPIRICAL one
> (a census disagreement, transient on a continuously-written graph).  The
> completeness signal itself is a first-class return value on the enumerate_*
> methods, which never raise.

### Consumers now act on it (tasks 4386, 4914, 4851, 6498, 6497)

Task 4386 discharged `tkt_0RSJP8CH1M9GAAJTABV8FZB4AH` for three whole-graph consumers, and task 4914 extended it to the summary write-back path. The policy was SHARED, not migrated, so the raise/warn split stays one implementation (see `apply_incompleteness_policy`'s docstring for why). The task-4386 consumers call the `enumerate_*` methods directly and apply it at their OWN call sites. The task-4914 and task-6497 consumers read through `read_entity_nodes_checked` / `read_all_valid_edges_checked` in `graphiti_client.py`, which wire each enumeration to the policy once and return its `ReadCompleteness`; the `list_entity_nodes` / `get_all_valid_edges` shims are those checked reads with the verdict dropped. Since task 6497 no production code calls either shim; only tests exercise them. Whether to retire them is `tkt_0RWTW3E2XC1G4Q1742ZW8075GE`. Each consumer then reports what it read:

- `stale_status_snapshot_edge_sweep` and `stale_priority_override_edge_sweep` project it into TRI-STATE per-cycle stats `enumeration_complete` / `enumeration_incomplete_kind`, which `MemoryConsolidator` surfaces on `report.stats` under the `stale_status_snapshot_edges_` and `stale_priority_override_edges_` prefixes. The two key sets are INDEPENDENT: a truncated corpus for one sweep never marks the other. The status-snapshot sweep's per-task entry point (`sweep_stale_status_snapshot_edges_for_task`, task 4851) reads through `enumerate_valid_edges_mentioning`, applies the same policy at the same shared call site and reports the same tri-state pair, which reaches the targeted reconciler's `stale_status_snapshot_edges_swept` action and its journal row rather than `report.stats`.
- `scripts/cleanup_count_snapshots.py` reports it per project (four keys on each `report['projects'][pid]`) plus a `totals['incomplete_enumerations']` roll-up counting PROJECTS, and renders it as a Corpus column with a warning line on the operator-facing summary table.
- `fused-memory/src/fused_memory/backends/graphiti_client.py::GraphitiBackend.detect_stale_with_edges` (task 4914) returns `StaleSummaryResult.entities_completeness` / `edges_completeness`, one `graphiti_client.ReadCompleteness` per read, because its two reads truncate independently.
- `fused-memory/src/fused_memory/backends/graphiti_client.py::GraphitiBackend.detect_stale_dry_run` (task 6497), the `force=False, dry_run=True` probe, reads its node corpus through `read_entity_nodes_checked` and returns that read's `ReadCompleteness` as `StaleProbeResult.entities_completeness`. It carries no edge verdict: it reads edges per node with `get_valid_edges_for_node`, which is assessed safe under the per-node neighbourhood reads.
- `fused-memory/src/fused_memory/services/memory_service.py::MemoryService.rebuild_entity_summaries` (task 4914) reports the same four tri-state keys as the cleanup script (`entities_complete` / `entities_incomplete_kind` / `edges_complete` / `edges_incomplete_kind`) in its result dict, taken from its own reads, from `detect_stale_with_edges` or from `detect_stale_dry_run`. On the `force=False, dry_run=True` path the `entities_*` keys carry the probe's verdict and the `edges_*` keys are None.
- Its reporters carry the keys (task 6498). `fused-memory/src/fused_memory/maintenance/rebuild_summaries.py::RebuildResult` carries all four via `RebuildResult.from_service_result`, where a missing key reads as None. The CLI summary line (`fused-memory/src/fused_memory/maintenance/rebuild_summaries.py::run_rebuild_summaries`) and `fused-memory/src/fused_memory/server/main.py::_run_rebuild_summaries_cycle` both print them and log at WARNING unless `RebuildResult.corpus_proven_complete`. The write-journal `result_summary` carries `entities_complete` and `edges_complete` only, not the incomplete kinds.

So "swept a complete corpus" and "swept what we could fetch" are now distinguishable at every consumer listed here. The ONLY safe predicate is `is True`: `is not False` would admit the UNKNOWN case, letting a cycle that never looked pass as one that looked and found everything.

### Another consumer, outside `graphiti_client.py`

`fused-memory/scripts/measure_plural_enum_guard_recall.py` (task 4576) pages through `_paged_ro_query` and composes both of its Cypher strings from `_ALL_VALID_EDGES_MATCH`. The read-only recall probe therefore measures the same population this module enumerates. It supplies its OWN projection and its own `count(DISTINCT e.uuid)` census, so it decides completeness in distinct EDGES rather than in rows, and it derives its own verdict instead of reading `paged.complete`. Nothing in `graphiti_client.py` changes on its account.

## OPEN RESIDUAL, left open deliberately

A materially-short `INCOMPLETE_SHORT_READ` still returns a partial collection. The `force=True` path of `fused-memory/src/fused_memory/services/memory_service.py::MemoryService.rebuild_entity_summaries` will write it back, blanking the summary of any entity whose edges fell in the missing remainder. That path never consults staleness, so it writes to every entity the node read returned.

Do NOT close it by tightening the shims. Guard 4 fires on any shortfall at all, including a single concurrently-invalidated edge, so raising there would take down the live rebuild for exactly the transient that the warn-not-raise decision rejected. The fix belongs at the consumer: a policy on how short is too short, applied where the destructive write is decided. The signal such a policy would key off now reaches `rebuild_entity_summaries` (task 4914): it is the `ReadCompleteness` the checked reads return at the read site.

## TICKETS

Every id below is a TICKET id, not a task id. The curator resolves tickets to tasks asynchronously.

- `tkt_0RSJP8CH1M9GAAJTABV8FZB4AH`: wire the completeness signal (`PagedRead`) through to consumers. Status: RESOLVED by task 4386 — the policy was SHARED (promoted to public `apply_incompleteness_policy`) rather than moved; the REPORTING of the signal moved to the three consumers.
- `tkt_0RT0V3VJ6E64R9RZPTGADMP0BF`: wire the completeness signal through the two remaining shim consumers, `MemoryService.rebuild_entity_summaries` and `detect_stale_with_edges` — the summary write-back path. Status: RESOLVED by task 4914.
- `tkt_0RVHH0D37FVAWSMT1NVGSHDSZM`: move `detect_stale_dry_run` off the `list_entity_nodes` shim so the `force=False, dry_run=True` rebuild probe reports a node-read verdict. Status: RESOLVED by task 6497.
- `tkt_0RVHH0XMF1C2HZGJZ23CWX8ZY4`: carry the four completeness keys into `RebuildResult`, the periodic-cycle log and the write-journal `result_summary`. Status: RESOLVED by task 6498.
- `tkt_0RWTW3E2XC1G4Q1742ZW8075GE`: retire the `list_entity_nodes` / `get_all_valid_edges` shims, which have had no production caller since task 6497, or record why they stay; and correct `fused-memory/scripts/cleanup_count_snapshots.py::scan_entities_for_snapshots`, whose docstring still attributes its inputs to them. Status: OPEN.
- `tkt_0RSJP92VQNATQB0FSR20YMXGW8`: re-measure the task-2613 stale-status miss rate against the now-complete corpus. It was computed against a truncated denominator. Status: RESOLVED by task 4851 — see plans/stale-status-snapshot-sweep-report.md.
- `tkt_0RSJP82N82SNKT2BHRT3HWK3DA`: paginate the four reads the 2026-08-17 audit left AT RISK. Status: RESOLVED by task 4869.
- `tkt_0RSKFG5RX196H9CJ0RXGJCZF4F`: move this audit out of source into a reference doc. Status: RESOLVED by task 4869 (this file).
- `tkt_0RW8MZKK11JSNTH38EHZQVVYMF`: audit the remaining `<` / `<=` predicates on RANGE-indexed string properties. Status: RESOLVED by task 7543.
- `tkt_0RWAVRAYZEDHH4DS10XFX07JE0`: re-check `redirect_node_mentions`' unpaginated MENTIONS read now that Episodic label counts approach the cap. Status: OPEN.
