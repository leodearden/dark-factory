# Per-project quality dashboard: outcome and change-cost series per landing, annotated, with a deterministic quality-metrics cadence

Status: active, 2026-11-04. Authored from the ruled design note
`plans/portfolio-review-2026-11-01/followups/quality-dashboard.md` (seat evidence under
`followups/quality-dashboard-seats/`; Leo's rulings of 2026-11-04 in its §0). Approach B + H.

**Code anchors** verified against main `a26991efc9` (2026-11-04). Main moves fast — cite-by-symbol;
re-locate at implementation time.

## Goal

An operator opens the dashboard's **Quality** tab for one project and can answer "is the quality of this
project's code improving, and since when" without being misled by noise, small samples, mass events or
regime changes:

- five **outcome** tiles per 100 landings (merge-candidate verify rejections, reviewer blocking, confirmed
  flakes with real-reds beside them, genuine reverts as a count, re-verifies per landing), each a rate over
  the last 100 landings with a 95% Wilson band, an EWMA line per landing, and CUSUM alarms marked
  "explained by <marker>" or "unexplained change at landing #i";
- a **change-cost** section (all-role cost per landing normalised to a 100-line reference, the median
  baseline residual as the trend, implementer invocations per landing, turns per landing, share of landings
  with ≥2 review rounds, charter-block share), annotated with every model, effort, briefing and routing
  change derived from the ledgers plus curated markers, and a before/after effect panel per marker;
- a **per-module** drill-down over landings touching a module;
- a **quality-metrics** step series: one point per nightly snapshot of `scripts/quality_metrics_snapshot.py`
  at a pinned sha, with `/review-all` baselines and instrument-version changes marked, and a readable
  daily diff.

Every figure is a `Datum` carrying its counting rule as structured fields, renders `unknown` with the
reason when n is too small or the source has not started, and never paints a bare number for a fact not
measured.

## Background

The 2026-11-01 portfolio review (§3.4) found nothing could say whether quality was improving: one
quality-metrics snapshot per project, `review_completed` events only since 10-21, no task `created_at`.
Seat X3's own figures were then found to be wrong in ways that matter (design note §2, §10): post-merge
rejections divided by all `merge_finalized` events are two to three times low per landing; the
"flake-bearing tasks doubling" series is real reds, confirmed flakes are flat; and runs.db already holds
962 of 964 df landings once `merge_finalized done` is joined with `train_merged`, so git first-parent
merges, not runs.db, are the incomplete landing source.

The dashboard's discipline is `plans/dashboard-one-datum-one-path-prd.md` (all 14 leaves landed): one
access implementation per fact, a `Datum` envelope with `state ∈ {fresh, stale, unknown, lower_bound}`,
samplers that write value-or-gap rows, views computed in Python and never re-bucketed in JS. Nothing in
the fleet pushes to the dashboard, and the only in-process landing callback lives in the orchestrator's
merge lane, which the dashboard may not import (that PRD, decision 19). A 90-day first-parent shortstat
costs 23.8 s on df (loose objects), so git never runs on the request path.

`scripts/quality_metrics_snapshot.py` (schema 2) is already byte-identical per sha across checkout path,
locale and interpreter (measured on three runs at `922d9d3baa`, design note §6), but measuring the
live main checkout fails about 30% of the time because main moves inside the 6-minute run, and the
header records no instrument identity, so a tool bump diffs as a code change.

Measured magnitudes the treatment is sized for (design note §2–§5): df lands ~160 tasks a week (reify
~80); df post-merge rejections 7–22 per 100 landings; reviewer blocking 10–14% of reviews; cost per
landing ∝ lines^0.57, so raw cost per line tracks the size mix; at p0 ≤ 0.19 a 3σ EWMA lower limit is
negative, so an EWMA chart can never show improvement at these rates.

## Sketch of approach

1. **One landing datum.** A landing is a `merge_finalized state=done` event or a `train_merged` member;
   its time is main's advance (the event timestamp), its key `(project_id, merge_sha, task_id)` (train
   members share one merge commit; see §Contract → Landing record, Correction). A **verify unit**
   covers the set of landings one merge verify proved (a train's `member_task_ids`; chain units are
   not formed, see §Contract → Landing record, Correction): per-landing outcome flags are inherited by every member; verify and rejection counts
   are per unit.
2. **A shared producer** (`shared/src/shared/quality_series/`) computes, for landings newer than a
   per-project cursor, one per-landing row from runs.db (events, invocations, flake tables),
   git (lines and paths of the landing vs its first parent, budgeted) and, for backfill only, the on-disk
   review counter. It also holds the pure statistics (stdlib only). The dashboard and any offline re-run
   call the same functions.
3. **A dashboard sampler loop** (600 s, beside `dashboard/loops.py::_burndown_loop`) upserts rows into a
   new `quality.db` (decision 14) outside the retention policy and writes a value-or-gap `sample_state` row per
   project per tick. The read side marks the datum `stale` with "N landings not yet sampled" when main
   is ahead of the cursor; nothing computes on read.
4. **A marker stream**, derived (routing steps from `routing_decision`, cause from `config_reload`,
   deploy rug from `runs.code_sha`, model version from `invocations.model_id`, instrument params from
   snapshots) plus curated (`dashboard/regime-markers.yaml` gaining `project`, `kind`, `until`, `series`),
   with one reader and landing ordinals resolved server-side.
5. **A Quality tab** with `StatTile`s whose spark is the persisted rolling series, band charts with the
   marker overlay, the before/after panel, the module table and the snapshot step series; the band prop
   and marker overlay are added to `charts.jsx` once and the escalation-analytics tab consumes the lifted
   overlay.
6. **Two orchestrator fields** make two series honest at the source: a typed `charter_class` written where
   the architect blocks a task, and a `prompt_digest` on every `routing_decision`.
7. **A deterministic quality-metrics cadence**: schema 3 records measurement identity; a wrapper pins
   the tree, skips an already-measured identity, writes uncommitted snapshots under
   `data/quality-metrics/<project_id>/`; a nightly per-project systemd user timer runs it; a weekly
   backfill since 10-08 seeds the series; `/review-all` Phase 1 accepts the newest nightly snapshot as
   its previous.

## Resolved design decisions

1. **Landing = runs.db, not git.** `merge_finalized done` ∪ `train_merged` members, cross-checked
   against git first-parent and labelled "runs.db landings; git first-parent disagreement: N". Rationale:
   measured 962/964 df and 484/485 reify coverage versus git's 810/964. No merge-lane change:
   `merge_finalized.absorbed_request_ids` is registry waiters (merge-status-durable-non-landed PRD D7)
   and is legitimately empty.
2. **Landing time = the event timestamp** (main's advance), never the merge commit's committer date
   (median 26 min earlier on df, 32 on reify; a +1 h commit-time cutoff loses 26% of reify's
   `merge_verify` rows). Attribution window for a landing of task T: `(previous landing time of T,
   landing time]`. For a train member the train's `train_merged.timestamp` is the anchor (leaf α verifies
   it is main's advance; if not, the member's own `merge_finalized done` timestamp).
3. **Verify units** (Leo, 11-04). Outcome flags are inherited by every landing of a unit; counts are per
   unit: `re-verifies per landing` = (verify units attributed in the window − landings-as-units) ÷
   landings; `rejections per 100 landings` counts `merge_blocked` events per unit. Both "per 100" and
   "share of landings with ≥1" are served; the chart shows the share, the tile both.
4. **Outcome series rules** (design note §2): rejections = `merge_blocked` with
   `json_extract(data,'$.category')='post_merge_verify'`, never the `reason` prefix; reviewer blocking =
   `review_completed.$.has_blocking_issues` over **reviewed** landings, `unknown` before 2026-10-21;
   confirmed flake = any `flake_occurrence` verdict `passes_in_isolation` (df cross-check:
   `merge_flake_suppressed`), real red = `fails_in_isolation`, `unconfirmable` in neither; reverts =
   subject `(?i)^revert` commits placed by the first-parent landing that carried them, counted only when
   the target landed earlier, served as a count with its Wilson band, as a late-event stream keyed to the
   target landing; re-verifies = `merge_verify` rows per unit minus one (`workflow_verify` is green-only;
   `task_results.verify_attempts` is debugger rounds).
5. **Change-cost headline = all-role cost** (Leo, 11-04): every `invocations` row with the task's id and
   `started_at ≤ landing time`, all attempts, every role; per-role split served as a stacked secondary.
   `task_results.cost_usd` is never used (−13%, 69% coverage). Landings with no invocation at all (52 of
   630 df) are excluded from the cost series with the label "orchestrated landings only" and included in
   the outcome series.
6. **Lines = code lines** (src + tests, added + deleted, excluding docs, lockfiles and data by path
   class), fixed and labelled; raw and src-only are not served (they move the level 3×). Module key =
   `<pkg>/<first component under src/<pkg>/>`; cost and lines allocated to modules by src-line share; a
   landing with no src lines goes to a bucket excluded from rankings; module cells need ≥1,000 allocated
   lines and ≥3 tasks over a 4-week window. `metadata.files` is never read (rewritten to the landed set).
7. **Effort series = implementer-class invocations per landing** (headline) with
   `task_results.execute_iterations` summed over dispatch rows as a labelled secondary; turns =
   `invocation_end.$.turns` summed over implementer-class invocations, with the right-censored share
   (`capped_reason='turns'`) served beside it.
8. **Review rounds = `review_completed.$.cycle` max per task** (the lifetime round number); for
   landings before 2026-10-21 the producer reads `.worktrees/.task-meta/<task_id>/review_state.json`
   `review_cycles_total + 1` once at backfill and stamps `source='disk_counter'` on the row (Leo, 11-04:
   do the backfill). No `task_results` stamp; task 5353 is a sibling per-dispatch defect, untouched.
9. **Charter blocks** read a typed `charter_class` (named so because `orchestrator/src/orchestrator/unblock_types.py::BlockClass` is already the unblock path's closed four-value domain, branched on by the b3 gate, and the architect-stage cause is an orthogonal dimension: heuristic 3) written at the architect block sites in
   `orchestrator/src/orchestrator/workflow.py` (the four `Architect reported …` / `Plan files not touched`
   strings): `under_specified` (unactionable, false premise), `stale_charter` (already done; Leo, 11-04:
   its own class beside `under_specified`), `plan_files_untouched`. The class is written to
   `task_results.charter_class`, to the `task_blocked` event payload (none exists; it rides
   `task_completed`: §Contract → Orchestrator fields, Correction (ζ)) and to the escalation record; the
   regex over `block_reason` is used only for backfill rows, stamped `source='regex_backfill'`. Until the
   producer has written in production the series renders "no producer has written here" (INV-13).
10. **Prompt changes become derivable**: `routing_decision.data.prompt_digest` = sha256 of the role's
    rendered system prompt with task-specific text removed (the prompt constants in
    `orchestrator/src/orchestrator/agents/roles.py` plus the briefing templates), per dispatch. A step in
    the digest per role is a marker of kind `prompt`, dated at its first dispatch. Until it exists, the
    curated file is the only prompt-change source and the marker reader says so.
11. **Derived markers and de-noising** (design note §4): routing steps from `routing_decision` rows with
    `source_layer ∈ {config, role_default}` only; a step counts when it persists ≥3 decisions of that
    role and (≥24 h or the next step differs in another field); same-role steps within 24 h collapse to
    one dated at the earliest `config_reload` or commit; `config → role_default → config` is an
    availability flag, not a change; model/effort/prompt/briefing = labelled line, budget/turns = faint
    tick, deploy (`runs.code_sha`, since 10-21) = rug; a `params` change between two snapshots = marker of
    kind `instrument`.
12. **Curated markers** stay in `dashboard/regime-markers.yaml`, extended with optional `project`
    (default all), `kind` (`model | effort | budget | prompt | reviewer_policy | routing_rule | cli |
    deploy | artefact | regime`), `until` (artefact ranges) and `series` (which series the event is a
    regime event for); one reader (`dashboard/src/dashboard/data/quality_markers.py::load_curated_markers`)
    that `escalation_analytics.py` delegates to; the file's first new entry is the 2026-10-16 disk-full
    artefact (`kind: artefact`, `series: [flakes_confirmed, flakes_real_red]`). Staleness is visible: the
    marker datum reports roles.py landings since the last `prompt` entry while decision 10 is unlanded.
13. **Statistics** (design note §5; stdlib only, numpy is not a dashboard dependency): headline = last 100
    landings with a 95% Wilson band; n < 30 → `unknown` with reason; 30–99 → "k of n" with band; a source
    starting mid-window shrinks k and n, never pads. Chart = EWMA λ = 0.05 with the upper 3σ limit only.
    Alarms = two one-sided Bernoulli CUSUMs (p1 = 2p0 and p0/2) with **h = 5** (Leo, 11-04), reset at
    each series-tagged marker, onset = last zero, "explained" when within ±25 landings or ±3 days of such
    a marker. Baseline p0 = first 200 landings after the last series-tagged marker (provisional at
    100–199, absent below): a pure function of the landing list and the marker list, no persisted
    state. Counts (verifies per unit): seeded percentile bootstrap of the mean, with the share ≥2
    beside it. Costs: median on a log axis with a seeded bootstrap band (seed = sha256 of the window's
    sorted task ids); Theil–Sen log–log fit per regime baseline; reference cost at 100 lines and the
    median baseline residual; sign-of-residual CUSUM. Before/after a marker: Newcombe hybrid-Wilson
    difference for rates, bootstrap ratio of reference costs for cost; before ≤300 landings not crossing
    an earlier marker, after ≥100 before anything is shown, with n, ETA and minimum detectable effect
    until then. Mass events: all series are landing-bearing; an occurrence-cap marker at max(20, 10×
    baseline median); artefact ranges hatched and excluded from baseline, CUSUM and comparisons.
14. **Store and loop.** `quality.db` at `<project_root>/data/burndown/quality.db` (`config.quality_db`),
    owned by `_QualityStore` in `dashboard/loops.py` on the `_BurndownStore` pattern; tables `landings`
    (one row per `(project_id, merge_sha, task_id)`, upserted on that key: late claims and
    off-first-parent landings may be re-emitted; see §Contract → Landing record, Correction), `late_events` (reverts, keyed to the target
    landing), `markers_derived` (per project, role, kind, at, ordinal), `sample_state` (per project: value
    or gap with ts, reason, cursor sha, landings sampled). **Not** registered in
    `metrics.py::_DOWNSAMPLE_TABLES`; a test pins its absence from `retention.py::apply_retention`. A
    600 s `_quality_loop` added to the `_LOOPS` tuple in `dashboard/tests/test_lifespan_samplers.py`'s
    sense; per-root git budget on the `burndown.py::_SNAPSHOT_PER_ROOT_BUDGET` pattern; cold backfill
    runs inside the loop, resumable through the cursor; the loop runs `git` as the dashboard's first
    subprocess over project roots and only over roots in `config.all_project_roots` that are git
    checkouts.

    **Correction (β, 2026-11-09).** `sample_state.cursor_sha` is the newest stored first-claim
    on-line landing. A tick does not resume from `LandingBatch.next_cursor`: it resumes from the newest
    stored first claim that landed at least `DISPATCH_ROW_SETTLE_SECONDS` (1800 s) before the tick
    (`dashboard/src/dashboard/data/quality_sampler.py::collect_quality`,
    `::DISPATCH_ROW_SETTLE_SECONDS`). So `landings()` re-emits a row younger than the dispatch-row lag
    and the upsert re-measures it in place (the "β must re-measure" residual of §Contract → Per-landing
    row), and a budget-truncated cold backfill resumes exactly from what was stored. The residual it
    shares with α's `next_cursor`: a first claim whose landed_at order inverts its first-parent order
    could be skipped (0 such inversions measured among 3,539 df first claims, 2026-11-09). Beside the
    cursor, a value `sample_state` row carries `landings_sampled`, `landings_deferred` (emitted but past
    that tick's git budget) and the three `GitCrossCheck` counts over the tick's emitted range; a gap
    row carries only its reason, the producer's error verbatim with two exceptions: a
    `TaskDbUnreadable` refusal is rendered from its `path` and `reason` fields, because its message's
    remedy is written for tasks.db, not runs.db; and a tick whose own write fails records a gap
    naming that failure, so every git-checkout root still gets one row per tick. The key's `project_id` is
    `shared/src/shared/project_id.py::project_id_for_root` of the root, passed to `landings()`
    explicitly. `late_events` is created with no producer yet: α ships no revert detector.
15. **Endpoint and window.** `dashboard/src/dashboard/api/quality.py` registered with one
    `app.include_router`: `GET /api/v2/dashboard/quality?project=<label>&window=<spec>` returning
    `{QUALITY: Datum[QualitySeries], QUALITY_MARKERS: Datum[list[Marker]], QUALITY_SNAPSHOTS:
    Datum[list[SnapshotPoint]], WINDOW, served_at}`. Window vocabulary = landings (`100`, `300`, `all`;
    Leo, 11-04) with its own `_parse_window` vocabulary and `window_chip.js` entry; the x-axis is landing
    ordinal with date ticks.

    **Correction (γ, 2026-11-10).** What shipped, and where each part is homed:
    - "Main ahead of the cursor" counts runs.db landings that the store lacks, never git. The reader
      takes the `(merge_sha, task_id)` keys runs.db records after the cursor landing
      (`shared/src/shared/quality_series/landings.py::recorded_landing_keys`, which reuses α's
      landing-recognition SQL) and subtracts the stored keys. A train of 3 is one commit, so it
      reads "3 landings not yet sampled". A rev-parse could not count that, and it differs from the
      cursor after any non-landing commit. When runs.db cannot be read, or holds a landing event the
      landing rule refuses (an unrecognised train_merged payload, a timestamp without an offset),
      the datum is `stale` with a reason naming the store, never `fresh`.
    - The read side is `dashboard/src/dashboard/data/quality_series.py::read_quality_series`. It is
      `unknown` until a value sample exists: with no sample it says nothing was sampled, and with
      only gaps it gives the newest gap's reason verbatim. It is `stale` when a gap follows the
      newest value, when landings are not yet sampled, or once the value sample is older than
      `::QUALITY_FRESHNESS_BOUND_SECONDS` (2 × 600 s). Otherwise it is `fresh`, as of the newest value
      sample. The two newest samples are read without loading the sample history
      (`dashboard/src/dashboard/data/quality_store.py::newest_samples`).
    - The window is a landing count with its own served type. The parser is
      `dashboard/src/dashboard/api/window.py::parse_landing_window`, which shares one decline rule
      with the day parser. It echoes `WINDOW = {requested, served, landings}`
      (`::ServedLandingWindow`, `landings: null` for `all`), never a `days` field. The vocabulary is
      `dashboard/src/dashboard/api/quality.py::_QUALITY_WINDOWS`.
    - `?project=` takes the root's label or its project id in any spelling `fold_project_token` folds
      (`dashboard/src/dashboard/api/quality.py::_project_root`), because df's label is `dark-factory`
      and its id is `dark_factory`. A missing token, or one that resolves to no configured root,
      answers 200 with an `unknown` `QUALITY` saying so, never an empty series.
    - `QUALITY_MARKERS` and `QUALITY_SNAPSHOTS` are `unknown` Datums whose reasons start "no producer
      has written here" until δ and ι land (they have: §Contract → Markers, Correction (δ), and
      decision 20, Correction (ι)). `read_quality_series` already takes `events`
      (`RegimeEvent`s), so δ only has to supply them. Until then, alarms carry `explained_by: null`
      and `before_after` is `[]`.
    - The access-path guard got a second vocabulary rather than an extended `GUARDED`. The quality
      sources are SQL words, not Python names, so the Load finder could never see them.
      `dashboard/tests/test_datum_access_paths.py::GUARDED_QUALITY_SOURCES` matches the event types in
      non-docstring string constants. `::GUARDED_QUALITY_READS` matches Loads of α's runs.db readers
      imported from `shared.quality_series`. `::_QUALITY_GRANTS` grants the reader, the sampler's
      `_measure_root`, and `data/merge_queue.py`'s three `train_merged` reads (the merge-queue tab's
      train listing and throughput).
    - The client half is ε's. γ adds the route to the boundary suite: the
      `dashboard/tests/_boundary_payloads.py::_quality_family` scenarios, server-half tests for
      sketch rows 3, 4, 5, 10 and 12 in `dashboard/tests/test_boundary_js.py`, and the
      `qualityMetric` / `qualityPayload` builders in `dashboard/tests/js/wire_fixtures.mjs`. It does
      not touch `data.js::endpointsFor` or its `EXPECTED_ENDPOINT_KEYS` pin (now in
      `dashboard/tests/js/data_apply.test.mjs`). A polled row could not name the per-project
      `?project=`, so the registration and the window chip entry are ε's to design.
    - Measured 2026-11-10 against the live df store (3,564 stored landings, host load average ~62):
      one `read_quality_series` call took 0.54–1.30 s, the first call the slowest. A warm split was
      about 0.2 s reading quality.db, 0.06 s counting unsampled landings in runs.db, and 0.24 s for
      the pure view at `window=100`.
16. **Front end.** New `static/redux/tab_quality.jsx` (`tabs.jsx` is at its ceiling); `charts.jsx::LineChart`
    gains a `band` prop (`lo`/`hi` arrays, null holes respected) and a shared `Markers` overlay taking
    server-resolved `ordinal` fractions; `tab_escalation_analytics.jsx` consumes the lifted overlay through
    an adapter from its date labels. No view is computed in JS (`deriveVelocitySeries` is the
    counter-precedent).

    **Correction (ε, 2026-11-12).** What shipped, and where each part is homed:
    - `/api/v2/dashboard/quality` is an on-demand read, never polled: one read costs 0.5–1.3 s, its data
      moves on the sampler's 600 s tick, and a polled row cannot carry `?project=`. It is the `quality`
      row of `dashboard/src/dashboard/static/redux/data.js::ON_DEMAND_KEYS`. The param is the canonical
      query `data.js::qualityQuery` builds (project, window, module, in that order), an opaque identity
      that nothing parses back. The body's keys are fixed while their values depend on the param, so the
      row declares `fields` (`QUALITY`, `QUALITY_MARKERS`, `QUALITY_SNAPSHOTS`), each landed under
      `<FIELD>:<query>` and read from the body by `data.js::fromBody`. `data.js::onDemandReceipt` exposes
      the request's receipt and its `WINDOW` echo. `endpointsFor` and its pins are unchanged.
    - The landing window belongs to the tab, not the global chip. The vocabulary is
      `dashboard/src/dashboard/static/redux/window_chip.js::WINDOW_SETS` (`landings`, default
      `::LANDING_DEFAULT_WINDOW`), and `::TAB_WINDOWS` has no `quality` entry. Two facts force this. An
      on-demand receipt is keyed by its query, not by a path the global chip can look up. And the global
      window is also sent to the day-windowed chrome endpoints. One echo validator,
      `window_chip.js::receiptWindow`, accepts both day and landing echoes, so the label, highlight and
      pending functions are shared.
    - `?module=` drills down on the server. `dashboard/src/dashboard/data/quality_series.py::read_quality_series(module=)`
      keeps only the stored landings whose lines touch the module, and
      `dashboard/src/dashboard/api/quality.py::api_quality` passes the parameter through. The filter
      runs after the freshness check, so "N landings not yet sampled" still describes the whole
      project's store. Train members share modules, so verify units stay whole.
    - The overlay is an HTML layer over the chart (`dashboard/src/dashboard/static/redux/charts.jsx::Markers`,
      wrapped with its chart by `::MarkedChart`). It is positioned from the one `charts.jsx::PLOT_PAD`
      that `LineChart` and `StackedAreaChart` also use. Its decisions live in
      `dashboard/src/dashboard/static/redux/chart_marks.js`: the style for each marker kind, placement
      on a gapped ordinal axis or a date-label axis, the hover text and the legend. The server places
      each marker at a landing ordinal; turning that ordinal into a fraction of the served axis is
      placement (`chart_marks.js::fractionAt`), not a view. Escalation analytics uses the overlay through
      `chart_marks.js::dateLabelMarks`, and its regime marks render exactly the DOM its old
      `RegimeMarkers` did (sketch row 21).
    - The tab is `dashboard/src/dashboard/static/redux/tab_quality.jsx::QualityTab`. Its quality-specific
      decisions live in `dashboard/src/dashboard/static/redux/quality_view.js`: the layout, the text of a
      headline, rule, alarm verdict, before/after comparison and cost-model reading, the chart arrays
      (served verbatim) and each metric's marks. While the tab is open it polls only `/orchestrators`,
      for its project selector (`poll_scope.js::TAB_ENDPOINTS`).
    - Two wire limits are rendered around, not computed. The wire carries no per-landing residual
      series: the cost model is shown as `cost_model.reference_cost_100` and
      `cost_model.residual_median`. The wire carries no occurrence-cap field: mass events reach the
      tab only as the served `artefact` markers, drawn as hatched ranges.
    - Tests: the client half of quality sketch rows 3, 4, 5, 9, 10 and 12 is
      `dashboard/tests/js/boundary_quality.test.mjs`. The tab's render cases are in
      `dashboard/tests/js/jsx_render_quality.test.mjs`.
17. **Item 2: measurement identity.** Schema 3 `params` adds `python_version` and `instrument` (blob
    shas of `scripts/quality_metrics_snapshot.py` and `scripts/source_measures.py`); identity =
    (`as_of_sha`, `params`); a test pins byte-identity below `run_id` and `cost` for two runs at one
    identity; `diff_lines` opens with a "params differ" section and labels the deltas as not attributable
    to code (a report, never a gate: snapshot PRD decision 6). Schema 2 reads as "instrument unknown"
    with the polarity that PRD gives schema 1.
18. **Item 2: the exact-identity skip, argued against the snapshot PRD's decision 5** (Leo, 11-04:
    accepted). Decision 5 forbids "a skip when nothing changed rule" and names a blob cache as the future
    remedy; `plans/merge-lane-quality-prd.md` Correction 7's prohibition is of a content-heuristic skip
    whose "nothing changed" premise nothing proves. The wrapper's skip fires only when a snapshot with
    the **same measurement identity** already exists, and decision 17's test proves that a second run at
    that identity is byte-identical: this is not re-measuring an object already measured, not a judgement
    that nothing changed. The skip is keyed on identity alone; a changed `params` always re-measures.
    Decision 5 stands for everything else: no blob cache in this PRD.
19. **Item 2: placement and home.** `scripts/quality_snapshot_cadence.py` resolves the project's main
    sha, applies decision 18, pins the tree (`git worktree add --detach` under a state home, removed
    after), runs the instrument with the factory's `.venv/bin/python`, writes
    `data/quality-metrics/<project_id>/<as_of_sha>.json`, never commits (snapshot PRD decision 8 kept:
    `/review-all` keeps committing its own baseline to `plans/quality-metrics/`). Units
    `scripts/quality-snapshot@.timer` / `.service` on the `legibility-trickle@` template shape
    (`OnCalendar` 03:45, `Persistent=true`, `Nice=19`, low `CPUWeight=`), one instance per Python
    project (df, solar_challenge, solar_challenge_platform, scoping_intake); the Rust variant is out of
    scope until its G6 gaps are owned. Not coupled to the trickle (an LLM-bearing, committing pipeline;
    heuristic 6). A weekly backfill since 2026-10-08 for df runs once through the same wrapper with an
    explicit sha list (~200 CPU-s per point).

    **Correction (task 10131, 2026-11-25).** The Rust variant is in the cadence, and reify is an
    instance (its install is task 11691). The instrument follows each sha's structure
    (`scripts/quality_snapshot_cadence.py::_instrument_for`, from `git ls-tree <sha> -- pyproject.toml
    Cargo.toml`). A root pyproject.toml means `scripts/quality_metrics_snapshot.py`, so a Python
    project that also carries a Cargo.toml is measured as before. Otherwise a root Cargo.toml means
    `scripts/rust_metrics_snapshot.py` (moved from `skills/review-all/scripts/`) under the rules file
    `scripts/rust_metrics_rules/<project_id>.toml`, and a missing rules file is refused naming it. A tree
    with neither is refused. The choice and the params prediction are per sha, before pinning, because
    the identity depends on the instrument and a `--sha` backfill can span a structure change. The G6
    gaps are owned: params record the measured tokei and lizard versions, `python_version`, the
    instrument's blob sha, the h14 marks and the rules, and not cargo's version, which rustup resolves
    per tree. The file records no absolute root, so decision 17's byte-identity below `run_id` and
    `cost` holds for it. A dirty tree or a moved HEAD is refused, and every failure exits 2. lizard is
    uv-locked in orchestrator's dev group and runs as `python -m lizard`. A reify point costs about
    10 min of wall clock.
20. **Item 2: readers.** `/review-all` Phase 1 step 1's previous-snapshot rule gains "or the newest
    `data/quality-metrics/<project_id>/*.json` whose `as_of_sha` is an ancestor of `AS_OF`, whichever is
    newer" (`skills/review-all/SKILL.md`). The dashboard's `QUALITY_SNAPSHOTS` datum reads both
    directories, renders a sparse step series per project of the `--summary` per-member figures, the h14
    counts, cycle counts, deferred and cycle-closing imports and private patch targets, marks
    `/review-all` baselines and `params` changes, and shows no ranking, target, average or headline line
    count (contract §10; snapshot PRD decision 6).

    **Correction (ι, 2026-11-14).** What shipped, and where each part is homed:
    - The figures have one definition, the instrument's `--summary SNAPSHOT --json`
      (`scripts/quality_metrics_snapshot.py::summary_json`). It aggregates through the same
      `_SUMMARY_COLUMNS` and `_GRAPH_KINDS` as the markdown `--summary`, and each cell carries its typed
      value and its exact markdown text. `h14_marks` names the line mark each heuristic-14 column counted
      files at (`::_H14_COLUMN_MARKS`), so a point's h14 marks and counts come from one source, not from
      the snapshot's recorded params. The dashboard runs it as a subprocess of `sys.executable` on the
      factory checkout's script (`dashboard/src/dashboard/data/quality_snapshots.py::INSTRUMENT_SCRIPT`),
      inside the loop, and never imports `scripts/`.
    - `dashboard/src/dashboard/data/quality_snapshots.py` is the one reader of both homes: the project
      root's `plans/quality-metrics/` (`::BASELINE_HOME`) and `<quality_metrics_dir>/<project_id>/`.
      `quality_metrics_dir` is `dashboard/src/dashboard/config.py::DashboardConfig.quality_metrics_dir`,
      the dashboard's `<project_root>/data/quality-metrics`. With the factory checkout as that root, it
      is `scripts/quality_snapshot_cadence.py::DEFAULT_DATA_DIR`, where the cadence writes. `::scan_root` summarises each
      file, places it at its `as_of_sha`'s commit time, orders the points by commit time, a baseline
      before a nightly file at the same commit, then point id (`::point_order`), and diffs each point
      against the one before it with the instrument's `--diff`. A file the instrument refuses, or whose
      sha git cannot resolve, is served in `unplaced` with its reason: never placed, never dropped.
      Only the instrument's refusal exit (`::INSTRUMENT_REFUSAL_EXIT`, 2) is cached as a refusal or a
      `failed` diff; any other exit, a signal included (`::InstrumentInterrupted`), and a timeout leave
      the file or diff pending, retried by the next scan.
    - Cache keys (`::SnapshotCache`). A summary is reused while the file's size and mtime_ns are
      unchanged. Otherwise it is reused while the file's content digest and the summariser digest are
      unchanged (`::summariser_digest`, sha256 of the instrument and `scripts/source_measures.py`). A
      diff is keyed by both points' identities plus the summariser digest (`::pair_key`). A point's
      identity is its `as_of_sha` and canonical `params` JSON, or its content digest when any params key
      is unknown (`::cache_identity`). What a scan cannot reach before its deadline stays pending.
    - Store: quality.db's `snapshot_points`, `snapshot_diffs` and `snapshot_scans` tables, written by
      `dashboard/src/dashboard/data/quality_store.py::write_snapshot_scan` and
      `::record_snapshot_failure`, and read by `::read_snapshot_state`, `::read_snapshot_diff` and
      `::read_snapshot_identities`. The request path only reads them.
    - Tick: `dashboard/src/dashboard/data/quality_snapshot_sampler.py::refresh_snapshots`, on the
      per-root machinery of `dashboard/src/dashboard/data/quality_root_tick.py` (which also homes
      `FACTORY_REPO`), within `::SNAPSHOT_PER_ROOT_BUDGET_SECONDS` (180 s) per root.
      `dashboard/src/dashboard/loops.py::_quality_loop` runs landings (`collect_quality`), then
      snapshots, then markers (`refresh_markers`), each guarded on its own, so each pass's marker
      derivation carries the instrument markers of that pass's scan.
    - `QUALITY_SNAPSHOTS` is `Datum[SnapshotSeries]` (`quality_snapshots.py::snapshot_datum`), not a
      bare list of points. Before any scan it is unknown, "the snapshot homes of <project> have not been
      scanned yet". When every scan failed it is unknown naming the failure. When a scan found neither
      home holding a file it is unknown, starting "no snapshot yet" and naming both homes (INV-13). It is
      stale when a newer attempt failed (serving the last good scan) or files are not yet summarised or
      placed;
      otherwise fresh as of the scan, aged against `QUALITY_FRESHNESS_BOUND_SECONDS`. Pending diffs do
      not make it stale: each point's diff state says so.
    - Wire (`::SnapshotSeries.to_wire`, `::ScannedPoint.to_wire`, replacing §Contract's
      `SnapshotPoint` sketch): `{points: [SnapshotPoint], unplaced: [{id, file, baseline, reason}],
      pending: {files, diffs}}`, with `SnapshotPoint = {id, file, baseline, as_of_sha,
      committed_at, run_id, params, unknown_params, complete, members: {columns: [header], rows:
      [{member, pseudo, cells: [text]}]}, h14: {soft_ceiling_lines, alarm_lines, at_soft_ceiling,
      at_alarm}, cycles: {cycles, hidden_cycles, typing_cycles}, deferred_imports,
      cycle_closing_imports, private_patch_targets, diff: {previous_id, state, reason}}`. Member cells
      are the instrument's texts only, and no domain row is served. A count the snapshot's schema does
      not record is null. `diff.state` is `first`, `ready`, `pending` or `failed` (`::DiffState`).
    - One point's diff text is served on demand by `GET
      /api/v2/dashboard/quality/snapshot-diff?project=&point=`
      (`dashboard/src/dashboard/api/quality.py::api_quality_snapshot_diff`): PLAIN
      `{QUALITY_SNAPSHOT_DIFF: {point_id, previous_id, state, text, reason}}`, always 200, with state
      `absent` and a reason when the project has no such placed point (`quality_snapshots.py::ServedDiff`,
      `::ABSENT`). Its `dashboard/src/dashboard/payload_budgets.json` entry budgets 590,000 bytes for the
      payload fleet's seeded point (`dashboard/tests/_payload_fleet.py::SNAPSHOT_DIFF_POINT`), whose
      ready diff is the length of a schema-3 snapshot of HEAD diffed against df's 2026-10-08 baseline.
      The client reads it through `dashboard/src/dashboard/static/redux/data.js::ON_DEMAND_KEYS.qualitySnapshotDiff`
      (PLAIN, `fields: ['QUALITY_SNAPSHOT_DIFF']`, retain 8), addressed by `data.js::snapshotDiffQuery`.
    - Instrument markers take the instrument's polarity: unknown never equals unknown.
      `SnapshotIdentity` carries `unknown_params`, and `quality_markers.py::instrument_markers` places a
      marker wherever a params key differs or is unknown on either side, labelling an unknown key
      ` (unknown)` (`::_changed_params`). The marker therefore sits where the point's diff opens "params
      differ", including at a schema-2 → 3 change. `quality_marker_sampler.py::refresh_markers` reads
      the identities from the stored scan. `SnapshotIdentity` also carries the point's `point_id` and
      the `previous_id` its diff is against (`quality_snapshots.py::PointDiff`).
      `quality_markers.py::instrument_markers` pairs each point with that predecessor, ids the marker
      `instrument:<point_id>` and names the point in `source.point`, so two points at one commit never
      share an id. `quality_view.js::snapshotMarks` places the mark by `source.point`, so the mark
      sits on the point whose diff opens "params differ", also when a baseline and a nightly file
      share a commit.
    - Instrument markers are drawn on the snapshot charts and not on the landing charts:
      `dashboard/src/dashboard/static/redux/quality_view.js::qualityMarks` drops them, since
      `quality_markers.py::REGIME_ROLE` gives them no landing-axis role. The snapshot axis is one column
      per point in served order, labelled by its commit date (`quality_view.js::snapshotAxis`), and each
      series is a step (`spark_path.js::axisStepPaths`, the `step` flag of `charts.jsx::LineChart`).
      Baselines are a `baseline` mark kind with its own legend entry (`chart_marks.js`). The chart groups
      are fixed (`quality_view.js::snapshotCharts`): the h14 counts; cycles, hidden and typing cycles;
      deferred and cycle-closing imports; private patch targets.
      `tab_quality.jsx::QualitySnapshots` adds a point selector defaulting to the newest point, its
      heading (`quality_view.js::snapshotHeading`, "instrument unknown" for a schema without
      `instrument`), its member table (`::snapshotTable`), its diff verbatim in a `<pre>`
      (`::snapshotDiffText`), and the unplaced files with their reasons.
    - Tests: sketch row 20's server half is
      `dashboard/tests/test_boundary_js.py::test_quality_sketch_20_snapshot_step_series`, over
      `dashboard/tests/_boundary_payloads.py::_quality_snapshot_family`, which runs the real snapshot
      and marker ticks. Its client half is the `quality #20:` cases of
      `dashboard/tests/js/boundary_quality.test.mjs`. The same family's same-commit scenario, a
      baseline and a nightly file at one commit, is asserted by
      `dashboard/tests/test_boundary_js.py::test_quality_same_commit_instrument_marker_names_the_nightly_point`
      and by the matching `quality #20:` client case, which places the instrument mark at the
      nightly's column.

    **Correction (task 10131, 2026-11-25).** Rust snapshots are served `unplaced` by design. The reader
    summarises every file with the Python instrument, which refuses a `rust-metrics-snapshot` file
    naming its instrument, so a nightly reify file is listed with that refusal: never placed, never
    dropped. reify's "Not placed" list grows one line per night until a Rust series lands (task 11692:
    a Rust `--summary --json` and `--diff` in the reader's wire shape, and the reader dispatching on
    the recorded instrument).
21. **Where statistics live**: in the shared producer, not the dashboard module (Leo, 11-04:
    recommended (ii)). `shared/src/shared/memory_eval_limits.py` is left untouched; the quality
    statistics need Wilson, Newcombe, bootstrap, EWMA, CUSUM and Theil–Sen, none of which it has, and
    importing a memory-eval module from a quality module would make a confusing seam.
22. **Rule fields are structured** (heuristic 12): every served metric carries `rule = {counts,
    excludes, population, window_landings, measured_since, source}`; JS renders the label from them and
    parses nothing.

## Pre-conditions for activating

- None external. The one-datum PRD's leaves 5585–5598 are done; `Datum`, `StatTile({datum, history})`,
  `api/window.py::with_window`, `_BurndownStore`'s value-or-gap shape and the boundary suite exist on
  main `a26991efc9`.
- Producers verified writing in production (INV-13): `merge_finalized` (898 done rows df W40–W44),
  `train_merged` (74), `merge_blocked` (168 post_merge_verify), `review_completed` (since 10-21),
  `merge_verify` (1,335), `flake_occurrence` (1,653 rows in window), `routing_decision` (24,841 all
  time), `config_reload` (26), `runs.code_sha` (since 10-21), `invocation_end.$.turns` (since 04-09).
  The two producers this PRD adds (`charter_class`, `prompt_digest`) have not written; their readers render
  "no producer has written here" until they do (leaf γ's signal includes that state).

## Cross-PRD relationship (G4)

| Other PRD / owner | Direction | Seam mechanism | Owner | Status |
|---|---|---|---|---|
| `plans/dashboard-one-datum-one-path-prd.md` | consumes | `Datum` envelope, `StatTile` history, window datum, sampler value-or-gap contract, `test_datum_access_paths.py` guard | this PRD extends the guard to the quality event types; the other PRD's follow-ups 6469/7443/8187/6926/6253 do not block | wired |
| `plans/quality-metrics-snapshot-prd.md` | extends | schema 3 `params`, `diff_lines` params section, decision 5 (skip, argued in decision 18), decision 8 (kept) | this PRD (leaf η) | queued |
| `plans/escalation-lifecycle-dashboard-prd.md` (Seam 2, regime markers) | consumes and moves | `regime-markers.yaml` schema extension; `load_regime_markers` becomes a delegate of `quality_markers.py`; `RegimeMarkers`/`TimeChart` lifted into `charts.jsx` | this PRD (leaf δ, ε) | queued |
| `plans/dashboard-availability-prd.md` | consumes | request budgets: nothing computes on read; git only in the loop | this PRD honours; no change there | wired |
| `plans/merge-status-durable-non-landed-prd.md` (D7 `absorbed_request_ids`) | reads | `merge_finalized` and `train_merged` payloads as emitted | no change | wired |
| `docs/quality-findings-contract.md` §10–11; `skills/review-all/SKILL.md` Phase 1 | extends | previous-snapshot rule accepts nightly snapshots | this PRD (leaf θ) | queued |
| instruments follow-up item 8 (task 5353, `task_results.review_cycles`) | sibling | none: this PRD reads `review_completed.cycle` and never `task_results.review_cycles` | 5353 | untouched |
| flake ledger θ (3792) and 5875 | sibling | `flake_debt` is not read by this PRD | 3792/5875 | untouched |
| `plans/remote-task-verify-*` (7977) and verify-result cache | none | the sampler and the nightly snapshot consume no verify slot | — | — |

## Contract (B + H)

### Landing record (`shared/src/shared/quality_series/landings.py`)

```
Landing = {project_id, merge_sha, task_id, landed_at (tz-aware UTC), ordinal (int, per project, by landed_at
           then merge_sha), source ('merge_finalized' | 'train_merged' | 'train_attributed'), unit_id (merge_sha of the verify
           unit's tip; == merge_sha for a plain landing), unit_size (int ≥ 1), git_first_parent (bool)}
           + late_claim, prev_landed_at, lines_base, base_sha (see the Correction below)
landings(runs_db, repo, since_cursor) -> LandingBatch(landings, git_check, next_cursor)
    # ordered; since_cursor=None is the full history; may re-emit late claims and off-first-parent
    # landings, so consumers upsert on (project_id, merge_sha, task_id); the next call's
    # since_cursor is next_cursor, never main's HEAD
```
Invariants: one row per `(project_id, merge_sha, task_id)`; `unit_size == len(members)` for a train;
every member of a unit shares `unit_id`; `git_first_parent` is False for a landing whose sha is not on
main's first-parent line (served as the disagreement count, never dropped).

**Correction (α, 2026-11-04).** Measured on the df runs.db and git; the shipped shape is
`shared/src/shared/quality_series/landings.py::landings`.
- The key is `(project_id, merge_sha, task_id)`. A train lands as one merge commit and its members have
  no `merge_finalized done` row (0 of 287), so every member carries `merge_sha == unit_id ==
  train_merged.merge_commit_sha`; per-member lines are not separable, so members share the merge
  commit's lines and modules (consumers pairing cost with lines aggregate per `unit_id`).
- Chain units are not formed: `merge_verify.$.chain_items` is a count, not member ids, and 4 of the 5
  chain-verify shas never reached main. A chain landing is a unit of one.
- Lines are measured against a typed `lines_base`: a merge's first parent; for a single-parent
  (fast-forward) landing, the nearest older first-parent commit that is itself a landing (its own first
  parent is the task's previous commit); off the first-parent line, unmeasurable (None).
- The signature is `landings(runs_db, repo, since_cursor, *, project_id=None, ...) -> LandingBatch(landings,
  git_check)`; `project_id` defaults to the repo root's project id (its basename), and the batch carries
  the git cross-check counts. `since_cursor` has no default; `None` means the full history (every
  landing in the store, ordered by landed_at then merge_sha), the promise
  `plans/instruments-honesty-prd.md` decision 2 relies on.
- (2026-11-09) A **late claim** is a `merge_finalized done` row naming a sha that an earlier event
  already claimed for another task. The full df history has 5: 2980@d397ce031f (first claimed by 2913),
  5267 and 6042@100e526e15 (5963), 5149@0c8596de4c (4152), 6677@18fd0e0047 (3723). For 5149, 5267
  and 6677, `git log -1 --format=%P` shows the task's own `Merge task/<id> into main` commit as the
  claimed sha's first parent, and no runs.db landing names that commit. 2980's own merge
  (95abbf6df8) is a separate landing. 6042's own merge (51fcedc570) is on main and no runs.db
  landing names it. A late claim stays a landing, because the task left the merge queue with main
  advanced. It forms its own unit of one (`late_claim`, with an opaque `unit_id` compared only for
  equality) with unmeasurable lines, and `git_check.late_claims` counts it in the disagreement. See
  `shared/src/shared/quality_series/landings.py::landings`.
- (2026-11-09) Late claims and off-first-parent landings are emitted by `landed_at`, after the newest
  first-claim landing at or below the cursor, so a later cursor may re-emit one. Consumers upsert on
  `(project_id, merge_sha, task_id)`. This replaced the original sketch's "never re-emits a sha ≤ cursor".
- (2026-11-09) **Which sha is the cursor.** A consumer resumes from `LandingBatch.next_cursor`: the
  merge_sha of the newest first-claim landing emitted, or the call's cursor in full when none was. It
  must never store main's HEAD. A landing's runs.db event trails main's ref update by 38 s to 3m52s
  (measured above), so with a 600 s loop a commit at or below HEAD is routinely not yet a recorded
  landing, and a HEAD cursor would skip it for good. Until its event is written, such a merge counts in
  `git_check.merges_without_landing`, so that count is transient at the top of main. The Sketch's
  "stale when main is ahead of the cursor" therefore means recorded landings above the cursor, not
  first-parent commits. See `shared/src/shared/quality_series/landings.py::landings`.
- (2026-11-09) A unit's members are consecutive in ordinal order, and
  `shared/src/shared/quality_series/rows.py::rows_for` refuses input that splits, shortens or repeats
  a unit, before any git work.
- (2026-11-09) `train_merged` has two payload shapes. A coalesced train carries `member_task_ids` and
  `merge_commit_sha`. A member that passes solo after the train's union verify fails
  (`orchestrator/src/orchestrator/workflow.py::_attribute_train_failure`) carries `verdict =
  'attributed'` and `merge_sha` under the member's own `task_id`. It advanced main alone, so it is a
  landing with source `train_attributed` and is its own unit. Any other shape raises
  `UnrecognisedTrainEvent`, which names the event ids; the store is never read past it. The full df
  history had 0 attributed events on 2026-11-09.

### Per-landing row (`shared/src/shared/quality_series/rows.py`)

```
LandingRow = Landing + {
  outcomes: {rejected: bool|None, rejection_events: int|None, reviewed: bool|None,
             review_blocking: bool|None, flake_confirmed: bool|None, flake_real_red: bool|None,
             flake_rows: int|None, reverify_count: int|None, verify_failed_rows: int|None},
  cost:     {all_role_usd: float|None, by_role: ((role, usd), ...), implementer_invocations: int|None,
             execute_iterations: int|None, turns: int|None, turns_capped: bool, code_lines: int|None,
             src_lines: int|None, test_lines: int|None, review_rounds: int|None, review_rounds_source:
             'review_completed'|'disk_counter'|None, charter_class: str|None, charter_class_source: ...},
  modules:  [{module, src_lines}],
  rule_vintage: SourceEpochs   # one first-row timestamp per source, not per metric}
rows_for(landings, runs_db, repo, git_budget_s) -> list[LandingRow]
```
Invariants: `None` means "source not started or not applicable", never 0; `rejected`/`reverify_count`
are the unit's values copied to every member; `all_role_usd is None` iff the task has no `invocations`
row; `code_lines` follows decision 6's path classes; every window is `(prev_landing_time(task),
landed_at]`.

**Correction (α, 2026-11-09).** The block above was widened in place to the shipped shape. Every
outcome field, `implementer_invocations` and the three line fields are Optional, because one epoch rule
applies uniformly: a field is None when its source has not started at the landing (lines: when the
base is unmeasurable). So quality.db columns for them are nullable. `rule_vintage` is keyed by
source, not by metric: a consumer maps each metric to the source it reads. `by_role` is a tuple of
(role, usd) pairs. The single homes are `shared/src/shared/quality_series/rows.py::Outcomes`,
`::Cost` and `::SourceEpochs`, with their `__post_init__` invariants. `SourceEpochs` and the
Landing's `landed_at`/`prev_landed_at` are timezone-aware datetimes; ISO text is rendered only where a
row is written to quality.db or printed.
- (2026-11-09) The `rejections` epoch is the first categorised `merge_blocked` of any category, so a
  project that never has a post-merge rejection reads 0/n, not unknown. On df and reify that is the
  same instant as the first `post_merge_verify` rejection (2026-07-19T17:49:40Z and
  2026-07-20T02:18:42Z), so neither series moves. The `flake_occurrence` epoch stays the table's first
  row, and the table records only discriminated failing tests, so it is outcome-conditioned. A
  project that never has one serves `flake_*` = None for every landing, indefinitely, and its series
  starts on a positive observation, which biases small projects (reify, the solar repos) upward.
  Render that as "no producer has written here", never as 0.
- (2026-11-09) `execute_iterations` sums the `task_results` rows of the dispatches that produced the
  landing (`shared/src/shared/quality_series/rows.py::_landing_dispatches`): the window's rows that did
  not report `done`, plus the landing dispatch's own row. `task_results` is written when a dispatch
  ends, after its merge lands, so that row is the task's first row after `landed_at`, counted when it
  reports `done`. A `done` row inside a window is the previous landing's dispatch row and is not
  charged again. On the 151 df W44 plain landings the dispatch row trailed the landing event by 12 s
  at the median and about 12 min at p99. The strict window alone never counted it: W44 had 73 of 234
  landings at None against 21 with no implementer invocation; with the dispatch row, 19. Two
  residuals. A row computed before its landing dispatch's row is written lacks it, so β must
  re-measure a stored row whose landing is younger than that lag, or accept the loss; decision 14's
  upsert allows the re-measure. And a landing whose own dispatch wrote no row can claim the task's
  next landing's `done` row, because `task_results` is keyed `(run_id, task_id)` with `INSERT OR
  REPLACE`: 7 of the 3,527 df landings in the full history (2026-11-09).

### Pure statistics (`shared/src/shared/quality_series/stats.py`)

`wilson_interval(k, n, z=1.96)`, `newcombe_difference(k1, n1, k2, n2)`, `content_seed(task_ids)`,
`bootstrap_interval(values, stat, seed, B=1000)`, `ewma_series(xs, lam, z0)`, `ewma_limits(p0, lam, L, t)`,
`cusum_alarms(xs, p0, p1, h) -> [(alarm_idx, onset_idx)]`, `cusum_design(p0) -> (2p0, p0/2, 5)`,
`theil_sen(xs, ys)`, `reference_cost(lines, costs, ref=100, min_lines=5)`, `log_residuals(...)`,
`cap_occurrences(counts, baseline_median, floor=20)`, `regime_segments(landings, markers, series)`,
`baseline_rate(segment_xs, n_base=200, n_min=100) -> (p0, 'frozen'|'provisional'|None)`,
`block_rate_datum(xs, task_ids, n_block=100, n_min=30)`, `before_after_rate(...)`, `before_after_cost(...)`,
`explain_alarm(onset_idx, onset_at, markers, k=25, days=3)`. All deterministic for equal inputs; no
module-level state; stdlib only.

**Correction (α, 2026-11-09).** The shipped signatures differ from the list above in three places
that γ and δ build on; `shared/src/shared/quality_series/stats.py` is the single home.
- `cusum_design(p0) -> CusumDesign(p1_up, p1_down, h)` with `p1_up = min(2·p0, (1 + p0)/2)`: the
  doubling up to p0 = 1/3, and halfway from p0 to 1 above it, because 2·p0 reaches 1 at p0 = 1/2,
  where the Bernoulli log-likelihood ratio is undefined. `p1_down = p0/2`, `h = CUSUM_H = 5`, and a
  p0 outside (0, 1) is refused (`::cusum_design`).
- Markers reach the statistics as `::RegimeEvent(event_id, at, until=None, series=None,
  artefact=False)`. `series=None` applies to every series, and an artefact is a range `[at, until]`.
  δ's markers are converted to it. `regime_segments(landed_at, events, series) ->
  RegimeSegments(segments, excluded)` takes the landings' `landed_at` datetimes, not landing records.
  An event's boundary is the first landing at or after its `at`, and an artefact's landings are
  `excluded` (`::regime_segments`).
- `explain_alarm(onset_idx, onset_at, events, landed_at, k=25, days=3) -> event_id | None` takes the
  same `RegimeEvent`s plus the required `landed_at` sequence, which places each event on the landing
  axis. Among events within ±k landings or ±days, the nearest in landings wins, then the nearest in
  time, then the smallest `event_id` (`::explain_alarm`).
- The other return shapes are typed, never bare tuples of strings: `baseline_rate` returns
  `(p0, BaselineState | None)`, `block_rate_datum` returns `RateDatum`, and `before_after_rate` /
  `before_after_cost` return `Effect` / `CostEffect` or `NotYet`. `cost_fit(lines, costs, min_lines=5)`
  exposes the log–log fit that `reference_cost` evaluates.

### Wire shape (`dashboard/src/dashboard/data/quality_series.py::QualitySeries.to_wire`)

```
{axis: [{ordinal, merge_sha, task_id, landed_at, unit_id}],
 metrics: {<metric_id>: {rule: {counts, excludes, population, window_landings, measured_since, source},
                         unit, points: [number|null], rolling: {center, lo, hi, n}, ewma: {line, ucl},
                         alarms: [{ordinal, onset_ordinal, direction, explained_by: marker_id|null}],
                         baseline: {p0, state: 'frozen'|'provisional'|null, since_ordinal},
                         headline: Datum(number|{k,n})}},
 cost_model: {a, b, reference_cost_100, residual_median, state},
 modules: [{module, landings, metrics: {...}}],
 before_after: [{marker_id, n_before, n_after, effect, lo, hi, state, eta_days, min_detectable}]}
Marker = {id, at, ordinal|null, kind, scope: project|'fleet', series: [..]|null, until|null, label,
          source: {type, role?, path?, file?, point?}, ref}
SnapshotPoint = {as_of_sha, committed_at, params, complete, baseline: bool, members: {...}, h14: {...},
                 cycles: {...}, deferred_imports, cycle_closing_imports, private_patch_targets}
```
`validate_datum` runs at shaping; a metric whose `measured_since` is after the window start serves
`null` points before it and `headline.state='unknown'` with the reason naming the source date.

**Correction (γ, 2026-11-10).** The shipped wire extends the block above, and it replaces two of
its shapes: the headline value and the `modules` entries. Its single home is
`dashboard/src/dashboard/data/quality_series.py::QualitySeries.to_wire`.
- Replaced: a headline's value is `{form: rate | k_of_n | mean | median, n, k, value, lo, hi}`,
  not `number|{k,n}`. `k` is the event count of a rate and null otherwise. The band is the Wilson
  interval for a rate, and a bootstrap seeded by the window's task ids for a count or a cost.
- Replaced: `modules` entries are flat `{module, landings, tasks, allocated_lines, allocated_usd,
  usd_per_100_lines, ranked}`. There is no `metrics` key.
- Added: each axis point carries `git_first_parent` and `late_claim`. Off-first-parent landings and
  late claims stay on the axis (sketch row 3).
- Added: each metric carries `kind` (`rate` | `count` | `cost`), so a chart type is never inferred
  from an id.
- Added: `before_after` entries carry `metric`.
- Added: `QualitySeries` carries a top-level `git_check = {off_first_parent,
  merges_without_landing, late_claims, disagreement}` taken from the newest value sample, or null.

"No producer has written here" (INV-13) is a structured state: `rule.measured_since` is null, the
points are null, and the headline is `unknown` with a reason starting with that phrase. A series
flips by data, with no code change. `charter_blocked` flips once any stored row carries
`charter_class_source = 'charter_class'`; a source flips once it has a `SourceEpochs` epoch.
`reverts` stays in that state until `late_events` has a writer. `review_rounds_ge2` and
`execute_iterations` have no source epoch: they are measured from the first stored landing that
carries the value. Until one does, the source has a producer, so the headline does not say "no
producer has written here". Its reason names what no stored landing carries, for example "no stored
landing of this project carries a review round count" (`::Since`).

Baseline, EWMA, CUSUM and the cost model run over the project's full stored history, and the window
only slices what is served. The headline is always the last-100-measured block
(`rule.window_landings = 100`), whatever the window chip says. Counts are per verify unit: the
value sits on the unit's head landing and is 0 on the other members. The cost model fits per-unit
points, at most 200 baseline units. `::validate_quality_series` refuses, with `VALUE_CONTRACT`, an
array whose length differs from the axis, an unordered axis, or an alarm off the served axis.

This amends decision 13's "absent below" for the baseline in force. A regime segment's own
baseline (p0, or the cost model) takes force once that segment has ≥100 measured landings (≥100
costed units for the cost model). Until then the previous segment's baseline stays in force, while
the CUSUM still resets at the marker. That keeps a shift just after a marker alarmed and explained
(sketch row 9). The served `baseline` and `cost_model` are the ones in force at the newest landing,
and `baseline.since_ordinal` is the start of the segment that measured it, which can be before the
newest marker. "Absent" means only that no segment has yet reached 100. Artefact-excluded landings
are dropped from the EWMA and CUSUM inputs. Homes:
`dashboard/src/dashboard/data/quality_series.py::_control_chart` and `::_cost_analysis`.

### Markers (`dashboard/src/dashboard/data/quality_markers.py`)

`derived_markers(runs_db, project_id, snapshots) -> list[Marker]` (decision 11 rules, idempotent, persisted
to `markers_derived` by the loop with a per-(project, role) last-seen key); `load_curated_markers(path)
-> (list[Marker], parse_failures)` fail-soft, unknown keys ignored, old entries valid with
`kind='regime'`, `scope='fleet'`, `series=None`; `resolve_ordinals(markers, axis)` sets `ordinal` to the
first landing at or after `at`.

**Correction (δ, 2026-11-11).** What shipped, and where each part is homed. Symbols prefixed `::`
are in `dashboard/src/dashboard/data/quality_markers.py`.
- `QUALITY_MARKERS` is `Datum[MarkerStream]`, not a bare marker list. Its value is `{markers,
  availability, prompt_coverage, curated_parse_failures, skipped_records}` (`::MarkerStream.to_wire`).
  `availability` holds the role-default fallbacks, served apart from the markers
  (`::AvailabilityFlag`: role, from_at, until_at, decisions, model). `prompt_coverage` is
  `{state: written | not_yet_written, since, roles_py_landings, counted_since, reason}`
  (`::PromptCoverage`). It is written from the first routing decision that carries a prompt digest.
  Until then it counts the first-parent `main` merges touching
  `orchestrator/src/orchestrator/agents/roles.py` in the factory checkout since the newest in-scope
  curated `prompt` entry, else since the project's first routing decision. If git cannot give a
  count, it gives the reason instead. The datum is unknown until the marker tick has derived the
  project once. It is stale while the routing fold is incomplete or the newest refresh failed
  (`::marker_datum`).
- `Marker` adds `until_ordinal` (the last landing at or before an artefact's `until`) and `tasks`.
  `scope` is the project id or `fleet`. `source` is `{type, ...the details that type carries}`
  (`::MarkerSource`). Ordinals are resolved at serve time against the project's full stored landing
  axis and never stored (`::resolve_ordinals`). The placement is
  `shared/src/shared/quality_series/stats.py::regime_segments`'s.
- Kind alone sets the regime role (`::REGIME_ROLE`). model, effort, budget, turns, prompt,
  reviewer_policy, routing_rule, cli and regime are boundaries. artefact is an exclusion range.
  deploy and instrument are not landing-axis events. Derived markers carry `series = null`, so each
  is a regime event for every series. The route passes the stream's `regime_events()` to
  `read_quality_series` (`dashboard/src/dashboard/api/quality.py::api_quality`). Before the
  project's first derivation, when `QUALITY_MARKERS` is unknown, it passes the curated markers in
  the project's scope instead, so a curated artefact is excluded from the start
  (`dashboard/src/dashboard/api/quality.py::_regime_events`).
- Steps (`::fold_routing_decisions`): a role's steps are run-length encoded from its decisions
  with `source_layer ∈ {config, role_default}` that no policy rule matched (`rule_id` null).
  `orchestrator/src/orchestrator/routing.py::resolve_route` applies a matched rule's effort,
  budget and turns even when it refuses the rule's model, which leaves the layer `config` or
  `role_default`. Such a row feeds only its rule's span. A row naming a layer outside
  `::SourceLayer` is skipped and counted.
- Persistence (decision 11, in `::_persists` and `::_counted_groups`): a non-start step counts iff
  it has ≥3 decisions and either spans ≥24 h, or the next step changes a field it did not. The span
  runs to the next step's first dispatch, or for the open step to the fold's newest decision.
  Role-default runs bracketed by equal config steps are removed first and served as availability
  flags. Kind is the first changed field by precedence model > effort > prompt > budget > turns,
  and the label lists every changed field. An absent prompt digest never splits a step.
- Dating (`::_cause`): a routing marker is dated at the earliest `config_reload` in the same
  project's runs.db that names a changed field's config path, within 48 h before the first
  dispatch. With no such reload it is dated at the first dispatch. A git commit is never a dating
  source. Only an applied `review.reviewer_briefing` change is a standalone marker
  (`reviewer_policy`). A policy rule's disappearance is a marker once the rule has not fired for
  `::RULE_QUIET_DAYS` (7) at the fold's newest decision.
- Store: the "per-(project, role) last-seen key" is the stored routing fold. quality.db holds it in
  `routing_steps`, `routing_rules` and `marker_state`. `marker_state` carries the cursor, the fold
  bounds, digest_since, completeness, the skip counts, the prompt coverage and
  refreshed/attempted/failure. `markers_derived` is reshaped to `(project_id, marker_id, kind, at,
  label, source, ref)` with no ordinal column. `_QualityStore.open()` drops and recreates the β
  table (`dashboard/src/dashboard/data/quality_store.py::ensure_marker_tables`).
- Tick: `dashboard/src/dashboard/data/quality_marker_sampler.py::refresh_markers` runs after
  `collect_quality` in `dashboard/src/dashboard/loops.py::_quality_loop`. Each tick folds at most
  `MARKER_ROUTING_BATCH` (500,000) routing rows per root and re-derives every marker from the fold
  plus the small sources. Measured 2026-11-12, df's 27,152 routing rows fold in 0.32 s, so a cold
  start completes in one tick. The tick resumes from the stored fold alone
  (`dashboard/src/dashboard/data/quality_store.py::read_routing_fold`). A stored fold that no
  longer decodes is folded again from the start, and that root's write replaces it. Both quality
  ticks share their per-root machinery (`dashboard/src/dashboard/data/quality_root_tick.py`).
- `load_curated_markers(path)` returns `CuratedMarkers(markers, parse_failures)`. `kind` takes the
  whole marker vocabulary. `until` (artefact only) is the inclusive end of its UTC day. Every
  rejected entry is counted. `derived_markers(runs_db, project_id, snapshots)` is the stateless full
  derivation, equal to folding in batches.
- The instrument rule (f) takes `SnapshotIdentity` values (`::instrument_markers`). The loop passes
  none until ι supplies a snapshot reader. ι has: see decision 20, Correction (ι, 2026-11-14).

### Orchestrator fields

- `task_results.charter_class TEXT NULL` (additive column with `CREATE TABLE IF NOT EXISTS` + `ALTER`
  guard on the `_ADDED_*` pattern), value ∈ {`under_specified`, `stale_charter`, `plan_files_untouched`};
  the same key on the `task_blocked` event payload and the escalation record's `detail`.
- `routing_decision.data.prompt_digest: str` (64 hex), computed by one function
  (`orchestrator/src/orchestrator/agents/prompt_digest.py::digest_for_role`) over the role's constant
  prompt parts; absent → the marker reader reports `prompt_digest: not yet written`.

**Correction (ζ, 2026-12-05).** What shipped, and where each part is homed:
- `task_results.charter_class` is migrated by
  `orchestrator/src/orchestrator/run_store.py::RunStore._migrate_task_results_charter_class`. The
  table lives in `run_store.py`, not `event_store.py`. The enum is
  `shared/src/shared/quality_series/rows.py::CharterClass`, imported by the writer.
- There is no `task_blocked` event. The class rides the `task_completed` payload. The key is
  present-and-null when unclassified, and absent on events written before ζ.
- The escalation carries it as the first `charter_class: <value>` line of the `detail` of every
  escalation `TaskWorkflow._mark_blocked` files. A held unattributed already-done block files none
  of its own: its `provenance_unattributed` L1 comes from
  `orchestrator/src/orchestrator/merge_lane/landing_evidence.py::file_unattributed_landing_escalation`
  and carries no class, though `task_results` and the event do.
- All four "Architect reported task already done … but …" refusal arms are `stale_charter`, agreeing
  with the backfill prefix: git could not answer, not reachable, `delivered_checks` absent, and not
  attributed. Malformed reports and `Architect already_done rejected:` stay unclassified.
- The `plan_files_untouched` site is the
  `orchestrator/src/orchestrator/merge_lane/gates.py::plan_files_not_touched_reason` block in
  `TaskWorkflow._submit_to_merge_queue`.
- `prompt_digest` is emitted by both `routing_decision` writers:
  `TaskWorkflow._record_routing_decision` and
  `orchestrator/src/orchestrator/routing_dispatch.py::resolve_and_record_route`. It covers the
  resolved system prompt (artifact pins included) plus the string constants compiled into the role's
  briefing builders (`orchestrator/src/orchestrator/agents/prompt_digest.py::ROLE_BRIEFINGS`), into
  the orchestrator-package functions they name, transitively, and into the module constants any of
  them name. The key is null when the digest cannot be computed (a warning is logged); the routing
  record still lands.
- `deep_reviewer` and `unblock_auto` digest their system prompt alone, because their briefings are
  assembled in modules that import `routing_dispatch`.
- Text a builder reaches only through a function outside the orchestrator package (`shared`, the
  stdlib) is not digested, so an edit there moves no digest. Log and error strings inside followed
  functions are digested, so the digest errs toward moving.
- An interpreter upgrade can step every digest once.

### Snapshot identity (`scripts/quality_metrics_snapshot.py`)

`params = {complexipy_version, python_version, instrument: {quality_metrics_snapshot: <blob sha>,
source_measures: <blob sha>}, h14_soft_ceiling_lines, h14_alarm_lines}`; `SCHEMA_VERSION = 3`;
`measurement_identity(snapshot) -> (as_of_sha, params)`; `diff_lines` first section `params differ: …`
when identities' `params` differ. `scripts/quality_snapshot_cadence.py --root <project_root>
--project-id <id> [--sha <sha> ...]` exits 0 with `already measured: <sha> <identity>` on a hit.

## Boundary-test sketch (B + H) — the integration gate κ's signal

| # | scenario | preconditions | postconditions |
|---|---|---|---|
| 1 | A plain landing becomes a row within one tick | df runs.db has a `merge_finalized done` row newer than the cursor; main contains its sha | `quality.db.landings` gains exactly one row keyed by that sha; `sample_state` is a value row with cursor = that sha; `/api/v2/dashboard/quality?project=dark_factory` serves it at the last ordinal with `state='fresh'` |
| 2 | A train of 3 becomes 3 landings and one verify unit | a `train_merged` row with 3 `member_task_ids` and one `merge_verify` under the tip | 3 rows share `unit_id`, `unit_size=3`; `reverify_count` equal on all three; the window's verify-unit count rises by 1, landings by 3 |
| 3 | Git disagreement is served, not dropped | a landing whose sha is a fast-forward (not a merge) on first-parent | row present with `git_first_parent=True`; a Merge-subject commit with no runs.db row raises the disagreement count in the datum's rule, no row is invented |
| 4 | A source that has not started renders unknown | window entirely before 2026-10-21 | `reviewer_blocking.points` are all `null`; `headline.state='unknown'` with reason naming 2026-10-21; nothing is 0 |
| 5 | Small n renders "k of n" | a project with 40 landings | headline value `{k, n}` with a Wilson band; no EWMA limits, no CUSUM, no before/after; state `fresh` |
| 6 | Artefact range excluded | curated marker `kind: artefact, until:` covering 2026-10-16 with `series: [flakes_confirmed]` | landings inside are served with `in_artefact=true`, excluded from `baseline`, `alarms` and `before_after`; the chart hatches them |
| 7 | Derived marker for the 7972 reviewer flip | df and reify runs.db | one marker per project, role `reviewer_comprehensive`, kind `effort`, `at` = first xhigh/90 dispatch (df 2026-11-01T08:58Z, reify 10:37Z), `ordinal` resolved; the reify marker is not dated from df's commit |
| 8 | De-noising drops a one-dispatch fallback | df merger `role_default` step of 2026-10-27 13:46 (n=1) | no marker; the availability flag is served separately |
| 9 | Alarm explained vs unexplained | synthetic Bernoulli vector with a known shift at index i and a marker at i−10 | `alarms[0].explained_by` is that marker; the same vector with the marker at i−100 yields `explained_by=null` |
| 10 | Deterministic bands | the same window served twice | `rolling.lo/hi` and `before_after.lo/hi` byte-equal (content seed) |
| 11 | Gap row on failure | a project root whose runs.db is locked or git absent | `sample_state` gap row with the verbatim reason; datum `state='stale'` with age; no zero row |
| 12 | Main ahead of cursor | 3 landings land between ticks | read side reports `state='stale'`, reason "3 landings not yet sampled"; next tick clears it |
| 13 | Retention never touches quality.db | `downsample_metrics` runs | `landings` row count unchanged; a test pins `quality.db` absent from `_DOWNSAMPLE_TABLES` |
| 14 | Block class written | an architect blocks a task as unactionable in a dispatched run | `task_results.charter_class='under_specified'`, the `task_blocked` event and the escalation carry it; the charter series' next row reads it with `source='charter_class'` |
| 15 | Prompt digest written and stepped | a dispatch after a `roles.py` prompt-constant edit | `routing_decision.data.prompt_digest` differs from the previous dispatch of that role; after 3 dispatches a `kind='prompt'` marker appears |
| 16 | Snapshot identity | two cadence runs at one sha with equal params | second exits 0 `already measured`; the first's file is byte-identical below `run_id`/`cost` to a forced re-run |
| 17 | Params differ labelled | diff of a schema-2 snapshot against a schema-3 one | `--diff` opens with `params differ: instrument unknown → …`; measure deltas carry the not-attributable label; exit 0 |
| 18 | Live-main hazard avoided | main moves during the nightly run | the run measures the pinned worktree and exits 0; the worktree is removed |
| 19 | `/review-all` previous = newest nightly | `data/quality-metrics/dark_factory/` holds a snapshot newer than `plans/quality-metrics/*.json` | Phase 1 names the nightly file as the previous snapshot |
| 20 | Snapshot step series | three snapshots at three shas, one with changed `params` | `QUALITY_SNAPSHOTS` serves three points ordered by `committed_at`, a `kind='instrument'` marker at the params change, baselines flagged |
| 21 | Escalation tab unchanged | existing regime markers | the escalation-analytics charts render the same three 07-15 markers through the lifted overlay |

## Decomposition plan

Sizing per the overlay's bands (300–1,500 LOC, ≤10–12 files per leaf). Labels are intra-batch; every leaf
cites `docs/code-quality.md` heuristics by name in its brief where they bind (notably *well-defined
purpose*, *structured data instead of meaningful strings*, *files make internal sense in isolation*).

- **α — Shared producer: landings, verify units, per-landing rows, statistics.**
  Modules: `shared/src/shared/quality_series/{landings,rows,stats,git_lines,__init__}.py` + tests.
  Signal (leaf-shaped CLI, run against the live df store): `python -m shared.quality_series --root
  /home/leo/src/dark-factory --since <sha>` prints one row per real landing since that sha with
  `unit_size`, outcome flags and cost terms, and reports the git first-parent disagreement count; the
  numbers for W44 reproduce the design note's §2–§3 trial tables under their stated rules (rejections
  per 100 landing-attributed, confirmed flakes, review rounds share) within the rule change from
  commit-time to event-time anchoring, which the output states. Verifies that `train_merged.timestamp`
  is main's advance (decision 2) and records the finding in its brief's return. Includes the disk-counter
  and regex backfill sources stamped by `source`. Prereqs: none.
- **β — quality.db store and the 600 s sampler loop.** Modules: `dashboard/loops.py` (`_QualityStore`,
  `_quality_loop`), `dashboard/config.py` (`quality_db`), `dashboard/app.py` (lifespan spawn, a few
  lines), `dashboard/tests/test_lifespan_samplers.py`, `test_retention.py` (pin), new store tests.
  Intermediate: unlocks γ. Signal it must still show: after a real df landing, within one tick a row
  with that sha exists in `quality.db` and a value `sample_state` row names it (sketch rows 1, 11, 13).
  Prereqs: α.
- **γ — Reader, endpoint, window vocabulary, access-path guard.** Modules:
  `dashboard/src/dashboard/data/quality_series.py`, `api/quality.py`, `api/window.py` (landing
  vocabulary), `tests/test_datum_access_paths.py` (extend `GUARDED` to the quality event types),
  boundary payload builders. Signal: `GET /api/v2/dashboard/quality?project=dark_factory&window=100`
  returns a validated `Datum[QualitySeries]` with one axis point per landing in `quality.db`, `unknown`
  headlines before each source's epoch, `stale` with "N landings not yet sampled" when main is ahead
  (sketch rows 3, 4, 5, 10, 12); the charter and prompt-derived figures render "no producer has written
  here" until ζ fires (INV-13). Prereqs: β.
- **δ — Markers: derived stream, curated schema extension, one reader, server-side ordinals.** Modules:
  `data/quality_markers.py`, `regime-markers.yaml` (+ `project/kind/until/series`; first new entry = the
  10-16 disk-full artefact), `data/escalation_analytics.py` (delegates `load_regime_markers`),
  `loops.py` (`markers_derived` refresh in the quality loop), `api/quality.py` (`QUALITY_MARKERS`).
  Signal: the endpoint serves the 7972 reviewer flip as a derived `effort` marker per project with the
  measured first-dispatch times, drops the df merger 10-27 fallback, and the disk-full artefact range
  excludes its landings from the flake baselines (sketch rows 6, 7, 8). Prereqs: γ.
- **ε — Quality tab and chart primitives.** Modules: `static/redux/tab_quality.jsx` (new),
  `charts.jsx` (`band` prop, shared `Markers` overlay), `tab_escalation_analytics.jsx` (adapter),
  `app.jsx`, `poll_scope.js`, `data.js`, `window_chip.js`, `index.html`, `tests/js/boundary_quality.test.mjs`,
  the static-asset pins. Signal: the Quality tab renders for df the five outcome tiles with bands and the
  change-cost charts with markers from the live endpoint; the escalation-analytics charts still show
  their three 07-15 markers (sketch rows 9, 21). Prereqs: δ.
- **ζ — Orchestrator: typed `charter_class` and `prompt_digest`.** Modules:
  `orchestrator/src/orchestrator/workflow.py` (the four architect block sites), `event_store.py`
  (`task_results.charter_class`, event payload), `escalation` record detail, `routing_dispatch.py`,
  new `agents/prompt_digest.py`, tests. Signal: in a dispatched run on main, an architect block writes
  `charter_class` to `task_results`, the `task_blocked` event and the escalation; every new
  `routing_decision` row carries a 64-hex `prompt_digest` that changes when a role's prompt constant
  changes (sketch rows 14, 15). Prereqs: none (parallel to α–ε); κ depends on it.
- **η — Snapshot identity: schema 3, identity test, labelled diff, cadence wrapper.** Modules:
  `scripts/quality_metrics_snapshot.py`, `scripts/source_measures.py` (version read), new
  `scripts/quality_snapshot_cadence.py`, `tests/scripts/test_quality_metrics_snapshot.py`,
  `plans/quality-metrics-snapshot-prd.md` (correction block citing decision 18 and this PRD). Signal:
  two wrapper runs at one sha on df: the second prints `already measured` and exits 0; `--diff` of the
  10-08 schema-2 snapshot against the new one opens with `params differ` and exits 0 (sketch rows 16,
  17, 18). Prereqs: none.
- **θ — Nightly timer, weekly backfill, `/review-all` previous-snapshot rule.** Modules:
  `scripts/quality-snapshot@.timer`/`.service`, an install note in `OPERATIONS.md`, the one-off backfill
  invocation (weekly shas since 2026-10-08 for df), `skills/review-all/SKILL.md` Phase 1 step 1. Signal:
  `systemctl --user list-timers` shows `quality-snapshot@dark_factory.timer`; the morning after enabling,
  `data/quality-metrics/dark_factory/` holds a snapshot at that night's main sha and the backfill points
  exist; a dry `/review-all` Phase 1 names the nightly file as previous (sketch row 19). Prereqs: η.
- **ι — Snapshot step-series datum and tab section.** Modules: `data/quality_snapshots.py`,
  `api/quality.py` (`QUALITY_SNAPSHOTS`), `tab_quality.jsx` section, `quality_markers.py`
  (`instrument` kind). Signal: the tab shows the df step series with the 10-08 baseline and the backfill
  points, a params-change marker between schema 2 and 3, and the per-member figures with no average or
  ranking (sketch row 20). Prereqs: γ, ε, θ.
- **κ — Integration gate.** Executes the boundary-test sketch rows 1–21 against the live df and reify
  stores (rows 14–15 against a dispatched run), records the measured figures in a dated section of this
  PRD, and adds the Quality tab to `OPERATIONS.md`'s dashboard section with the counting rules pointed
  at (never restated: INV-9). Signal: the sketch table with every row's observed postcondition; an
  operator reading the tab sees df's post-merge rejection series, its rise across October, and the 7972
  marker. Prereqs: ε, ζ, ι.

DAG: α → β → γ → δ → ε; η → θ → ι (ι also after γ, ε); ζ parallel; κ after ε, ζ, ι. 10 leaves.

G7 walk (advisory; `docs/legibility/design-invariants.md`): INV-1 contracts are the wire shape validated
by `validate_datum` and the manifest's `delivered_check`s, not prose; INV-9 the landing datum has one home
(`quality.db`, derived from runs.db) and markers one reader; INV-11 a failed tick writes a gap row with the
verbatim reason; INV-13 readers render "no producer has written here" for `charter_class` and `prompt_digest`
until ζ fires in production, and every other producer is verified writing (Pre-conditions); INV-14 does not
apply (no load-sampler metric). No waivers.

## Out of scope

- A dashboard series of Rust snapshots: until task 11692 lands, they are served `unplaced` (decision 20,
  Correction (task 10131)).
- A per-landing quality-metrics snapshot (design note §6 option C) and the decision-5 blob cache.
- Costing hand-carried and interactive landings from Claude session ledgers.
- A task `created_at` column (instruments follow-up item 9).
- Pushing landings to the dashboard (a new cross-process seam; the sampler's one-tick latency suffices).
- Fleet-wide (multi-project) quality views; the tab is one project at a time.
- Correcting `task_results.review_cycles` (5353) or the flake-debt drain (3792/5875).
- Bayesian online change-point detection, Western Electric rules, numpy.

## Open questions (tactical)

1. **`train_merged.timestamp` as main's advance.** Resolved by α (2026-11-04): it is main's advance in
   the same sense as `merge_finalized done`. main's reflog reached the train merges 0f0fbc44ae and
   dd31d2ad39 2m56s and 3m37s before their `train_merged` events, and the plain landings 9f7cc8091d,
   1ea166355e and 6c42ed815e 3m52s, 2m54s and 38s before their `done` events: both event types lag the
   ref update by the same few minutes. The fallback named here does not exist (members have no `done`
   row). The event timestamp anchors both sources.
2. **`invocation_end.$.turns` across resumed sessions.** Resolved by α (2026-11-04): summed over every
   row. `_parse_claude_output` reads `num_turns` raw, and consecutive resumed (`session_delta`)
   processes of one task and role report non-monotone turns (task 5836 steward 13, 5, 2; task 7977
   steward 18, 9, 16, 6), which a cumulative counter cannot do. Per-process is a strong hypothesis, not
   proven per session: `invocation_end` carries no session id.
3. **Per-merge git cost** (inferred ~30 ms, unmeasured): β measures it and sets the per-root budget from
   the measurement. Decide during β.
   **Resolved by β (2026-11-09)**, measured on the df main checkout at load ~30 on 32 cores through α's
   public functions: `git rev-list --first-parent --parents` 0.23 s; a full-history `landings()`
   0.57 s over 3,545 landings; `landed_lines` per unit median 13.7 ms, p90 44.8 ms, p99 137 ms, max
   145 ms over the newest 200 units (oldest 200: median 16.8 ms, max 67 ms); a cold `rows_for` at a
   60 s budget measured 3,112 of 3,545 rows in 62.2 s, then the remaining 433 in 7.5 s; reify's full
   history (2,549 landings) took 40.1 s; max RSS 134 MB. Among 3,539 df first-claim on-line landings,
   ordinal (landed_at) order and first-parent position order show 0 inversions. The choices, in
   `dashboard/src/dashboard/data/quality_sampler.py`: `QUALITY_GIT_BUDGET_SECONDS` = 30 (at least 219
   units even at p99, against df's ~1.6 landings per tick, so a steady-state tick is never truncated;
   it also bounds how long a dashboard shutdown waits on an in-flight worker thread);
   `QUALITY_REV_LIST_TIMEOUT_SECONDS` = 30; and the per-root backstop
   `QUALITY_PER_ROOT_BUDGET_SECONDS` = 180 s, between its floor (rev-list 30 +
   `FIRST_UNIT_GIT_FLOOR_S` 60 + runs.db reads of at most ~8 s) and its ceiling (half the 600 s tick,
   300 s). A cold backfill takes ≈4 ticks for df and ≈3 for reify.
4. **Module key for non-`<pkg>/src/<pkg>` layouts.** Resolved by α (2026-11-04): `<pkg>/src/<pkg2>/<rest>`
   keys as `<pkg>/<rest[0]>`; otherwise the first two components at depth ≥ 3, else the first
   (`crates/reify-core/src/lib.rs` → `crates/reify-core`). See
   `shared/src/shared/quality_series/git_lines.py::module_key`.
5. **Whether a 7-minute nightly run on the laptop is preferable** when the host is saturated: θ ships the
   workstation timer; a laptop instance is a config choice later.
6. **CPUWeight value for the timer unit**: θ picks the lowest value with a precedent in
   `orchestrator/src/orchestrator/verify.py::_resolve_scope_cpu_weight`.

## Boundary-test results (2026-12-05, main bce9dbed88)

Run by κ (task 8466) from 2026-12-05 06:01Z against main bce9dbed88, on this host's live stores. The
dashboard is `dark-factory-dashboard.service` (uvicorn on 127.0.0.1:8080, started 2026-12-04 00:36:59Z
from the main checkout), and its quality store is `data/burndown/quality.db`. The orchestrators are
`orchestrator-dark-factory` (started 2026-12-04 23:25:51Z) and `orchestrator-reify` (started 2026-12-04
21:30:44Z), with their runs.db files. Each cell names the path that answered: the endpoint, the
`dashboard.data.quality_store` readers on a read-only URI under main's `.venv` interpreter, or read-only
sqlite on runs.db (used for preconditions only). No row used a seeded store, and no production store
was locked, written or restarted. Where a sketch postcondition names a shape that a later Correction
superseded, the row is judged against the Correction and cites it.

| # | scenario | observed postcondition (context, values) | verdict |
|---|---|---|---|
| 1 | A plain landing becomes a row within one tick | Endpoint `window=100` at 06:01:38Z; `read_landing_rows`, `read_samples` and `newest_samples` on quality.db; df runs.db. L is task 11079, `merge_finalized done` at 05:43:34Z, merge_sha bce9dbed88 (main's reflog reached it at 05:43:31Z). quality.db holds exactly one row with that sha: ordinal 4663, unit_size 1, source `merge_finalized`, git_first_parent true. The first tick after the event (05:50:00Z) wrote a value sample with cursor_sha bce9dbed88 and landings_sampled 4 (8462, 4842, 5309 and 11079, landed 05:43:21–34Z). The 06:00:00Z tick re-sampled the same 4. The endpoint served L at the last ordinal of `window=100`, QUALITY `fresh`, as_of 05:59:59.999Z. A landing seen live during the run: task 12779 (`merge_finalized done` 06:25:45Z, 171c63036c) has exactly one stored row (ordinal 4665, unit_size 1). The 06:30:00.718Z tick named it as cursor_sha (landings_sampled 2, with 9922), and the endpoint served it at the last ordinal, `fresh`, at 06:30:46Z. | holds. cursor_sha named L at the first tick, not after the settle: per decision 14, Correction (β), cursor_sha is the newest stored first claim, and only the tick's resume point waits 1800 s. That is visible as cac39081a1 (landed 05:01:34Z) being re-sampled at 05:10–05:30Z and gone at 05:40Z, and as L's 4 landings being re-sampled at 05:50Z, 06:00Z and 06:10Z and gone at 06:20Z. |
| 2 | A train of 3 becomes 3 landings and one verify unit | Endpoint `window=all` at 06:02:53Z (4,664 landings); `read_landing_rows`; df runs.db. Newest 3-member unit: train coalesce-6321-b50daf42, `train_merged` 2026-11-01T07:56:21Z, members 6354, 5551 and 6321, merge 0f0fbc44ae, one `merge_verify` (passed, 07:53:24Z). Ordinals 3310–3312 share unit_id 0f0fbc44ae. rejected is 0 on all three, reverifies_per_landing 0 on all three, and the stored rows have unit_size 3 and reverify_count 0. A re-verified unit, train coalesce-7863-fa4de806 (4a62782396, `merge_verify` at 04:06Z on ec32da9c02 and at 05:00Z on 4a62782396): stored reverify_count is 1 on all three members, and reverifies_per_landing is served as 1 on the head (3301) and 0 on 3302–3303. Over `window=all`, units of size 1, 2 and 3 number 4,377, 70 and 49 (4,496 verify units). No unit's members disagree on rejected, and no non-head member has a non-zero reverifies_per_landing. | holds, judged against §Contract → Wire shape, Correction (γ): a count sits on the unit's head and is 0 on the other members. The sketch's "reverify_count equal on all three" holds in the stored rows. |
| 3 | Git disagreement is served, not dropped | Endpoint `window=all` at 06:02:53Z; `read_samples`; git on the main checkout. 560 landings have a merge_sha that is a single-parent commit on main's first-parent line (fast-forwards), and all 560 are served git_first_parent=true. Example: task 12586, cac39081a1, ordinal 4659; `rev-list --parents -n1` names one parent, 8a80c71e8c. Over `window=all`, late_claim=true on 5 landings (ordinals 1093, 2417, 2418, 2447 and 2655, the α Correction's 5) and git_first_parent=false on 1 (ordinal 444, task 2171, 4480a2f982, reachable only from archive branches). `QUALITY.value.git_check` (the newest sample) is `{off_first_parent 0, merges_without_landing 0, late_claims 0, disagreement 0}`. The count is raised and no row is invented: 508 of 3,671 df value samples since 2026-11-10 carry a non-zero git_check. merges_without_landing rose 0→1 in 243 episodes; 198 of them cleared within 2 ticks and the longest lasted 35. All 368 first-parent merges on main since 2026-11-25 have a landing row. | failed on the tab: `git_check` was served, but no static asset read it, so decision 1's label "runs.db landings; git first-parent disagreement: N" was not on screen. Fixed by κ (task 8466): `dashboard/src/dashboard/static/redux/quality_view.js::gitCheckText` renders the served counts under the headlines, labelled as the newest sample's ("runs.db landings; git first-parent disagreement in the newest sample: N (…)"), because that is the scope of the served value (§Contract → Wire shape, Correction (γ)). A window-scoped count needs a store and wire change: follow-up task 12797 (ticket tkt_0RXS45PEPYNGZWTXY7P7C0ZTDG). |
| 4 | A source that has not started renders unknown | Endpoint `window=all` at 06:02:53Z (df) and 06:05:59Z (know_live). The landing window vocabulary (100, 300, all) cannot select a historical window, so the row is observed on `window=all`. df reviewer_blocking: `rule.measured_since` is 2026-10-21T04:57:45Z. All 2,921 points before it are null and none is 0; 71 later points are also null (unreviewed landings). know_live has 16 landings, 2026-07-02 to 2026-10-26. Its reviewer_blocking headline is `unknown`, value null, reason "n=2 measured landings; a rate needs >= 30; review_completed measured since 2026-10-26". Its points are null for the first 14 landings, then 0 and 0 for the two after its epoch (2026-10-26T12:07:01Z). | holds, judged against §Contract → Wire shape: null points before `measured_since` and a reason naming the source date. That date is the project's own epoch (2026-10-26 for know_live), not the fleet date 2026-10-21. |
| 5 | Small n renders "k of n" | Endpoint `?project=pump_web_ui&window=all` at about 06:06Z: 78 landings, QUALITY `fresh`. The reviewer_blocking headline is form `k_of_n`, k 3, n 67, Wilson band [0.0153, 0.1236]. review_rounds_ge2 is 4 of 68 and turns_capped 1 of 78. Every metric has ewma null, 0 alarms and baseline `{p0 null, state null}`, and the cost model is all null. All 22 before_after entries are `not_yet`, each carrying n_before/n_after, eta_days and min_detectable. Example: `policy_rule:large-plan-modules:first` on reviewer_blocking reads n 1 → 7, ETA 6.3 d, MDE 0.037. rejected, rejections_per_landing, flakes_confirmed, flakes_real_red, charter_blocked and reverts each read "no producer has written here" and name the empty source, for example "runs.db merge_blocked has recorded nothing for this project". | holds. The headline shape is §Contract → Wire shape, Correction (γ) (`{form: k_of_n, k, n, lo, hi}`). The per-source "no producer" reading is §Contract → Per-landing row, Correction (α, 2026-11-09). |
| 6 | Artefact range excluded | Endpoint `window=all` at 06:02:53Z (df). `QUALITY_MARKERS` serves `curated:ee17582693d31ba1`: kind `artefact`, series `[flakes_confirmed, flakes_real_red]`, at 2026-10-16T00:00Z, until 2026-10-16T23:59:59.999999Z, ordinal 2775, until_ordinal 2792 (the first and last landings of 2026-10-16). For both flake series, no alarm has its onset or alarm ordinal in 2775–2792, and the baseline's `since_ordinal` is 4469, outside the range. The EWMA line is null on exactly 2775–2792. The artefact is not a before/after boundary. The before window of `config_reload:507490:review.reviewer_briefing` (ordinal 2970) covers the range, and its 300 measured landings reach back to ordinal 2652 rather than 2670. flakes_real_red's served effect, 0.0133, equals the artefact-excluded computation (54 of 300 before, 58 of 300 after) and not the included one (0.0100). The points are still served (flakes_real_red carries 5 ones in the range). On the live tab at `window=all` (headless Chrome over CDP, 06:22Z) one `chart-mark-range` hatch is drawn, on the flakes_confirmed panel, labelled "Disk-full incident: 1,098 flake_occurrence rows on 2026-10-16, unconfirmable (leg_without_verdict:disk_full)". | holds, judged against decision 16, Correction (ε): mass events reach the tab only as `artefact` markers drawn as hatched ranges. The sketch's per-landing `in_artefact` flag is superseded by `ordinal..until_ordinal` (§Contract → Markers, Correction (δ)). |
| 7 | Derived marker for the 7972 reviewer flip | Endpoint `window=all` (df 06:02:53Z, reify 06:05:59Z); df and reify runs.db. Each project serves exactly one `effort` marker for role `reviewer_comprehensive`, labelled "reviewer_comprehensive: effort high -> xhigh, turns 60 -> 90". df: `routing:reviewer_comprehensive:546306`, at 2026-11-01T08:58:42.662708Z, ordinal 3314. That is df's first `routing_decision` with effort xhigh and max_turns 90 (event 546306, task 7991); the previous one, at 07:39:54Z, was high/60. reify: `routing:reviewer_comprehensive:863465`, at 2026-11-01T10:37:33.498537Z, ordinal 2397. That is reify's own first xhigh/90 dispatch (event 863465, task 6675). Neither marker carries a config path, so both are dated at the first dispatch. Task 7972's merge commit bfebd5d717 was committed at 05:06:40Z and finalized at 05:26:33Z; neither marker uses either time. | holds |
| 8 | De-noising drops a one-dispatch fallback | Endpoint `window=all` at 06:02:53Z (df). No marker is dated 2026-10-27, and df's three merger markers are at 09-10, 09-24 and 11-29. `QUALITY_MARKERS.value.availability` serves the step: `{role merger, from_at 2026-10-27T13:46:51.862804Z, until_at 2026-10-27T20:12:43.535647Z, decisions 1, model opus}`. Two more one-decision merger fallbacks are served the same way (2026-11-08 13:45Z and 2026-11-25 10:03Z). | holds |
| 9 | Alarm explained vs unexplained | A throwaway script outside the worktree, run under main's `.venv` interpreter with this branch's `shared/src` first on `sys.path`. It calls `shared/src/shared/quality_series/stats.py::cusum_design`, `::cusum_alarms`, `::explain_alarm` and `::RegimeEvent`. Inputs: `random.Random(8466)`, p0 0.05 for indices 0–399, then 0.25 from the shift i = 400, n 600, landings 2 h apart. The design is p1_up 0.1, h 5.0. There is no alarm before the shift. The first alarm is at index 439, onset 361, with the onset at 2026-01-31T02:00Z on the synthetic clock. With the marker at i−10 (index 390, 29 landings and 2.42 days from the onset), `explained_by` is `marker-at-i-10`. With the marker at i−100 (index 300, 61 landings and 5.08 days from the onset), `explained_by` is None. | holds. Standing pins: `shared/tests/test_quality_series_stats.py` and `dashboard/tests/test_boundary_js.py::test_quality_sketch_9_an_alarm_is_explained_only_by_a_marker_near_its_onset`. |
| 10 | Deterministic bands | Endpoint `window=300`, read twice at 06:04:29Z and 06:04:31Z, both inside the 06:00 tick (as_of 05:59:59.999Z). `rolling` for all 14 metrics is byte-equal under a canonical JSON dump. `before_after` (84 entries, 49 of them with lo/hi) is byte-equal. The headline values, `QUALITY_MARKERS`, and the whole `QUALITY.value` are byte-equal too (sha256 prefix a978e8318c05c243). | holds |
| 11 | Gap row on failure | `read_samples` on quality.db at about 06:05Z for all 12 configured roots, and the endpoint `?project=autotrade&window=100` at 06:05:22Z. No production runs.db was locked: under WAL a `BEGIN EXCLUSIVE` does not fail a reader, and `locking_mode=EXCLUSIVE` would stall that project's orchestrator. The row uses the failures that occur naturally. autotrade, mission_control and market_predictor have no `data/orchestrator/runs.db`. Each holds 3,671 samples since 2026-11-10T03:02Z, all gaps, each reading `TaskDbUnreadable: <root>/data/orchestrator/runs.db: absent`, for example `TaskDbUnreadable: /home/leo/src/autotrade/data/orchestrator/runs.db: absent`. Each has 0 stored landing rows. The endpoint serves autotrade's QUALITY as `unknown` (value null, as_of null), with the newest gap's reason verbatim. No project's sample history has a gap after a value: the other 9 roots hold 3,671 value samples each and no gap. | holds for the gap row, its verbatim reason (the `TaskDbUnreadable` path-and-reason form of decision 14, Correction (β)) and "no zero row". The datum is `unknown`, not `stale`, because there is no value to be stale against (decision 15, Correction (γ)). The "stale with age" leg, a gap after a value, is not yet observed live. `dashboard/tests/test_quality_series.py::test_a_gap_after_the_newest_value_is_stale_with_its_reason` pins it. |
| 12 | Main ahead of cursor | A background loop read the endpoint `window=100` every ~40 s from 06:02:45Z to 06:30:46Z; `read_samples` on quality.db; df runs.db and main's reflog. Main advanced to ce858dd60d (Merge task/9922) at 06:25:23Z and to 171c63036c (Merge task/12779) at 06:25:39Z. runs.db wrote their `merge_finalized done` events at 06:25:30Z and 06:25:45Z. The newest sample was then the 06:19:59.999Z value. The endpoint read `stale`, "1 landing not yet sampled", at 06:25:40Z, then `stale`, "2 landings not yet sampled", at 06:26:23Z and four more reads up to 06:29:59Z, each with as_of 06:19:59.999Z. The 06:30:00.718Z tick wrote a value sample with cursor_sha 171c63036c and landings_sampled 2. The read at 06:30:46Z was `fresh`, reason null, as_of 06:30:00.718Z, last ordinal 4665 (task 12779). | holds |
| 13 | Retention never touches quality.db | Code path: `dashboard/src/dashboard/loops.py` calls `dashboard/src/dashboard/data/metrics.py::downsample_metrics` on the metrics.db connection only (hourly, `_DOWNSAMPLE_INTERVAL_SECONDS` = 3600). The burndown loop calls burndown's `downsample` on its own connection only. `metrics.py::_DOWNSAMPLE_TABLES` names 7 tables, none of them a quality table. The pin is `dashboard/tests/test_retention.py::test_quality_tables_survive_every_retention_pass`. Live evidence used: the oldest stored df landings are still at full resolution. `read_landing_rows` at 06:05:46Z returns 4,664 df rows. Ordinal 0 landed 2026-06-09T14:10:11Z (task halt-merge-queue-scheduler, d1471f7c7b). 1,885 rows are older than the 90-day drop horizon and 4,403 are older than the 7-day compaction horizon. Among those, 3,152 landings share a clock hour (1,089 hours) with another landing, where compaction would keep one row per hour. The rows were written by β's backfill on 2026-11-10 (first sample 03:02:23Z, 1,011 landings sampled), and the dashboard has been up since 2026-12-04 00:36Z. | holds |
| 14 | Block class written | No dispatched run on main has carried ζ yet. `orchestrator-dark-factory` became active at 2026-12-04 23:25:51Z. ζ (b3cbe5c329, Merge task/8462; committer date 04:03:34Z) reached main at 2026-12-05 05:43:16Z per main's reflog. df runs.db, read-only at 06:08Z: `task_results` has no `charter_class` column, and 0 of the 5 `task_completed` events since 05:43Z carry the key. Endpoint `window=all` at 06:02:53Z: df `charter_blocked` has `rule.measured_since` null, 0 non-null points, and headline `unknown` "no producer has written here: runs.db task_results.charter_class has recorded nothing for this project". That is the correct INV-13 state. | not yet observed: the running orchestrator predates ζ, and the gate does not restart it. Re-observation is follow-up task 12796 (ticket tkt_0RXS3ZW1BBYJVCFHHXKF7MVX3Y). |
| 15 | Prompt digest written and stepped | Same context as row 14. df runs.db at 06:08Z: 0 `routing_decision` events carry `data.prompt_digest`. 8 were written since 05:43Z, the newest at 06:07:14Z. `QUALITY_MARKERS.value.prompt_coverage` is `{state not_yet_written, since null, roles_py_landings 114, counted_since 2026-07-16T14:45:22Z}`, and there is no `kind=prompt` marker. | not yet observed, for the same reason as row 14. Follow-up task 12796 (ticket tkt_0RXS3ZW1BBYJVCFHHXKF7MVX3Y). |
| 16 | Snapshot identity | The main checkout's `scripts/quality_snapshot_cadence.py` under main's `.venv` interpreter, with `--data-dir` in scratch. (a) The newest nightly df file, 10b88204c2….json (the run that started 2026-12-05 03:46:56Z), was copied into a scratch data dir. `--sha 10b88204c2` exited 0 in 0.67 s, printing `already measured: 10b88204c23b1b30eeae1bd8a1ffd37c451bf01a {"complexipy_version": "6.2.0", "h14_alarm_lines": 2000, "h14_soft_ceiling_lines": 1500, "instrument": {"quality_metrics_snapshot": "ba4ef1d706…", "source_measures": "81342d07c8…"}, "python_version": "3.13.9"}`. The instrument blob shas on main equal the nightly's. (b) `--force --sha 10b88204c2` into a second scratch dir exited 0 after 857.9 s wall, 5,284/5,284 files, complete=true. The instrument reported 791.2 s of its own cost, against the nightly's 313.7 s, on a loaded host. With `run_id` and `cost` removed, the canonical JSON dumps of the nightly and the forced file (4,549,063 bytes) are identical. The forced run's pinned tree was removed. This session's sandbox refuses `git worktree add` into the main checkout's `.git/worktrees`, and refuses the default `~/.local/state` home. So (b) ran with `XDG_STATE_HOME` and `--root` pointed at a `git clone --shared` of the main checkout in scratch. The identity params still come from the main checkout's script and interpreter. | holds |
| 17 | Params differ labelled | Endpoint `GET /api/v2/dashboard/quality/snapshot-diff?project=dark_factory&point=a93a2ac626be9e8b` at about 06:12Z. That point is the first schema-3 df point (`data/quality-metrics/dark_factory/6551b75aba….json`), the one `instrument:a93a2ac626be9e8b` names in `source.point`. state `ready`, previous_id 9897389cc786fb2e (the 10-08 `/review-all` baseline). The text opens `params differ: instrument unknown -> {"quality_metrics_snapshot": "ddbd47e339…", "source_measures": "de317887ae…"}; python_version unknown -> "3.13.9"`. The next line is `not attributable to code: a delta below may come from the params change, not from the code`. CLI: `scripts/quality_metrics_snapshot.py --diff plans/quality-metrics/review-all-dark_factory-20261008.json --current <that nightly>` exited 0 and printed the same 23 lines, byte-equal to the endpoint's text. | holds. The baseline's `schema_version` is 1, not 2 as the sketch says. The instrument reads its params as unknown either way, and its import-graph lines say "the previous snapshot is schema 1". |
| 18 | Live-main hazard avoided | `journalctl --user -u quality-snapshot@dark_factory.service` since 2026-11-14 shows 17 nightly runs (11-19 to 12-05), none failed. Compared against main's reflog in the main checkout and df runs.db landing events. On 2026-11-20 the run started at 03:46:32Z with main at 794d93f071. Main's reflog advanced to 4b980f5e59 (Merge task/7649, first parent 794d93f071) at 03:48:53Z, inside the run, and runs.db wrote 7649's landing event at 03:55:54Z. The run wrote 794d93f071….json (4,405/4,405 files, complete=true) at 03:51:10Z, and systemd logged "Finished" at 03:51:12Z with no failure. No other night shows an advance in either source. Now, at 06:12Z, `~/.local/state/dark-factory/quality-snapshot/dark_factory/` is empty, `git worktree list` in the main checkout has no quality-snapshot entry, and the 12-05 run reads `Result=success`, `ExecMainStatus=0`. | holds. main's reflog is sparse (741 entries since 2026-07-28 against several thousand landings), so other overlaps may have gone unrecorded. The 11-20 overlap is one the reflog records. |
| 19 | `/review-all` previous = newest nightly | A dry run of `skills/review-all/SKILL.md` Phase 1 step 1 at 06:12Z, with AS_OF = bce9dbed88 and ROOT = SKILL_ROOT = /home/leo/src/dark-factory. Nothing was launched. Committed-baseline candidate: `plans/quality-metrics/review-all-dark_factory-20261008.json`, the only file there, as_of 6551b75aba. `merge-base --is-ancestor 6551b75aba bce9dbed88` exits 0, and there is no `since`. Nightly candidate: `data/quality-metrics/dark_factory/10b88204c23b1b30eeae1bd8a1ffd37c451bf01a.json`, the newest of 27 files. All 27 as_of shas are ancestors of AS_OF (exit 0) and of 10b88204c2. Newer of the two: `--is-ancestor 6551b75aba 10b88204c2` exits 0 and `--is-ancestor 10b88204c2 6551b75aba` exits 1. | holds: the rule names the nightly file 10b88204c2….json. |
| 20 | Snapshot step series | Endpoint `window=all` at 06:02:53Z (df), and the live tab in headless Chrome over CDP at 06:19–06:22Z. `QUALITY_SNAPSHOTS` is `fresh` and serves 28 points ordered by committed_at, 2026-10-08 to 2026-12-05. Exactly one has `baseline=true`: 9897389cc786fb2e, `plans/quality-metrics/review-all-dark_factory-20261008.json`, diff state `first`. The other 27 are nightly files with diff state `ready`. pending is `{files 0, diffs 0}` and unplaced is empty. `instrument:a93a2ac626be9e8b`, "instrument params changed: instrument (unknown), python_version (unknown)", sits on its `source.point` a93a2ac626be9e8b, the schema-3 nightly at 6551b75aba. Six later instrument markers follow blob changes (11-16, 11-17, 11-20, 11-21, 11-22, 11-25). On the tab there are 4 snapshot step charts, each carrying the "/review-all baseline 2026-10-08" mark and the deploy / instrument legend. The point selector has 28 options and defaults to "2026-12-05 · nightly · 10b88204c2". The heading reads "… · complete · instrument quality_metrics_snapshot ba4ef1d706 · source_measures 81342d07c8", and the point's diff text opens with its `current:` and `previous:` (7b45db92af) lines. | holds |
| 21 | Escalation tab unchanged | Endpoint `/api/v2/dashboard/escalation-analytics` at about 06:12Z: `regime_markers` holds exactly the three 2026-07-15 entries, "Starvation threshold raised to 72h" (task 2631), "Auto-watcher benign closes" (2630) and "Verify-scope flip" (2593), and `parse_failures` is 0. On the live Analytics tab (headless Chrome at 06:26Z, window toggle "All"), each of the three labels is drawn on 4 `MarkedChart` overlays, and every overlay carries all three. The same three fleet markers are also drawn on the Quality tab's df charts at `window=all`. | holds |

**What an operator sees.** The Quality tab's project selector starts at the first configured project
(pump-web-ui) and remembers the choice in localStorage `df.quality.project`: after dark-factory was
chosen, a reload came back on it. Probed in headless Chrome over CDP at 06:19–06:26Z, because the
Playwright MCP server did not connect in this session. The first read did not fail, so no reload was
needed for it. A failed read is not retried until a reload or a new query (follow-up task 12798, ticket tkt_0RXS45T60N6WH1W9P8FFC4JEE9).
In that headless Chrome the project selector rendered as a white box with light text (follow-up task 12799, ticket tkt_0RXS45WXD46B5J281PHSAXHZMZ). For dark_factory at the default 100 landings, the first tile reads "Verify rejections 3.0%
[1.0%–8.5%]", and the Outcomes section opens with the post-merge rejection series under that title,
its band, EWMA line and dashed UCL. At `window=all` the series' rolling centre rises across October 2026:
0.02 at the first landing of 10-01 (#2318), 0.12 by 10-15 (#2762) and 0.17 by 10-29 (#3183), and it is
back to 0.03 at the newest landings. The 7972 reviewer flip is drawn as the marker "reviewer_comprehensive:
effort high -> xhigh, turns 60 -> 90" at landing #3314 (2026-11-01 08:58Z). Its before/after rows are
measured at n 300 → 300: "Verify rejections: -2.0 pp [-7.5 to +3.5 pp]" and "Reviewer blocking: +21.7
pp [+15.2 to +27.9 pp]". At this run's start the tab did not show decision 1's git first-parent
cross-check (row 3). Once κ lands, a line under the headline tiles reads "runs.db landings; git first-parent
disagreement in the newest sample: 0 (0 off first-parent, 0 merges without a landing, 0 late claims)".
