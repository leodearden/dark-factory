# Declared links, overtaken claims and task recall routes (fused recall, plan 2)

**Status:** active; authored 2026-12-02.
**Type:** extension of a shipped plan, written with contracts and a two-sided boundary test table (the /prd
skill's "B + H" approach, used when a plan crosses several packages).
**Origin:** human gate task 10756 (escalation esc-10756-1). The outline is Decisions 4 and 5 of
`plans/live-task-facts-at-recall-prd.evidence/DESIGN-2026-11-13.md`, which Leo ruled on 2026-11-13 (recorded
as ruling R93 in `plans/review-all-program-dark_factory-2026-10-10.md`). Leo made nine further rulings on
2026-12-02 after a measurement pass; they are listed under Resolved design decisions.
**Builds on:** `plans/live-task-facts-at-recall-prd.md`, called "plan 1" below.
**Evidence:** `plans/fused-recall-relations-and-routes-prd.evidence/EVIDENCE-2026-12-02.md` holds every measured
figure with its counting rule. Figures quoted below come from it.
**Code anchors** are cited by symbol and were read against main `c950ce4abd` (2026-12-02). Main moves fast:
re-locate every symbol at implementation time.

## Goal

Plan 1 made the task store the one point of truth for task status and shows live task facts beside recalled
memory. It ties a memory to a task mostly by scanning the memory's text. After this plan:

1. **A writer's declared link is kept on every memory.** A writer can already declare which tasks a memory
   is about (the `entities` parameter). The declaration gains an optional relation word, `blocker`, `cause`,
   `fix` or `relevant`, and can also name a file the memory describes. Today the declaration is discarded on
   notes and kept on no graph record, although dispatched agents declare a task on 99.5% of their notes.
2. **Recall reads a declared relation against live task facts** and prints the reading: a declared blocker
   whose task is done reads "blocker cleared"; a declared fix whose task is cancelled reads "fix abandoned".
   No status is stored anywhere.
3. **A note whose declared blocker or fix has been overtaken gets an amendment**, written by a
   language-model adjudicator that code feeds and bounds. Nothing is edited or deleted, and no human is
   asked unless an alarm trips. The same adjudicator judges a note that declared a file, once that file has
   changed.
4. **The completion-claim check stops judging claims about tasks.** That check tags a memory write which
   says named work is finished when the records disagree. Plan 1's write echo now tells every writer the
   live status of the tasks they name; the check's task part raised 51 escalations in four weeks and
   repaired nothing. Its commit and ticket parts stay.
5. **A dispatched agent's briefing shows relevant tasks three new ways:** its dependencies with title and
   status, the most similar other tasks, and the tasks that recently landed changes to the files it is about
   to change. Use of the task search is logged.

## Background: what was measured (2026-12-02)

- **Plan 1 in use.** Search replies have carried live task facts since 2026-11-30: 452 of 453 replies, no
  faults, 78% naming a task. No dispatched briefing had shown the live status block when this was written,
  because the orchestrators had not restarted onto the code that prints it (task 10084). Pre-conditions
  carries the consequence.
- **The text scan is right but noisy.** In 90 sampled text-only matches: 0 wrong tasks, 37 incidental
  citations. Of 19 memories whose claim depends on the task's status, 10 were out of date. In 40 results
  read, 38 task references were not matched at all.
- **Declarations exist and are thrown away.** Dispatched agents declared a task on 629 of 632 notes in seven
  days. 74% of graph writes declare one. Neither store keeps the declaration on the record. An `entities`
  entry rejects a `relation` key today.
- **A human flag on task finish does not pay.** Flagging every declared link: an estimated 4,800 to 9,100
  flags a week. The escalation queue it would have used has 94 pending records and none resolved.
- **The completion-claim check, task part:** 51 escalations in four weeks; 5 true when written, 40 pattern
  misreadings; about 5.5 escalations a week reached the human tier, all dismissed.
- **Routes, prototyped on 20 dispatches.** Similar tasks: 43% of neighbours useful, 55% of those shown no
  other way. Tasks that landed on the declared files: a median of 22 in 14 days uncapped; ranked and capped
  at five, 23% useful and 36% incidental. Task search: about 38 calls a day, not logged.

## Sketch of approach

```
write:  entities[{id, relation} | {kind: file, path}] ──> entities gate ──> notes: stamped link keys
                                                                       └──> graph: link registry, by episode
recall: hit ──> its declared links ──> binding (fourth structural source) ──> task_facts.tasks[].links ──> both renderers
sweep:  notes with a blocker/fix link or a file link ──> candidates ──> adjudicator ──> amendment (when writes are on)
                                                                                    └─> ledger, report, alarms
routes: task store ──> get_task_facts · search_tasks(similar_to) · find_tasks_by_landed_files ──> briefing blocks
```

Four mechanisms, each with one home: the declared link (the write boundary and two stores), its reading at
recall (plan 1's binding module), the adjudicator (an offline timer job modelled on the link-heal
adjudicator, `fused-memory/src/fused_memory/maintenance/link_adjudicator.py`), and three task reads the
briefing consumes. Nothing is added to the code that runs when a task finishes
(`fused-memory/src/fused_memory/reconciliation/targeted.py::TargetedReconciler.reconcile_task`): that work is
an in-memory background job, lost on a restart, unbounded in a burst, and it does not re-read the task
before acting.

## Contracts

### C1 — The declaration at the write boundary

An `entities` entry is one of two shapes:

```python
{'kind': 'task', 'id': 3127, 'project_id': 'reify', 'relation': 'blocker'}   # project_id, relation optional
{'kind': 'file', 'path': 'orchestrator/src/orchestrator/verify.py'}          # repo-relative, in the write's project
```

In `fused-memory/src/fused_memory/utils/referent_resolution.py`:

```python
class Relation(StrEnum):
    BLOCKER = 'blocker'     # what this memory says holds only until the task finishes
    CAUSE = 'cause'         # the task introduced what this memory describes
    FIX = 'fix'             # the task is meant to remove the problem this memory describes
    RELEVANT = 'relevant'   # related; nothing in the memory leans on the task

@dataclass(frozen=True)
class DeclaredLink:
    referent: Referent
    relation: Relation | None    # None: the memory is about the task, no relation claimed

@dataclass(frozen=True)
class Declaration:
    task_links: tuple[DeclaredLink, ...]
    file_paths: tuple[str, ...]  # the memory describes these files as they stood when written
```

- `Relation` is the only place the four words are spelled in fused-memory. A word outside it is a
  `ValidationError` whose message lists the four.
- A file entry means "re-examine this memory when the file changes". Its path must be repo-relative with no
  leading `/` and no `..`; at most ten file entries. A bad shape is a `ValidationError`. This check sits in
  the entities gate (`server/entities_gate.py::entities_gate`), which rejects unconditionally; it does not
  depend on the metadata vocabulary's `enforce` switch, which is off in production.
- `canonical_labels.Referent`, and the `ReferentSet` alias built on it in `referent_resolution.py`, stay
  free of relations and files. The text scan and the code
  that checks and repairs graph edges compare task referents and must not see either.
- The same task declared twice with different relations is a `ValidationError`. Today's de-duplication
  would keep one silently. The same task with the same relation twice collapses to one.
- The gate checks a task declaration against the content for every write. Its `declaration_recorded`
  switch, which turned that check off for notes, goes away because every declaration is now recorded. The
  check rejects only a near-miss (the content names a task one edit away from the declared id) or the
  declared number under another project. Replaying seven days of note declarations through it rejects 4 of
  779; whether those four were real slips was not established.
- `update_memory` gains no `entities` parameter. Amending a memory's content does not re-derive its links.

### C2 — Where the declaration is kept

**Notes store.** `services/memory_service.py::MemoryService.add_memory` stamps three server-owned metadata
keys when the write stores a note (an explicit notes category, a write classified to notes, the notes copy
of a `dual_write`, and a write that write triage files as a child of an existing note):

```json
"task_links": ["dark_factory:3127", "reify:132"],
"task_link_relations": {"dark_factory:3127": "blocker"},
"file_links": ["orchestrator/src/orchestrator/verify.py"]
```

- A task reference is written `project:id` with the project always explicit, the form plan 1's reply
  already uses, so a record later moved to another project still points where its writer meant.
- The three keys join `memory_metadata.py::SERVER_STAMPED_KEYS`. A caller-supplied value is removed before
  the stamp. That set only classifies keys today; leaf α builds the removal, as
  `MemoryService._stamp_unverified_claim` does for its one key. `update_memory` can neither set nor remove them: they are dropped from a metadata patch and
  carried over in replace mode.
- One function stamps them and one reads them
  (`memory_metadata.py::declaration(metadata) -> Declaration`). Every key of the relation map must be a
  member of the task list; a record that breaks this reads as links without relations and is counted.
- `task_links` and `file_links` are flat lists so the existing lookup tool finds the notes that declare a
  given task or file: `get_memories_by_metadata(filters={'task_links': 'dark_factory:3127'})`. Matching a
  member of a list was checked on the live store.
- Notes the server derives itself (facts extracted from an episode, system records) carry no declaration.
- When consolidation writes a canonical record for a group of duplicates
  (`services/consolidation_ops.py`, used by hand and by
  `reconciliation/consolidation_auto_executor.py::run_auto_consolidation`), the canonical carries the union
  of the group's links; a relation two members disagree on is dropped and the bare link kept. A record
  that was replaced by a newer one (`x_superseded_by`) does not pass its links on: its replacement has its
  own. When consolidation only tags a group and writes no canonical, nothing is carried: each record that
  is kept still has its own links.

**Graph store.** `services/declared_link_registry.py` (new): a SQLite table keyed by
`(episode_uuid, task reference)` holding the relation, written in
`MemoryService._execute_graphiti_write` once the episode's id exists. It follows
`services/planned_episode_registry.py::PlannedEpisodeRegistry`, the existing store keyed by episode that
recall reads. A failed registry write is recorded on that write's journal row and does not fail the memory
write. File entries are not kept for the graph store: on a write that names a graph category without
`dual_write` a file entry is a `ValidationError` naming `dual_write`; on a write the server classifies to
the graph, the reply says the file entry was not recorded.

There is no backfill. Existing notes never stored a declaration.

### C3 — Reading a declared link at recall

`models/memory.py::MemoryResult` gains `declared_links: tuple[DeclaredLink, ...]`. On a notes hit it comes
from the metadata. On a graph hit (a fact extracted from one or more written episodes) it is the union of
those episodes' links, read from the registry in one batched query inside
`MemoryService._search_graphiti`; where two episodes give one task different relations, the relation is
dropped and the bare link kept. A link declared on a write applies to every fact extracted from it.

In `middleware/recall_annotation.py`:

- `bind_tasks` takes declared links as the fourth structural source plan 1 reserved.
- `BoundTask` gains `links: tuple[ResultLink, ...]`: one entry per result that involves the task, saying
  for that result whether the tie is structural or a text mention, and the relation if one was declared.
  Plan 1 labels each task once per reply, so a result that merely mentions a task is shown as structural
  whenever another result in the same reply is (24% of such pairs).
- One function owns what a relation means:

```python
def relation_reading(relation: Relation | None, facts: TaskFacts) -> str | None: ...
```

| relation | task done | task cancelled | any other status |
|---|---|---|---|
| `blocker` | blocker cleared | blocker withdrawn | blocker open |
| `fix` | fix landed | fix abandoned | fix not landed |
| `cause`, `relevant`, none | no reading | no reading | no reading |

A task that could not be looked up gets no reading; its entry already says why.

Plan 1's `task_facts` reply field gains one key per task entry and one top-level key:

```json
"tasks": [{"ref": "dark_factory:9261", "binding": "structural", "…": "…",
           "links": [{"result_id": "…", "binding": "structural", "relation": "fix", "reading": "fix not landed"}]}],
"declared_links_unavailable": "registry could not be read: …"
```

- The entry's own `binding` keeps its two values. The orchestrator's reader
  (`orchestrator/src/orchestrator/agents/live_task_status.py::parse_task_facts`) treats an unknown binding
  value as a malformed reply, and an orchestrator only picks up new code when it restarts, so a new value
  would blank the live status block in every briefing until then. The reader ignores keys it does not know,
  so an added key is safe whichever side deploys first.
- `declared_links_unavailable` is present only when the registry could not be read; graph hits are then
  tied to tasks by plan 1's sources alone.
- Write replies (plan 1's echo of live task facts, task 10085) carry the same `links` for the links just
  declared.
- Both renderers (`recall_annotation.py::render_task_facts` in fused-memory,
  `live_task_status.py::render_live_task_status` in the orchestrator) print the declaration after the task:
  `(declared fix: fix not landed)`, `(declared cause)`, `(declared relevant)`. A link with no relation adds
  nothing; it already makes the task structural. The orchestrator merges several replies into one block
  (`live_task_status.py::combine_task_facts`); merged entries keep the union of their links. The
  orchestrator cannot import fused-memory, so it spells the four words a second time; the fixture plan 1
  shares between the two renderers grows a case per word so the copies cannot drift apart unnoticed.
- The journal row for each `search` counts the readings shown, by reading. Gate θ reads these counts to say
  how often a reader meets an overtaken declared claim.

### C4 — Task reads the briefing needs (`fused-memory/src/fused_memory/server/tools.py`)

- **`get_task_facts(refs, project_id)`**: a read tool over plan 1's
  `middleware/task_facts.py::read_task_facts`. Returns `{read_at, tasks: [...]}` with the same per-task
  fields as the `task_facts` reply field, minus the binding. At most 100 references; every one asked for
  has an entry.
- **`search_tasks(..., similar_to=<task id>)`**: exactly one of `query` and `similar_to`. The new mode looks
  up neighbours of the task's own stored vector (its point id is
  `middleware/task_curator.py::TaskCurator._point_id`), makes no embedding call, and leaves out the task
  itself and any task whose `metadata.spawned_from` names it. A task with no stored vector answers
  `{"error_type": "NoStoredVector"}`, which is different from "no neighbours".
- **Each `search_tasks` call leaves a journal row**: the operation joins
  `services/read_rollup.py::READ_OPERATIONS_KEPT_PER_ROW`; the tool gains `caller_agent_id` and
  `caller_task_id`, as `search` has; the row carries the mode and a bounded summary of the hits (task id,
  score, status) from a new summariser in `services/read_telemetry.py`. About 40 rows a day. The reader is
  the deployment leaf π, which reports calls per day by caller, and gate θ's packet.
- Both new read tools are added to the reviewed tool lists that a repository test checks
  (`fused-memory/tests/_fused_memory_tool_surface.py`).

### C5 — The landed-files index

Table `task_landed_files(task_id, path, commit_sha, landed_at)` in the task store, added as the next free
step of the schema ladder in `backends/sqlite_task_backend.py`.

- **Writer:** fused-memory itself. When a task is set done with a completion record
  (`metadata.done_provenance`) of kind `merged`, the task store middleware
  (`middleware/task_interceptor.py::TaskInterceptor`) already checks that commit against the repository. It
  then lists the files of that merge (`git diff --name-only <commit>^1 <commit>`) and writes the rows. The
  git call runs off the event loop, with a timeout, after the status write and outside the write lock. No
  caller supplies a file list. A failure is logged and counted and never fails the status change.
- **Only `merged` completions are indexed.** A task closed as "found on main" names a commit that is often
  another task's merge, so indexing it would credit the wrong task.
- **Repair and backfill:** `fused-memory/scripts/rebuild_task_landed_files.py` fills rows for `merged` done
  tasks that have none. It is the one-off backfill (under a minute for 4,498 merges), and the adjudicator's
  nightly timer (C7, leaf ζ) runs it before each sweep, because the sweep also reads the index.
- **Why not `metadata.files`:** that list is the scheduler's lock list, several writers overwrite it, and on
  a done task without a merge commit it holds what was declared, not what landed.
- **Reader:** tool `find_tasks_by_landed_files(paths, since, project_root, exclude_task_ids, limit)`:

```json
{"indexed_through": "2026-12-02T08:44:00+00:00", "unindexed_merged_tasks": 0,
 "tasks": [{"task_id": "8374", "title": "…", "status": "done", "commit": "0a1b2c3d",
            "landed_at": "…", "matched_paths": ["scripts/x.py"], "score": 0.83}],
 "omitted": 17}
```

  `score` is the sum over matched paths of 1 / (number of distinct tasks that landed on that path since
  `since`), so a file sixty tasks touched counts for little. Ranking is computed here and nowhere else.
  `indexed_through` is null when no landing has ever been recorded, and `unindexed_merged_tasks` counts
  `merged` done tasks with no rows; a reader must show both as different from "nothing landed on these
  files". At most 200 paths.
- A few merges land several tasks at once (16 tasks shared 6 merge commits in November). Each of those
  tasks is credited with the whole merge's files.
- Not in the index: commits made directly to main (65 a day, mostly documents), which name no task; a
  rename shows as a removed and an added path; a revert that lands as a task is listed like any landing.

### C6 — Briefing blocks (`orchestrator/src/orchestrator/agents/`)

- **Dependencies** print with title and status instead of bare numbers, from one `get_task_facts` call:
  `**Dependencies:** 7403 "Short title" (done) · 7404 "Short title" (pending)`. This is the line
  `briefing.py::BriefingAssembler._format_task` prints today, so it reaches the roles whose briefing shows
  the task itself (architect, simple task, steward, the reviewer that gets the full task). Roles briefed
  from a plan have no dependency line and gain none.
- **Most similar other tasks**, for every role that gets a memory context, from
  `search_tasks(similar_to=<task>)`: at most five.
- **Tasks that recently landed changes to your files**, for the roles briefed from a plan's file list
  (`briefing.py::_plan_scope`: implementer, amender, debugger, completion judge, scope follow-up), from
  `find_tasks_by_landed_files` over the last 14 days: at most five, each with its matched paths, then "and
  N more". The architect does not get it: its briefing withholds file lists on purpose.

```
**Most similar other tasks** (by task text; status read from the task store at 15:04Z)
- 7701 "Per-lane fault guard in _reconcile_lane_checkouts" (cancelled)
- 3894 "Extend the sandbox write-set helper" (pending)

**Tasks that recently landed changes to your files** (last 14 days)
- 8374 "Readout script for …" (landed 11-28, 0a1b2c3d): scripts/readout.py
- and 17 more
```

- The blocks are read from the task store, so they sit outside the briefing's "recalled from memory, may
  be out of date" caveat, under their own heading.
- Each block has a one-line "could not be read: <reason>" form. The changed-files block also has a one-line
  "no landing has been recorded yet" form and says when merged tasks are missing from the index.
- The three reads run alongside the memory recall, each under the briefing's existing ten-second call
  limit; a slow or failed read costs its own block only.
- Titles use the live status block's length limit (`live_task_status.py::TITLE_LIMIT`). Each call passes
  the dispatched task and role as caller identity, so C4's journal can tell briefing calls from agents'.

### C7 — The overtaken-claim adjudicator (`fused-memory/src/fused_memory/maintenance/`, new modules)

An offline job on a daily timer, built like the link-heal sweep
(`maintenance/link_heal_sweep.py::run_sweep`): it runs outside the server process, reads the notes store
directly, writes only through the running server's tools so the server's write journal and authorisation
apply, and keeps a ledger at `data/reconciliation/overtaken_claims.db`.

**Candidates** (code; no model). The job lists, per project, the notes whose `task_link_relations` or
`file_links` is not empty, with a direct scan of the notes store as link-heal's census does
(`maintenance/link_heal_store.py::QdrantLinkCensus`). Then:

| Kind | A listed note is a candidate when | What is recorded as seen |
|---|---|---|
| `task_link` | it declares `blocker` or `fix` on a task whose live status is done or cancelled | finished |
| `file_marker` | a commit touched one of its `file_links` on the project's main branch after the note was created | the newest such commit |

- Each (note, kind, task or path) is judged once. A `task_link` is judged again only if the task was seen
  unfinished in between. A `file_marker` that got `overtaken` is never judged again; one that got `holds`
  or `unclear` is judged again only after a further commit and no sooner than 30 days later.
- Skipped: a note replaced by a newer one (`x_superseded_by`); the adjudicator's own amendments.
- "After the note was created" uses the record's creation time, which amending never changes.
- A note that is itself a child of another note is judged on its own text; grouping is one level deep, so
  the amendment attaches to the parent and its text quotes the claim it concerns.
- Each run takes at most `max_adjudications_per_run`, oldest first. The remainder is backlog and is counted.
- Graph-store facts are not candidates: a graph fact cannot have an amendment. They get C3's reading.
- Links to another project's task are read through the same task-facts read, which already spans projects.

**Judge** (language model; it sees only what is listed here). Per candidate: the note's text (capped) and
the kind. For `task_link`: the relation word, the task's title, status and how it finished. For
`file_marker`: the path, the titles of the tasks that landed on it since the note was created (C5), and a
capped diff of the path over that period. Verdict: `overtaken`, `holds` or `unclear`, plus one sentence.
Batching, reply parsing, id validation and typed failures follow `link_adjudicator.py::adjudicate_links`.
The model is a config key. The adjudicator's **identity** is the pair (model, hash of the prompt).

**Writes** (code), only for a kind whose `writes` switch is on and whose current identity has a
calibration record (below):

- Immediately before each write the job reads the task's facts (or the path's newest commit) and the
  note's content hash again. If anything differs from what was judged, it writes nothing and records
  `stale_input`.
- An `overtaken` verdict adds one amendment through the server's `add_memory` tool: the parent's own notes
  category (never left to classification, which could send it to the graph store and lose its metadata),
  `parent_id` the parent note, `kind: amendment`, `x_contested: true`, `source: overtaken_claims`, agent id
  `overtaken-claims-adjudicator`, and the task declared with no relation. Its text is the judge's sentence
  only. It states no status and no commit: plan 1 prints the task's live facts beside it.
- Before writing, the job checks the parent's existing amendments for one with that `source` and that
  task or path, so a crash between the write and the ledger row cannot produce a second.
- If a task with an `overtaken` amendment is later seen unfinished, code adds a second amendment with a
  fixed sentence saying the task was reopened and the earlier amendment may no longer apply. No model call.
- `holds` and `unclear` write nothing.

Three consequences of using the existing amendment form, accepted here:

- A contesting amendment is never folded away, so it also appears as a search hit of its own.
- Link-heal leaves hand-declared contesting amendments alone, which is what stops it re-filing these.
- A note with children cannot be deleted without `cascade=True` (`MemoryService.delete_memory`), and task
  7163 will refuse content edits of such a note. A note marked overtaken therefore becomes harder to delete
  or rewrite. Curators already handle this for triage children.

**Shadow and switch-on.** `overtaken_claims.writes` is a switch per kind and ships off. In shadow the job
records verdicts and writes a report. A **calibration record** is an entry in a tracked file,
`fused-memory/calibration/overtaken_claims_calibration.json`, holding the kind, the identity, how many
verdicts were rated, the agreement figure, the share of `overtaken` verdicts observed, who ruled and when.
It is a tracked file, as link-heal's calibration data is, because the ledger lives in an untracked
directory that a merged task cannot write. It is created only by leaf λ from gate θ's ruling. If the model or the prompt changes
afterwards, the identity no longer matches, writes stop, and an alarm of its own says so.

**Alarms**, each with a minimum sample, filed to the home project's escalation queue at level 1 (the queue
the automatic watcher drains and escalates from; not the reconciliation queue, which nothing drains)
through `middleware/_folded_escalation.py::file_folded_escalation`, each under a name no other filer uses:
consecutive failed batches; the share of `unclear` above a ceiling; the share of `overtaken` outside the
band in the calibration record; backlog above the cap for several runs; writes withheld because the
identity changed. A run report replaces the previous one. These are the only route from this mechanism to
a human after switch-on.

### C8 — The completion-claim check without its task part

In `server/tools.py::_completion_claim_gate`, claims about a task are dropped after the text has been read
for claims and before they are verified (`services/completion_claim_gate.py::verify_claims`). The reading
step is untouched: it ties each "done" phrase to the nearest reference, so removing task references from it
would make some phrases attach to a nearby commit hash and produce commit claims that do not exist today.
Deleted: `completion_claim_gate.py::_verify_task`, `tools.py::_claim_task_statuses`, the task-status probe,
and the escalation policy row that only matches a task claim (`completion_claim_true` in
`escalation/src/escalation/authority.py`). Claims about commits and tickets are handled exactly as before.
Existing `unverified_claim` tags stay; nothing reads them.

## Resolved design decisions

Ruled by Leo on 2026-12-02:

- **R1 — Draft now; re-measure briefings before filing tasks.** See Pre-conditions.
- **R2 — No human flag when a task finishes; a language-model adjudicator amends.** Replaces Decision 4's
  "flag for a human second look". Decided by the price in Background.
- **R3 — Retire the completion-claim check's task part; keep its commit and ticket parts.**
- **R4 — Build both recall routes** (similar tasks; the landed-files index with its block), dependencies
  printed with title and status, and task-search logging. No subsystem route: the prototype showed no need.
- **R5 — The adjudicator starts in shadow; one review turns writes on.** Once about 40 verdicts of a kind
  exist, an agent rater labels them and the agreement goes to Leo in one ruling.
- **R6 — Task 3254 is left alone.** That task asks whether to deliver or stop the per-task search hints
  reconciliation writes; this plan does neither.
- **R7 — "Re-examine when file F changes" is built with a reader.** It reverses the 2026-11-13 wording
  that the marker would be stored with its reader left for later.
- **R8 — Overtaken tasks are cancelled at filing**, each with a pointer to its replacement: 3139 and 3140
  (the earlier versions of C1–C2 and C7), and nine follow-ups that only tune the check's task part (9387,
  11757, 7662, 8534, 8549, 8658, 9061, 11046, 11521).
- **R9 — The changed-files block carries no excerpt of the landing tasks' notes.** Decision 5 said "with
  the notes those tasks left"; those records run 1 to 6 thousand characters each. The entry gives the task
  id to search on. To be looked at again at gate θ, with a month of use.

Decided in authoring:

- **D1 — Relations and files ride on the `entities` entry.** Writers already use that parameter on almost
  every note; a relation belongs to one task, and a second parameter would repeat the task id in a
  structure to keep in step. The file marker was first ruled as a metadata key (`reexamine_when`); as an
  `entities` entry it is validated unconditionally and needs no change to the reserved metadata vocabulary.
  Task 6546, which waited for that vocabulary change, is closed as its own text provides.
- **D2 — Flat server-stamped keys on notes; a registry keyed by episode on the graph.** Each uses a
  capability checked on the live stores.
- **D3 — A relation is an added key on the reply, never a new binding value** (the deploy hazard in C3).
- **D4 — The adjudicator is a timer sweep over declaring notes, not a hook on task finish.** A sweep with
  a ledger survives a restart and sees a reopened task on its next run.
- **D5 — The adjudicator amends notes only.** Graph facts get the reading at recall.
- **D6 — Who does what in this area is fixed** (Leo's 2026-11-12 principle of one clean split between code
  and model judgement): code selects candidates, re-checks and writes; the model only answers "overtaken or
  not"; a human appears at one switch-on ruling and on alarms.
- **D7 — The check's task part is retired at the verify step,** so its commit and ticket behaviour does
  not move.
- **D8 — Landed files get their own table, filled by fused-memory from the merge commit,** instead of
  reusing `metadata.files` or taking a file list from a caller.
- **D9 — No backfill and no back-labelling.** Old memories keep plan 1's text scan.
- **D10 — The amendment states no status.** Only the judge's sentence and the bare link are stored.

## Pre-conditions for activating

- **Task 10085** (plan 1's write echo, in progress on 2026-12-02) lands before leaves η, α and β: it edits
  the same `entities` handling and guidance, and it is what replaces the check's task part.
- **Briefings re-measured (R1).** Before this plan's tasks are released to the queue, the authoring session
  re-runs the briefing measurement once the orchestrators run task 10084's code. If the live status block
  is faulty, leaf ε is held and the fault goes to plan 1's integration gate (task 10088). If the fleet has
  not restarted by then, ε is filed behind a measurement gate task instead.
- **Contention.** Open tasks declaring the files this plan edits: `server/tools.py` 171,
  `middleware/task_interceptor.py` 80, `services/memory_service.py` 70, `config/schema.py` 51,
  `agents/roles.py` 48, `agents/briefing.py` 32. The plan does not edit
  `orchestrator/src/orchestrator/workflow.py` (308). Its `tools.py` edits are tool bodies and call sites,
  in the order η, γ, δ, α, β.
- **Substrate.** Everything the plan reads exists on main; decompose records the proof per leaf in the
  capability manifest. Built here: both link stores, three read tools, the index, the adjudicator.

## Cross-plan relationship

| Other plan or task | Direction | Seam | Owner | Status |
|---|---|---|---|---|
| Plan 1, task 10085 (write echo) | this plan consumes | `add_memory` reply and `entities` guidance | plan 1; η, α and β depend on 10085 | edge at decompose |
| Plan 1, task 10087 (retires the status-sentence detector and four gates; keeps the completion-claim check) | same file | `server/tools.py` | file locks serialise; no edge | compatible |
| Plan 1, task 10088 (integration gate) | this plan extends its fixture | the fixture shared by the two renderers | this plan's ω adds cases; 10088 unchanged | compatible |
| Tasks 3139 and 3140 (`docs/prds/memory-write-path-convergence.md` leaves ν and ξ) | superseded | declared link; action on task finish | this plan (α, ζ) | cancelled at filing (R8) |
| Task 6546 (vocabulary prose once `reexamine_when` is a reserved key; waits on 3139) | made moot | — | closed as its own text provides, before 3139 is cancelled | at filing (D1) |
| `docs/prds/memory-metadata-vocabulary.md` (tasks 6325, 6326: the `enforce` switch) | this plan adds server-stamped keys only | `memory_metadata.py` | α adds three keys to the server-stamped set; no reserved key | at α |
| Server-boundary plan (`plans/review-all-s15-fused-memory-mcp-server-boundary-prd.md`), tasks 9828–9831: move tool bodies out of `tools.py` (each waits on 59 to 104 unfinished tasks) | they move what this plan edits | tool bodies | they move the code as it stands when they run; no edge | compatible |
| Same plan, tasks 9833 (ordered write-gate list) and 9834 (tool descriptions) | same surfaces | gate list; descriptions | the completion-claim gate stays in the list; no edge | compatible |
| Memory-service plan (`plans/review-all-s26-memory-service-write-path-and-graph-client-prd.md`), tasks 9243, 9247, 9174 | they move what α and β edit | metadata validation, `update_memory`, `search` | file locks; α and β edit at whatever path | compatible |
| `plans/memory-referent-fidelity-prd.md`, tasks 3674, 3676; tasks 9654, 10521 | same call site | `entities_gate.py` | independent; α changes no referent source | compatible |
| `plans/write-triage-link-healing-prd.md`, task 6183 (typed link acknowledgement); tasks 6191, 6192 (turning link-heal writes on) | same reply; same records | `add_memory` reply; notes metadata | separate keys; α's tests pin that a heal patch keeps the link keys | compatible |
| Task 7163 (refuse content edits of a note that has children) | affects notes this plan amends | notes with amendments | accepted consequence, stated in C7 | compatible |
| `plans/consolidation-adjudicator-prd.md` (automatic consolidation; code on main, not switched on) | this plan constrains | the canonical's metadata | α: the canonical carries the union of links | at α |
| Task 8589 (moves the schema ladder out of `sqlite_task_backend.py`) | same ladder | task store schema version | δ adds the next free step at whatever path; file locks | compatible |
| Embedder cutover, tasks 6800–6810 (re-embeds the task corpus; 6804 gives the search threshold a config home) | changes what neighbours are returned | task corpus vectors | independent; γ's mode reads whatever vector is stored and takes its threshold as an argument. The 43% usefulness figure should be re-measured after cutover | compatible |
| Completion-claim tasks outside R8's nine: 7679, 7681, 8237, 9769, 10375, 10376, 10377, 10862, 11920, 12272, 12401 (in progress), 7695, 10495 | same files as η | the check's shared parts and its audit script | untouched; file locks; decompose re-reads each and cancels any that turns out to be only about the task part | at decompose |
| Tasks 3260, 9204, 9214 (`metadata.files` ownership) | none | — | C5 neither reads nor writes `metadata.files` | no seam |
| Tasks 8811, 9235, 8708, 9288, 7427, 8995 (briefing refactors) | same files as ε | `briefing.py`, `memory_recall.py` | file locks; no edge | compatible |
| Task 3131 (deferred; memory-writing instructions) | same site as α | `roles.py::_MEMORY_INSTRUCTIONS` | independent wording | compatible |
| Task 3254 (per-task search hints) | none | — | untouched (R6) | out of scope |
| Task 6698 (human gate for the next whole-project review) | none | — | no task it waits on gains an edge to this plan | no seam |

## Decomposition plan

Sizes are expected changed lines. The Greek labels are this plan's own and unrelated to plan 1's.

- **η — Retire the completion-claim check's task part.** fused-memory:
  `services/completion_claim_gate.py`, `server/tools.py`, their tests,
  `scripts/audit_unverified_completion_claims.py`; escalation: `authority.py`; documents:
  `docs/escalation-standing-policy.md`, `skills/escalation-watcher/SKILL.md`, the tool descriptions. ~600,
  mostly deletion. Contract C8. Signal: through the server's tool, `add_memory` with "task N's fix has been
  applied" while N is pending is stored with no `unverified_claim` key and files no escalation, and its
  reply carries `task_facts` showing N pending; the same sentence naming a commit absent from the
  repository is still tagged. Prereqs: 10085.
- **γ — Task reads for briefings: facts by id, neighbours of a task, a journal row per task search.**
  fused-memory: `server/tools.py`, `middleware/task_interceptor.py`, `middleware/task_curator.py`,
  `services/read_rollup.py`, `services/read_telemetry.py`, `tests/_fused_memory_tool_surface.py`;
  orchestrator: `chronic_flake.py` (passes caller identity); tests. ~900. Contract C4. Intermediate: unlocks
  ε. Its own check: `get_task_facts` for a done, a missing and an unregistered-project reference returns
  the three outcomes; `search_tasks(similar_to=N)` returns neighbours without N and makes no embedding
  call; each call leaves one journal row naming its caller. Prereqs: η (same file).
- **δ — The landed-files index: table, writer at the done write, rebuild script, read tool.** fused-memory:
  `backends/sqlite_task_backend.py`, `backends/task_backend_protocol.py`,
  `middleware/task_interceptor.py`, `server/tools.py`, `scripts/rebuild_task_landed_files.py` (new),
  `tests/_fused_memory_tool_surface.py`; tests. ~1,100. Contract C5. Intermediate: unlocks ε and ζ. Its
  own check: setting a task done with a `merged` completion record over a real merge commit in a fixture
  repository writes rows equal to that merge's files; `find_tasks_by_landed_files` returns the task for
  one of those paths, ranked below a task that matched a path nothing else touched; on an empty table
  `indexed_through` is null; a "found on main" completion writes no rows. Prereqs: γ (same file).
- **ε — Briefings print dependencies with status, similar tasks and tasks that changed your files.**
  orchestrator: `agents/briefing.py`, `agents/memory_recall.py`, a new renderer module beside
  `agents/live_task_status.py`, tests. ~1,200. Contract C6. Signal: an architect's briefing for a task with
  a dependency shows that dependency's title and status and a similar-tasks block; an implementer's
  briefing whose plan names a file another task landed on last week shows that task in the changed-files
  block; with the task store detached each block prints its one-line form. Prereqs: γ, δ, and the
  measurement in Pre-conditions.
- **α — Keep the declared links on every memory.** fused-memory: `utils/referent_resolution.py`,
  `server/entities_gate.py`, `memory_metadata.py`, `services/memory_service.py`,
  `services/declared_link_registry.py` (new), `services/queued_writes.py`,
  `services/consolidation_ops.py`, `server/tools.py`, and `server/main.py` if the registry needs the same
  startup wiring as the planned-episode registry; orchestrator: `agents/roles.py` (the writing
  instructions say when to declare a relation and when to declare a file); documents:
  `.claude/commands/memory.md`, `CLAUDE.md`; tests, including the one that today pins "a notes write is
  never rejected for a contradicted declaration". ~1,800. Contracts C1, C2. Intermediate: unlocks β and ζ.
  Its own check: a notes `add_memory` declaring `{'id': N, 'relation': 'blocker'}` and
  `{'kind': 'file', 'path': P}` is returned by `get_memories_by_metadata(filters={'task_links': '<ref>'})`
  with the relation and by `filters={'file_links': P}`; a word outside the four and two relations on one
  task are rejected with the hint; a graph write's link is in the registry under its episode; a
  caller-supplied `task_links` is not stored. Prereqs: 10085, δ (same file).
- **β — Recall reads declared links: fourth structural source, per-result links, relation readings.**
  fused-memory: `models/memory.py`, `services/memory_service.py`, `middleware/recall_annotation.py`,
  `server/task_facts_reply.py`, `services/read_telemetry.py`, `server/tools.py`; orchestrator:
  `agents/live_task_status.py`, `agents/memory_recall.py`; tests in both. ~1,300. Contract C3. Signal: a
  `search` through the server's tool that returns a note declaring `fix` on a pending task shows that task
  with `links[0].reading == "fix not landed"`; after the task is set done the same search shows "fix
  landed" with the memory text unchanged; a briefing built from that reply prints the reading. Prereqs: α.
- **ζ — The overtaken-claim adjudicator, in shadow.** fused-memory:
  `maintenance/overtaken_claim_candidates.py`, `maintenance/overtaken_claim_adjudicator.py`,
  `maintenance/overtaken_claim_sweep.py`, `maintenance/overtaken_claim_ledger.py` (new),
  `scripts/overtaken_claims.py` (new), `config/config.yaml`, `config/schema.py`, the judge's brief; repo
  root: `scripts/fused-memory-overtaken-claims.service`, `.timer`, their wrapper script and timer installer
  (new, the four-file convention in `OPERATIONS.md`), an entry in `scripts/expected_user_timers.py`,
  `OPERATIONS.md`; tests. The timer's wrapper runs δ's rebuild script before the sweep. ~2,800.
  Contract C7. Signal: with a note declaring `blocker` on a task that is then set done, one sweep in shadow
  records one ledger row with a verdict, writes no memory and lists the candidate in its report; with
  writes on and a calibration record present, the same sweep adds one amendment, a search for the note
  returns it under `grouped.amendments`, a second sweep adds nothing, and reopening the task adds the
  reopened amendment once; a note declaring a file gets a `file_marker` verdict only after a commit touches
  that file; three failed batches in a row file one escalation. Prereqs: α, δ.
- **ω — Integration gate: the boundary test table on the merged tree.** Tests only. Signal: every row of
  the Boundary-test sketch passes against main. Prereqs: β, ε, ζ, η.
- **π — Deployment: restart, backfill, timer, live check.** An operator leaf
  (`execution_class: operational`), because it restarts services and installs a timer, as link-heal's
  equivalent did. Steps: confirm the memory server and the orchestrators run the merged code; run the
  rebuild script once per registered project; install and enable the timer; confirm a live `search` shows
  a declared reading, a freshly dispatched briefing shows the three blocks, and the first timer run wrote a
  shadow report; report task-search calls per day by caller from the journal. Signal: those five
  observations recorded on the task. Prereqs: ω.
- **θ — Gate: review the shadow verdicts and rule on turning writes on.** A human decision gate that opens
  30 days after π, or earlier at the operator's request once the ledger holds 40 `task_link` verdicts. The
  session that handles the gate assembles the packet: the verdicts per kind, an agent rater's labels against the note texts, the agreement figure, how
  often readers met an overtaken reading (C3's counts), and task-search use. Leo rules per kind: on, or
  stays off. A kind with too few verdicts to judge stays off, and the ruling says when to look again.
  Signal: the ruling recorded on the task. Prereqs: π.
- **λ — Apply the ruling.** Adds the calibration record(s) to the tracked calibration file and sets
  `overtaken_claims.writes` as ruled. A small config leaf; cancelled if the ruling is "off" for every kind.
  Signal: main holds a calibration record and `writes` on for each ruled kind, and the first sweep report
  after the memory server reloads its config says writes are on for that kind. Prereqs: θ.

Edges: η→10085 · γ→η · δ→γ · ε→γ,δ · α→δ,10085 · β→α · ζ→α,δ · ω→β,ε,ζ,η · π→ω · θ→π · λ→θ.
Ready when 10085 lands: η. The two recall routes (γ, δ, ε) need nothing from the declared-link work and
come first.

Design invariants (`docs/legibility/design-invariants.md`), advisory walk at authoring; decompose repeats
it per task. `one-fact-one-home`: nothing stores a status (D10); the relation words, the reading table, the
ranking and the files of a landing each have one home, except the four words the orchestrator must repeat,
which the shared fixture guards. `corroborate-before-acting`: C7 re-reads before each write.
`storm-escape-required`: C7's five alarms. `no-silent-fail-soft`: the reply's unavailable key, the
`NoStoredVector` answer, the briefing's one-line forms, the index's two gap fields.
`readers-prove-their-producer`: the index says when nothing has been recorded; ε's and β's signals read
what a real write stored; θ rules only on kinds that produced verdicts. `loop-thread-occupancy-bounded`:
the adjudicator runs outside the server and is capped per run; the index's git call runs off the event
loop; the read tools bound their inputs. `contracts-machine-checked`: declarations are validated at the
gate, unconditionally. `holds-owned-and-bounded`: shadow is owned by θ with a 30-day opening; a kind left
off is owned by θ's ruling; backlog and withheld writes are alarmed. `guards-exercise-behaviour`: every
signal drives the real path. `structured-facts-at-failure`: ledger rows carry typed failures, as
link-heal's do. `exceptions-owned-or-ratified`: no allow-list entry or suppression is added.
`status-matches-liveness`, `sampler-vocabulary-one-table`, `scheduling-state-survives-restart`: not
engaged. No waiver.

Quality heuristics that bind most (`docs/code-quality.md`): *structured data instead of meaningful strings*
(a declared relation replaces prose such as "blocked on task N"); *SPOT*; *clear invariants informatively,
redundantly, uniformly enforced* (the declaration check now covers both stores); *deep modules with
coherent narrow interfaces* (one reader for stored declarations, one function for readings); *prefer
stateless interactions* (the judge sees only its listed inputs); *well-defined purpose for each entity* and
*no file too large* (the adjudicator is four modules by responsibility; nothing new lands in
`server/tools.py` beyond tool bodies and call sites).

## Boundary-test sketch

| # | Scenario | Preconditions | Asserts |
|---|---|---|---|
| B1 | A note keeps a task link | `add_memory`, notes category, `entities=[{'id': N, 'relation': 'blocker'}]` | the record has the reference in `task_links` and the relation; the lookup by reference returns it |
| B2 | A graph write keeps a link | graph category, same declaration | the registry has the episode's row; a search hit on a fact from that write has the link |
| B3 | Bad relation | relation `depends` | `ValidationError` listing the four words; nothing written |
| B4 | Two relations, one task | `blocker` and `fix` on N | `ValidationError`; nothing written |
| B5 | Caller forges a key | `metadata={'task_links': [...]}`, no `entities` | the stored record has no link |
| B6 | Near-miss declaration on a note | content cites task 3129 only, declares 3128 | `DeclaredReferentConflictRejected`, as for a graph write |
| B7 | A note keeps a file link | `entities=[{'kind': 'file', 'path': P}]` | `file_links` holds P; a path with `..` is a `ValidationError` |
| B8 | File entry on a graph-only write | graph category, no `dual_write` | `ValidationError` naming `dual_write` |
| B9 | Reading follows the task | note declares `fix` on pending N; then N set done | search shows "fix not landed", then "fix landed"; the memory text is unchanged |
| B10 | Cancelled task | `blocker` on N, N cancelled | "blocker withdrawn" |
| B11 | Per-result ties | two hits involve N, one declaring it and one naming it in text | N's `links` has one structural and one mentioned entry |
| B12 | Old orchestrator, new reply | plan 1's reader given a reply with `links` | it parses; the block renders without readings |
| B13 | Registry unreadable | registry file locked | `declared_links_unavailable` with a reason; graph hits still tie by plan 1's sources |
| B14 | Consolidation keeps links | two notes declaring N folded into a canonical | the canonical carries N |
| B15 | `update_memory` cannot touch links | a metadata patch setting `task_links`; a replace-mode update | the stored links are unchanged in both |
| B16 | Task claim no longer judged | `add_memory` "task N's fix has been applied", N pending | stored; no `unverified_claim`; no escalation; the echo shows N pending |
| B17 | Commit claim still judged | the same sentence naming an absent commit | tagged as before |
| B18 | Facts by id | references: done, missing, unregistered project | found, `no_such_task`, `could_not_check` |
| B19 | Neighbours | `search_tasks(similar_to=N)`, one task spawned from N | N and the spawned task absent; no embedding call; one journal row naming the caller |
| B20 | Landing indexed | a task set done with a `merged` record over a real merge | rows equal the merge's files; the read tool returns the task for one of the paths |
| B21 | Busy file ranks low | task X matched only on a file ten tasks landed on, task Y on a file only Y landed on | Y above X |
| B22 | Empty or incomplete index | no landing recorded; then one `merged` task without rows | `indexed_through` null; then `unindexed_merged_tasks` 1; the briefing prints the matching line |
| B23 | Briefings end to end | an architect dispatch with one dependency; an implementer dispatch whose plan names a file another task landed on | architect: dependency with title and status, similar-tasks block; implementer: changed-files block, similar-tasks block |
| B24 | Shadow sweep | note declaring `blocker` on N; N done; writes off | one ledger row; no memory written; listed in the report |
| B25 | Amendment | the same with writes on and a calibration record | one amendment with `source: overtaken_claims` in the parent's category; under `grouped.amendments`; a second sweep adds nothing |
| B26 | Input moved | N reopened between judging and writing | no write; `stale_input` recorded |
| B27 | Reopen after amendment | N reopened after B25 | one reopened amendment; none on the next sweep |
| B28 | File marker | note declaring file P; a commit lands on P | a `file_marker` candidate is judged; with no later commit there is none |
| B29 | Failure storm | the model call fails for three batches | one escalation under the adjudicator's own name |
| B30 | Identity changed | writes on, then the prompt changes | no write; the withheld-writes alarm files |

## Out of scope

- Delivering or retiring per-task search hints (task 3254; R6).
- Amending graph-store facts; tying a task to a thing in the graph beyond the write that declared it.
- Backfilling links onto existing memories; having a model label relations on old memories.
- Improving the text scan (bare number lists, ranges, a project named earlier in the sentence). Declared
  links are the answer for new memory; the scan stays as plan 1 left it.
- A subsystem route.
- Retiring the commit and ticket parts of the completion-claim check; removing stored `unverified_claim`
  tags; changing the nightly staleness metric
  (`fused-memory/scripts/memory_eval_staleness_sweep.py::terminal_staleness`).
- Free-form relations; relations between two tasks; file links on graph-store records.
- Making the task-finish path durable.
- Indexing direct commits to main.
- Escalation and merge-queue state as task facts (plan 1's exclusion stands).

## Open questions (tactical)

1. **Model and batch size for the adjudicator.** Suggested: the link adjudicator's defaults. Decide in ζ.
2. **Diff cap for `file_marker`.** Suggested: the path's diff since the note was created, capped at the
   adjudicator's field limit, newest changes first. Decide in ζ.
3. **Which branch counts as main per project,** for the `file_marker` check. Suggested: the branch the
   completion-record commit check already uses. Decide in ζ.
4. **Where the briefing blocks sit and whether similar tasks need a score floor.** Suggested: a "Related
   tasks" heading after the memory context; no floor beyond the task search's own. ε may adjust within C6.
5. **A payload index on the link keys.** A lookup by reference took 0.2 to 0.8 s over 41 thousand notes
   without one. Suggested: add one only if α or ζ measures a need.
6. **Alarm ceilings and minimum samples.** Suggested: start from link-heal's values; θ's ruling sets the
   `overtaken` band.
7. **Whether a declared file must exist when the memory is written.** Suggested: no check; a path that never
   changes simply never becomes a candidate.
