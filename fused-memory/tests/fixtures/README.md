# fused-memory test fixtures

Committed fixture data for `fused-memory/tests/`. Each fixture carries
per-record `provenance` so any label can be audited back to the artifact
that produced it.

---

## `write_triage_calibration.jsonl`

A labeled corpus of memory entries from the 2026-07-27 `reify` curator
milestone-gate session, used by
`fused-memory/scripts/calibrate_write_triage.py` to derive the write-triage
band thresholds `T_high` / `T_low` from **measured** similarity
distributions (PRD `docs/prds/memory-write-path-convergence.md` §9 leaf α,
contract C1, decision D1).

The point of the fixture is that the labels are *curator ground truth*: a
human-in-the-loop adjudicated, for each cluster of similar memories,
whether the members were genuine rediscoveries of one fact (duplicates) or
genuinely different claims that merely look alike (the hard negatives). No
threshold is assumed anywhere; the fixture supplies the population the
thresholds are measured over.

### Record schema

One JSON object per line:

```
{
  "memory_id":  "<full 36-char UUID>",       // the Mem0 entry id
  "content":    "<verbatim stored text>",    // required, non-empty
  "category":   "<fused-memory category>",   // e.g. procedural_knowledge
  "agent_id":   "<writer agent id|null>",
  "created_at": "<ISO-8601 timestamp|null>",
  "cluster_id": "<full 36-char UUID>",       // the CANONICAL's memory_id
  "label":      "duplicate" | "canonical" | "distinct" | "pseudo_contradiction",
  "provenance": {
    "gate_id":         "esc-NNNN",           // adjudicating milestone gate
    "transcript_line": <int>,                // 1-based line the content came from
    "source":          "<extraction route>"  // see "Fidelity order" below
  }
}
```

`cluster_id` is the **canonical entry's UUID, never the gate id.** Gates
`esc-5534`, `esc-5547`, `esc-5561` and `esc-5610` each produced *two*
canonicals, so keying clusters by gate would fuse two canonicals' members into
one cluster and inject pairs that are not duplicates into the positive
class — which would drag the derived `T_high` downward and manufacture
exactly the deterministic-band false positives the calibration exists to
measure. `gate_id` is retained only as per-record provenance.

### Labels

| label | meaning |
|---|---|
| `canonical` | the surviving entry the curator wrote to replace a cluster |
| `duplicate` | a member the curator merged into / superseded by that canonical — a curator-confirmed genuine rediscovery (the positive class) |
| `distinct` | same cluster, but the curator ruled the entries are *not* the same claim (`esc-5606`: "they are not three competing answers to one question") — a hard negative |
| `pseudo_contradiction` | entries that read as contradictory but were adjudicated *both correct* (`esc-5557`, `esc-5626`: the contradiction was an omission, not a disagreement) — a hard negative |

### Derivation provenance

Both source artifacts are **machine-local and outside this repo**, which is
precisely why the extracted fixture is committed rather than re-derived at
test time. The tests must run in CI with no access to either path.

**(a) Content / category / agent_id / created_at** — extracted from the
curator session transcript:

```
/home/leo/.claude/projects/-home-leo-src-reify/bceaf4a6-d79e-44f3-8422-b152906f70cb.jsonl
```

`tool_use` blocks pair to `tool_result` blocks on
`tool_use.id == tool_result.tool_use_id` (293 ↔ 293, zero orphans).
Note that `category` is **not** a top-level key on a
`mcp__fused-memory__get_memory_by_id` payload — it lives at
`metadata.category`, alongside `metadata.agent_id` / `metadata.created_at`.

Fidelity order for content recovery (recorded per record in
`provenance.source`):

| source | notes |
|---|---|
| `get_memory_by_id` | full record; highest fidelity |
| `search` | result rows carry content + category |
| `get_memories_by_metadata` | content lives at `metadata.data`; there is **no** top-level `content` key |
| `add_memory_input` | the curator's own write, recovered from the call input |

Gotcha: three Stage-1 suppression records have a `metadata.data` that is
only a short `STAGE 1 FLAG SUPPRESSION task_id=...` stub while the real
substance sits in `metadata.reason`. Both are read, or those records are
under-recovered.

**(b) Cluster membership and disposition** — derived from the explicit
edges the curator wrote into `add_memory` metadata in the same session
(`merged_from`, `supersedes`, `retired_suppressions`), each canonical
identified by `metadata.source == 'curator_gate_NNNN'`. These edges
attribute each member to a *specific* canonical, which is what makes
canonical-keyed clusters machine-exact.

The 21 resolved `milestone_gate` escalations at
`/home/leo/src/reify/data/escalations/archive/2026-07-27/esc-*.json`
(gates 5534, 5541, 5547, 5552, 5557, 5560, 5561, 5563, 5564, 5567, 5571,
5600, 5603, 5606, 5610, 5622, 5626, 5631, 5634, 5636, 5637) are the
cross-check for the same information; the 19 gates fetched in-session are
inlined in the transcript verbatim. **`resolution_class` and `root_cause`
are null on all 21** — in the archive store *and* in-transcript — so the
`distinct` / `pseudo_contradiction` dispositions were curated from the
`resolution` prose by hand, not machine-parsed. That is why every record
carries a `provenance` block.

### Exclusions

Deliberately **not** emitted:

- `8d79e0e4…` — an intra-session canonical: created and then superseded
  within the same session, so it is an artifact of the curation run rather
  than a member of the pre-existing population.
- `43a47400…` — a spent Stage-1 flag marker: a meta-record *about* a
  memory, not a topical entry, so it has no meaningful place in a
  similarity distribution.
- Any id whose content could not be recovered from the transcript. These
  are **excluded and tallied**, never emitted with placeholder content —
  a placeholder would corrupt the measured similarity distributions.

### Coverage

Measured at extraction (`step-2`); see `Known label ambiguities` below for
the caveats these counts carry.

<!-- COVERAGE:BEGIN -->
**Records emitted: 104** across **20 clusters**.

| label | count |
|---|---|
| `duplicate` | 75 |
| `canonical` | 20 |
| `pseudo_contradiction` | 6 |
| `distinct` | 3 |

Recovery source, per record:

| `provenance.source` | count |
|---|---|
| `get_memory_by_id` | 69 |
| `add_memory_input` | 20 (the canonicals) |
| `search` | 11 |
| `get_memories_by_metadata` | 4 |

Accounting against the session's 90 `delete_memory` calls — every id is
either emitted or explicitly tallied, none silently dropped:

| disposition | n | why |
|---|---|---|
| emitted as a cluster member | 84 | |
| excluded — intra-session canonical | 1 | `8d79e0e4…` |
| excluded — spent Stage-1 flag marker | 1 | `43a47400…` |
| excluded — canonical unrecoverable | 3 | gate `esc-5571` (below) |
| excluded — ambiguous attribution | 1 | `97557618…` (below) |
| **total** | **90** | |

Plus the 20 canonicals themselves (each keying its own cluster) = 104
records. **Content recovery was complete: 0 records were dropped for
unrecoverable content**, so no record carries placeholder text.
<!-- COVERAGE:END -->

There is deliberately **no test asserting a total record count.** The three
available counts disagree — the session issued 90 `delete_memory` calls,
the PRD says 89, and the topical population differs again after the
exclusions above — so any pinned total would be a test that could not be
made green without falsifying the data. The tests assert label and
referential invariants instead (one canonical per cluster, no dangling
members, the `esc-5606` distinct-triple, the `esc-5557`/`esc-5626`
pseudo-contradictions), which are the properties the calibration actually
depends on.

### Known label ambiguities

Recorded rather than silently guessed:

- **`esc-5561`** produced two canonicals (`0e81aa96…`, `c8ca5f55…`) but its
  9 members are all attributed to `0e81aa96…`; the 9-to-2 split is not
  machine-resolvable from the session edges.
- **`c759c53b…` / `9f2d2ae6…`** carry a secondary cross-reference from
  `esc-5600` in addition to their primary cluster attribution.
- **`97557618…` is excluded, not coin-flipped.** It is named in the
  `merged_from` of *both* `esc-5547` canonicals (`d4b39613…` at transcript
  line 386, `a063640d…` at line 389) — the only id in the session whose
  edges name two owners. Forcing it into one cluster would make its pairs
  against the other canonical's members read as *unrelated* negatives when
  they are in fact near-duplicates; because `T_high` must exceed every
  measured negative, one spuriously-high negative can drag the headline
  threshold up on its own. Excluding one record is the cheaper error.
- **`esc-5571`'s cluster is absent entirely.** Its canonical `add_memory`
  call (transcript line 527) returned `"The operation timed out."` rather
  than a `memory_ids` payload, and the curator never retried it, so the
  canonical's UUID is unrecoverable. Its 3 `retired_suppressions` members
  (`48c5cba2…`, `f5a52915…`, `f0cb8363…` — the Stage-1 stub records) are
  therefore dropped rather than emitted against a fabricated cluster id,
  which would have violated the no-dangling-members invariant.
- **The 6 members of the excluded `8d79e0e4…` are re-attributed to
  `bf91bc5c…`**, the `esc-5610` canonical that superseded it within the
  same session. An excluded canonical never takes ownership, so its
  members fall through to the surviving one rather than being orphaned.

### `write_triage_calibration.canonical_aliases.json`

A **live-store** sidecar, not part of the curator-session extraction above
and deliberately kept out of the `.jsonl` fixture's own row shape (the
fixture's records must never change once labeled — see the schema note).
Maps `{old_cluster_canonical_id: current_memory_id}` for a `cluster_id`
that has since rotated out of the live `reify` store via a later
re-consolidation the curation session predates. Two consumers read it:

- `calibrate_write_triage.py --canonical-aliases` (`compute_recall_at_k`'s
  `aliases` kwarg), so a rotated cluster's recall is measured against its
  live successor instead of being silently excluded as a corpus gap forever;
- `eval_write_triage_judge.py --canonical-aliases`, where an attach to the
  successor counts as an attach to the cluster's canonical.

As of 2026-09-23, three of this fixture's 20 clusters have rotated:

| old `cluster_id` | current successor | evidence |
|---|---|---|
| `0e954870-bba1-44a7-81e9-5be94d5f6255` | `9b01e961-e086-428a-ad7e-68323b22f21a` | live `topic='docs-prd-landing'` closure record names `0e954870` explicitly as retired in favour of `9b01e961` (a same-cluster curator race, ~100min apart) |
| `168c3a6b-55dd-4f53-88e4-3a829ea210fc` | `bbc063a7-ea8f-4262-b9dd-eef3002a99a8` | live successor's `metadata.supersedes` names `168c3a6b` directly |
| `417d86d0-36fe-42c8-851a-9ed0a18c64bb` | `11ed0e22-b3ae-4635-909b-fa1eb4ae2f13` | live successor's `metadata.supersedes` names `417d86d0` directly; matches the pointer recorded in `plans/memory-subsystem-eval-design.md` §4 (the *Live-store probe facts* paragraph) |

This file is a **point-in-time observation of the live store**, not derived
data: as the `reify` corpus keeps consolidating, a successor id recorded
here can itself rotate again. Re-verify each entry (`get_memory_by_id`)
before trusting it in a future run rather than assuming it is still live.

---

## `write_triage_calibration_dark_factory.jsonl`

A SEPARATE labeled corpus for the `dark_factory` project, extracted from the
live `dark_factory` Mem0 store's retain-and-tag topic clusters (task 5547).
It exists because the `reify` fixture above cannot calibrate
`preferences_and_norms` (one cluster, so zero negative pairs) or
`observations_and_summaries` (4 duplicate pairs), and that corpus is closed.

It is calibrated **separately** —
`calibrate_write_triage.py --project-id dark_factory --fixture
tests/fixtures/write_triage_calibration_dark_factory.jsonl` — into its own
report, `calibration/write_triage_calibration_report_dark_factory.json`.
It is **never pooled** with the `reify` corpus: the script threads one
`--project-id` through every live read, the record schema has no per-record
project, and the `reify`-derived pooled `t_high`/`t_low` stay the calibration
of record for the write path (Leo ruling R3, 2026-09-21). Its per-category
cutoffs land in `config.yaml`'s `write_triage_project_calibrations.dark_factory`,
which only `scripts/audit_duplicate_memories.py --project-id dark_factory`
reads.

### Whose labels these are (R1)

These are **curator-session labels, not Leo-adjudicated per cluster.** Each
cluster's ruling was written by an LLM sitting under the gate-3200
retain-and-tag shape: the `curator-sitting-*` / `curator-gate-*` sessions,
plus `recon-stage-memory_consolidator` and one `claude-interactive`
canonical (`15019144…`, topic `ewa-circuit-breaker`). Leo ruled on
2026-09-21 that such labels are admissible alpha labels as-is (R1). This
extraction formed **no fresh opinion**: every label is read off text the
sitting wrote, and every non-canonical record quotes that text verbatim in
`provenance.ruling`.

### Provenance mapping

The record schema is the `reify` fixture's, with two differences:
`provenance.transcript_line` is `null`, and `provenance` gains `topic` and
`ruling`. A retain-and-tag sitting leaves no transcript to cite — the store
record IS the artifact — so any integer line number would be fabricated.

| store field | record field |
|---|---|
| the `canonical: true` record of a topic | `cluster_id` (its own id) and `label: "canonical"` |
| `metadata.topic` | `provenance.topic` |
| the canonical's `metadata.agent_id` (the adjudicating sitting) | `provenance.gate_id` |
| `metadata.supersedes` | not emitted: superseded ids are deleted, so excluded and tallied |
| no transcript | `provenance.transcript_line: null` |
| the extraction route, `get_memories_by_metadata(filters={'topic': <slug>})` | `provenance.source: "live_store_topic_scroll"` |
| the canonical text that decided the label | `provenance.ruling` (verbatim; fragments joined with ` [...] `) |
| `metadata.data` (there is no top-level `content` key) | `content` |
| the member's own `metadata.category` | `category` |

### Admission

A topic member is admitted only if all three hold:

1. its OWN `metadata.category` is `preferences_and_norms` or
   `observations_and_summaries`;
2. it carries no `metadata.parent_id` — an amendment or sighting child has
   no sitting ruling of its own;
3. it existed when the sitting ruled: `created_at` is at or before the
   canonical's `created_at`, OR the canonical's text names it by id prefix.
   A peer stamped onto the topic after the sitting, following its ACCRETION
   instruction, was never seen by the sitting, so labelling it would be a
   fresh opinion.

Every other member is excluded and tallied by its first failing rule, in
that order (`off_category`, `child_record`, `post_sitting_accretion`).
Each id in a canonical's `supersedes` is deleted (all six were re-verified
via `get_memory_by_id`: `found: false`, with a `consolidate_memories`
tombstone whose `absorbed_by` names the canonical), so it is tallied
`superseded_deleted` and never emitted with placeholder content.

An admitted member whose own category differs from its canonical's keeps
its own `category`. The two such records (`c6ff2aff…` in
`doc-prose-guard-policy-corrections`, `a59f060d…` in
`dashboard-redux-cache-buster`) therefore form no in-cluster pairs.
`partition_pairs_by_category` drops cross-category pairs; their
`observations_and_summaries` pairs against other clusters are ordinary
`unrelated` negatives.

### Labels (R2, applied mechanically)

| label | rule |
|---|---|
| `canonical` | the topic's `canonical: true` record |
| `duplicate` | a peer the canonical's text characterises — by id prefix, or by an identifiable attribute such as agent_id, timestamp, or "the stamped peers" as a whole — as a restatement, rediscovery, independent re-derivation or duplicate of the cluster's claim |
| `distinct` | every other admitted peer: a deliberately retained peer, a correction, a peer covered only by a blanket "each peer records one instance/shape/incident" statement, or a peer the text does not name at all |

`pseudo_contradiction` is **never emitted**: R2 rules only
duplicate-versus-distinct, so this corpus has no rule for that label. Labels
are **never** assigned by topic co-membership or by content similarity.

A restatement stamp wins even where the same text says the peer was ALSO
retained for unique detail (R2's "Otherwise"). Every such case is listed
under *Known label ambiguities* below.

`provenance.ruling` for an admitted peer the canonical does not name quotes
the sentence that covers it: the blanket peer statement where the sitting
wrote one, else its ACCRETION/retain instruction (the sitting retained the
peer and stamped no restatement). On a canonical, `ruling` quotes its
ACCRETION/retain statement, and is `null` for the two canonicals that wrote
none (`da97c3d0…`, `59c2c6e7…`).

### Per-canonical accounting

Admitted peers by label, and excluded members by reason. Every live topic
member is either emitted or tallied here.

| canonical | topic | `gate_id` (agent_id) | category | dup | distinct | off_category | child_record | post_sitting_accretion | superseded_deleted |
|---|---|---|---|---|---|---|---|---|---|
| `091af6df…` | `guard-tests-grep-code-not-prose` | `curator-sitting-2026-08-19` | preferences_and_norms | 0 | 4 | 1 | 0 | 3 | 0 |
| `a9f88c5b…` | `prd-generic-mode-overlay-absent` | `curator-sitting-2026-08-19` | preferences_and_norms | 4 | 0 | 0 | 0 | 0 | 0 |
| `2821a740…` | `doc-prose-guard-policy-corrections` | `curator-sitting-2026-09-03` | preferences_and_norms | 0 | 5 | 0 | 0 | 2 | 0 |
| `c3eff062…` | `verify-absence-claims-positive-control` | `recon-stage-memory_consolidator` | preferences_and_norms | 0 | 6 | 1 | 0 | 1 | 0 |
| `4cfade2c…` | `head-limited-grep-truncates-the-decisive-hit` | `curator-sitting-2026-09-08` | preferences_and_norms | 0 | 3 | 1 | 0 | 0 | 0 |
| `80df4bcb…` | `dashboard-redux-cache-buster` | `curator-sitting-2026-09-08` | preferences_and_norms | 0 | 16 | 14 | 1 | 1 | 0 |
| `1a21f587…` | `architect-plan-files-scope` | `curator-gate-5526-2026-09-17` | preferences_and_norms | 0 | 20 | 14 | 2 | 1 | 0 |
| `da97c3d0…` | `dark-factory-task-metadata-wire-coercion-norm` | `recon-stage-memory_consolidator` | preferences_and_norms | 0 | 0 | 0 | 0 | 0 | 2 |
| `27ca662a…` | `commit-planning-yaml-sidecar-comment-loss` | `curator-sitting-2026-08-19` | observations_and_summaries | 7 | 0 | 1 | 0 | 4 | 0 |
| `0d921da5…` | `resolve-ticket-timeout-discriminator` | `curator-sitting-2026-08-19` | observations_and_summaries | 0 | 9 | 3 | 0 | 2 | 0 |
| `15019144…` | `ewa-circuit-breaker` | `claude-interactive` | observations_and_summaries | 0 | 7 | 2 | 0 | 5 | 0 |
| `31a73fcd…` | `worktree-stale-base-premise-verification` | `curator-sitting-2026-08-27` | observations_and_summaries | 0 | 2 | 11 | 0 | 1 | 0 |
| `c7580b29…` | `gitops-quarantine-rename-worktree-bare-branch-name` | `curator-sitting-2026-08-27` | observations_and_summaries | 1 | 1 | 1 | 0 | 0 | 0 |
| `8b35701d…` | `watchdog-clock-gate-test-isolation` | `curator-sitting-2026-08-27` | observations_and_summaries | 0 | 0 | 7 | 0 | 0 | 0 |
| `c3cbe271…` | `mem0-tombstone-coverage` | `curator-sitting-2026-08-27` | observations_and_summaries | 0 | 1 | 1 | 0 | 0 | 0 |
| `62d0ebfd…` | `e2-bakeoff-gate-3200-review-findings` | `curator-sitting-2026-09-10-5318` | observations_and_summaries | 4 | 0 | 0 | 0 | 0 | 0 |
| `b410eb23…` | `write-classifier-hardcoded-openai-provider` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 1 | 0 | 0 | 0 | 2 |
| `59c2c6e7…` | `warm-lane-dot-task-destruction-paths` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 0 | 0 | 0 | 0 | 2 |

### Coverage

<!-- DARK_FACTORY_COVERAGE:BEGIN -->
Snapshot taken **2026-10-10** from the live `dark_factory` store:
**18 canonicals** (`count_memories_by_metadata(filters={'canonical': True,
'category': c})` = 8 `preferences_and_norms` + 10
`observations_and_summaries`). The task text measured 7 + 8 on
2026-09-21. The three added canonicals were written later by
`recon-stage-memory_consolidator` (`da97c3d0…`, `59c2c6e7…`, `b410eb23…`),
and each `supersedes` two now-deleted records.

**Records emitted: 109** across **18 clusters**.

| category | `canonical` | `duplicate` | `distinct` | total |
|---|---|---|---|---|
| `preferences_and_norms` | 8 | 4 | 52 | 64 |
| `observations_and_summaries` | 10 | 12 | 23 | 45 |
| **total** | **18** | **16** | **75** | **109** |

Accounting against the 189 live topic members (canonicals included) plus the
6 superseded ids:

| disposition | n |
|---|---|
| emitted canonical | 18 |
| emitted peer | 91 |
| excluded — `off_category` | 57 |
| excluded — `post_sitting_accretion` | 20 |
| excluded — `child_record` | 3 |
| excluded — `superseded_deleted` | 6 |
| **total** | **195** |

Pairs per category, as `partition_pairs_by_category` forms them:
`preferences_and_norms` 10 true_dup / 1629 unrelated / 377 hard_negative;
`observations_and_summaries` 39 true_dup / 871 unrelated / 80 hard_negative;
2880 cross-category pairs dropped.
<!-- DARK_FACTORY_COVERAGE:END -->

### Known label ambiguities

Recorded rather than silently resolved:

- **Restatement stamp beside a unique-detail retention**, labelled
  `duplicate` per R2's "Otherwise":
  - `e2-bakeoff-gate-3200-review-findings` (all four peers). The stamp is
    "Two findings, each independently recorded twice by two different agents".
    For the 09:49 `claude-interactive` pair (`3880719a…`, `b80c2304…`) it
    adds "independently restating them and dropping some measured detail".
    The same canonical also says "all four peers are RETAINED and none is
    absorbed; each holds measured detail found in no other". The 09:31
    `claude-review-df-3200` pair (`defdd6ca…`, `2272731a…`) are the first
    of each finding's two independent recordings. Labelling them `distinct`
    would turn each restatement pair into a hard negative.
  - `gitops-quarantine-rename-worktree-bare-branch-name`: `9d4ce9c8…` is
    "THE MECHANISM, re-derived independently". The peer list's lead-in says
    "each holding something the others do not".
  - `prd-generic-mode-overlay-absent` (all four peers). The stamp is "the
    record four separate sessions independently re-derived". The same text
    also cites "the newest peer" (`4f678382…`, by `created_at`) for what an
    overlay would buy, and an unidentified "one peer" for an embedded
    related norm.
- **Collective stamp.** `commit-planning-yaml-sidecar-comment-loss` names no
  peer by id. Its stamp is "VERIFIED REPEATEDLY across independent batches
  … Those per-batch citations live in the stamped peers". That
  characterises the stamped peers, as a whole, as independent
  re-verifications of the claim, so all seven admitted peers are
  `duplicate`. These seven supply 28 of the 39
  `observations_and_summaries` true_dup pairs, so this one reading decides
  whether that category clears `MIN_CATEGORY_PAIRS`.
- **"Independently" that is not a re-derivation.** `c6ff2aff…` was "written
  27s after 78a57f3f, independently". It is still `distinct`: the
  same text rules that the two "correct DIFFERENT things and neither
  supersedes the other".
- **The canonical's own count disagrees with admission.**
  `verify-absence-claims-positive-control` says "Four incident write-ups".
  Seven members pre-date it, and six are admitted (one is off-category).
  Admission keys on `created_at`, because the store records no topic-stamp
  time. A peer created earlier but stamped after the sitting is therefore
  admitted. All six are `distinct` either way.
- **Unnamed peers.** `architect-plan-files-scope`, `dashboard-redux-cache-buster`,
  `resolve-ticket-timeout-discriminator`, `ewa-circuit-breaker` and
  `guard-tests-grep-code-not-prose` carry admitted peers their canonical
  never names. They are `distinct` under the rule above, because no
  restatement stamp reaches them.

### Re-extraction

This file is a **point-in-time snapshot** of a live, still-accreting store.
Re-extracting it is a new fixture revision, not a refresh. It changes the
pair counts that
`test_calibrate_write_triage_projects.py::TestCommittedLiveStoreCalibration`
recomputes from this file, so it forces a re-run of the dark_factory
calibration and a re-commit of its report and config entry.

---

## `write_triage_calibration_solar_challenge.jsonl`

A SEPARATE labeled corpus for the `solar_challenge` project, extracted from the
live `solar_challenge` Mem0 store's retain-and-tag topic clusters (task 7147)
by the recipe of `write_triage_calibration_dark_factory.jsonl` above. It is
calibrated **separately** —
`calibrate_write_triage.py --project-id solar_challenge --fixture
tests/fixtures/write_triage_calibration_solar_challenge.jsonl` — into its own
report, `calibration/write_triage_calibration_report_solar_challenge.json`,
and is **never pooled** with the `reify` corpus (R3). A derived cutoff would
land in `config.yaml`'s `write_triage_project_calibrations.solar_challenge`,
which only `scripts/audit_duplicate_memories.py` reads. The write path keeps
the pooled `reify` bands.

### Whose labels these are (R1)

These are **curator-session labels, not Leo-adjudicated per cluster.** 11 of
the 14 canonicals were written by `recon-stage-memory_consolidator`. The other
three were written by task agents that stamped `canonical: true` themselves:
`claude-task-877-implementer` (`f8478d71…`), `claude-task-488-implementer`
(`c44b097f…`) and `claude-task-335-architect` (`bf29172c…`). R1 (Leo,
2026-09-21) admits sitting-written labels as-is, and the dark_factory corpus
already admits one non-curator author (a `claude-interactive` canonical). The
three task-agent canonicals are admitted on that precedent and disclosed here.
Together they contribute two peers (`cdbb67d3…`, `77f2f17e…`). As for
dark_factory, this extraction formed **no fresh opinion**. Every
non-canonical record quotes the deciding text verbatim in `provenance.ruling`.

### Provenance mapping

Identical to the dark_factory mapping above, with one addition.
`metadata.supersedes` there was always a deleted id. Here, 11 of the 20
superseded ids are **still live**: every id the three task-agent canonicals
supersede, because those agents wrote `supersedes` without deleting
anything. A live superseded id that is a topic member is admitted like any
other member (`cdbb67d3…`, `77f2f17e…`). A live superseded id OUTSIDE the
topic is not a member of the cluster, so it is tallied
`superseded_live_off_topic` and not emitted.

### Admission

The dark_factory rules, in the same order, with one change. Rule 1 admits a
member whose OWN `metadata.category` is any of
`fused_memory.models.enums.MEM0_PRIMARY`: `preferences_and_norms`,
`procedural_knowledge` or `observations_and_summaries`. dark_factory's
two-category restriction was a dark_factory scoping choice, because the `reify`
corpus already calibrates `procedural_knowledge`. It was never part of R1 or
R2. Solar has no other corpus, and `procedural_knowledge` holds 4 of these 14
canonicals and 15 of `solar_challenge_platform`'s 22, so excluding it would
leave solar's largest category uncalibrated. No member was off-category.

Every excluded member is tallied by its first failing rule: `off_category`,
`child_record`, `post_sitting_accretion`. Each id in a canonical's
`supersedes` is tallied `superseded_deleted` when `get_memory_by_id` answers
`found: false`, and `superseded_live_off_topic` per *Provenance mapping*.

`provenance.ruling` follows the dark_factory rule for a peer the canonical
never names: the blanket peer statement where the sitting wrote one, else its
ACCRETION/retain instruction. Three canonicals wrote neither: `f8478d71…`,
`c44b097f…`, and on `solar_challenge_platform` `c05b41d4…`. For their unnamed
peers, `ruling` quotes the canonical's opening statement of its claim, the
claim the text never says the peer restates. A canonical's own `ruling` quotes
its ACCRETION/retain statement, and is `null` where it wrote none.

### Labels (R2)

The dark_factory R2 table, applied verbatim. The result is **zero
`duplicate` records**. No solar canonical characterises any peer as a
restatement, rediscovery, independent re-derivation or duplicate of the
canonical's own claim, by id prefix, by attribute or by collective stamp.
Every admitted peer is `distinct`. Most of these canonicals are INDEX records:
they name each peer for the one constituent claim, reading or occurrence it
holds. So every category forms **zero `true_dup` pairs**, and its calibration
outcome is a measured refusal (`empty_class`). That is a property of the
corpus, not of the extraction. The judgement calls that decide it are listed
under *Known label ambiguities*.

### Per-canonical accounting

Admitted peers by label, and excluded members by reason. Every live topic
member is either emitted or tallied here.

| canonical | topic | `gate_id` (agent_id) | category | dup | distinct | off_category | child_record | post_sitting_accretion | superseded_deleted | superseded_live_off_topic |
|---|---|---|---|---|---|---|---|---|---|---|
| `093c7b03…` | `task-102-edge-count-recheck-cluster` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| `a2d47c99…` | `task-94-96-liveness-check-cluster` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 10 | 0 | 0 | 4 | 1 | 0 |
| `6d9474b0…` | `task-99-stage2-addenda-cluster` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 9 | 0 | 0 | 3 | 0 | 0 |
| `8f26eeac…` | `task-98-namespace-count-recheck-cluster` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 3 | 0 | 0 | 2 | 0 | 0 |
| `7bd1ff07…` | `entity-merge-audit-20260919-flag-history` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 2 | 0 | 1 | 0 | 0 | 0 |
| `5e93c78b…` | `stage2-relay-llm-analysis-gap-flag-history` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 9 | 0 | 1 | 0 | 0 | 0 |
| `01ebe34c…` | `review-solar-challenge-20261013` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `0a2e32a2…` | `license-header-spdx-convention` | `recon-stage-memory_consolidator` | preferences_and_norms | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| `2432a184…` | `test-anti-pattern-prose-and-introspection-guards` | `recon-stage-memory_consolidator` | preferences_and_norms | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| `f8478d71…` | `dependency-floor-contracts` | `claude-task-877-implementer` | preferences_and_norms | 0 | 1 | 0 | 0 | 0 | 0 | 3 |
| `6b6817b4…` | `web-assistant-anthropic-lazy-import-gotcha` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 0 | 0 | 2 | 0 | 2 | 0 |
| `87340b3c…` | `followup-dispatched-before-parent-gotcha` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 2 | 0 | 9 | 2 | 0 | 0 |
| `c44b097f…` | `cli-fleet-simulator-seam` | `claude-task-488-implementer` | procedural_knowledge | 0 | 1 | 0 | 0 | 1 | 0 | 4 |
| `bf29172c…` | `fleet-wide-home-settings` | `claude-task-335-architect` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 0 | 2 |

### Coverage

<!-- SOLAR_CHALLENGE_COVERAGE:BEGIN -->
Snapshot taken **2026-10-21** from the live `solar_challenge` store: **14
canonicals** (`count_memories_by_metadata(filters={'canonical': True,
'category': c})` = 7 `observations_and_summaries` + 4 `procedural_knowledge`
+ 3 `preferences_and_norms`). There were 13 on 2026-10-19; the 14th,
`f8478d71…`, was written at 2026-10-19T18:21Z.

**Records emitted: 57** across **14 clusters**.

| category | `canonical` | `duplicate` | `distinct` | total |
|---|---|---|---|---|
| `observations_and_summaries` | 7 | 0 | 39 | 46 |
| `procedural_knowledge` | 4 | 0 | 3 | 7 |
| `preferences_and_norms` | 3 | 0 | 1 | 4 |
| **total** | **14** | **0** | **43** | **57** |

Accounting against the 82 live topic members (canonicals included) plus the
18 superseded ids outside them. The other two superseded ids, `cdbb67d3…` and
`77f2f17e…`, are live topic members and are counted as emitted peers.

| disposition | n |
|---|---|
| emitted canonical | 14 |
| emitted peer | 43 |
| excluded — `off_category` | 0 |
| excluded — `child_record` | 13 |
| excluded — `post_sitting_accretion` | 12 |
| excluded — `superseded_deleted` | 9 |
| excluded — `superseded_live_off_topic` | 9 |
| **total** | **100** |

Pairs per category, as `partition_pairs_by_category` forms them:
`observations_and_summaries` 0 true_dup / 860 unrelated / 175 hard_negative;
`procedural_knowledge` 0 true_dup / 17 unrelated / 4 hard_negative;
`preferences_and_norms` 0 true_dup / 5 unrelated / 1 hard_negative;
534 cross-category pairs dropped.
<!-- SOLAR_CHALLENGE_COVERAGE:END -->

### Known label ambiguities

Recorded rather than silently resolved:

- **Re-verification series, labelled `distinct`. This is the decisive call.**
  Four INDEX canonicals describe peers as re-verifications or rechecks:
  - `093c7b03…`, "a recurring periodic edge-count re-verification series"
    (`b7eadd06…`, `ba81cec0…`, `b35881f1…`, `a78981b4…`, `ca5506a3…`);
  - `8f26eeac…`, three addenda "each re-verifying the …
    count snapshot and finding the prior one stale";
  - `6d9474b0…`, "three confirmatory worktree-existence-oscillation
    rechecks" (`9d3d5b4c…`, `2f61f324…`, `d66e2445…`);
  - `a2d47c99…`, "Later independent rechecks … (e.g. … `e0541377…`)".

  The dark_factory collective-stamp precedent (`commit-planning-yaml-sidecar-comment-loss`)
  labelled its peers `duplicate` because the stamp characterised them as
  independent re-verifications of THE CANONICAL'S OWN claim. Here each
  canonical's claim is the cluster's history. Each recheck re-verifies a
  sub-claim (an edge count, a namespace count, a worktree oscillation) and
  records its own reading. In `093c7b03…` and `8f26eeac…` those readings
  differ (11 edges, then 7; "finding the prior one stale"). `093c7b03…`
  also "REVERSES the conclusion this canonical and its 5 recheck peers
  previously carried". A `duplicate` label would pair every recheck with the
  INDEX canonical as a true duplicate, and R2 has no label for "duplicates of
  each other but not of the canonical". Labelled `duplicate`, the four series
  would supply 28 `observations_and_summaries` true_dup pairs (15 + 6 + 6 +
  1), past `MIN_CATEGORY_PAIRS` = 20. **This one reading therefore decides
  whether the category can calibrate at all.**
- **A detail pointer is not a restatement.** `093c7b03…` sends its root cause
  to "full detail: peer `115bbaba…`". The text characterises that peer as the
  detail's home, not as a restatement, so it is `distinct`.
- **Live superseded peers named only in `metadata.supersedes`.** `cdbb67d3…`
  (under `f8478d71…`) and `77f2f17e…` (under `c44b097f…`) are never named in
  the canonical's text. R2 reads text, so both are `distinct`. In both cases
  the canonical's claim replaces the peer's: `f8478d71…` deletes the
  per-table floor tests that `cdbb67d3…` prescribes, and `c44b097f…`
  generalises `77f2f17e…`'s `SweepSimulator` into `CliFleetSimulator`. A
  correction is `distinct` under R2 either way.
- **Named peers absent from the topic scroll.** `7bd1ff07…` names four
  re-verification flags as peers. `84e0f7b9…`, `36f84e02…` and `54de2da7…`
  were deleted by `flag_for_stage2_gc_sweep` on 2026-10-20/21, AFTER the
  2026-10-19 soak (their tombstones say so). `555d6ff9…` answers
  `found: false` with no tombstone. `01ebe34c…` names two child records
  (`cfa3da80…`, `5b5850ac…`), which are live but carry no topic stamp. None
  of these six is a topic member, so none is emitted or tallied.
- **Canonicals edited after creation.** `093c7b03…` and `6d9474b0…` name
  peers created after their own `created_at`, because the sitting edited
  them later. Admission keys on `created_at` OR naming, so those peers are
  admitted.

### Re-extraction

This file is a **point-in-time snapshot** of a live, still-accreting store,
and the store moved between the 2026-10-19 soak and this 2026-10-21
snapshot (see the GC deletions above). It was read through the production
read path: `Mem0Backend.scroll_by_metadata`, the call
`get_memories_by_metadata(filters={'canonical': True})` and
`(filters={'topic': <slug>})` make, and `Mem0Backend.get_point_by_id`, the
call `get_memory_by_id` makes. A read-only scratch script ran them, so
`content` is the stored `metadata.data` byte for byte rather than retyped from
tool output. Each topic count was cross-checked against
`count_memories_by_metadata`. No extractor is committed: the labels are R2
readings of each canonical's prose, recorded verbatim in `provenance.ruling`,
and a script cannot re-derive them. Re-extraction is a new fixture revision.
It changes the pair counts
`test_calibrate_write_triage_projects.py::TestCommittedLiveStoreCalibration`
recomputes, so it forces a re-run of this project's calibration.

---

## `write_triage_calibration_solar_challenge_platform.jsonl`

The `solar_challenge_platform` corpus (task 7147), built by exactly the recipe
of `write_triage_calibration_solar_challenge.jsonl` above. The same Whose
labels, Provenance mapping, Admission, Labels (R2) and Re-extraction
statements apply, with this project's id substituted. It is calibrated
separately into
`calibration/write_triage_calibration_report_solar_challenge_platform.json`.

### Whose labels these are (R1)

16 of the 22 canonicals were written by `recon-stage-memory_consolidator` and
one (`323d58aa…`) by `recon-stage-task_knowledge_sync`. Five came from named
curator sittings: `curator-recon-sitting-2026-09-12`,
`curator-scp-185-rollup-split-2026-09-27`, and three
`curator-l2-watcher-2026-10-0*` sittings, which carry a Leo ruling in
`metadata.ruling` ("Leo 2026-10-05 sitting item 123=A"). No canonical here is
task-agent-authored, and no superseded id is still live.

### Labels (R2)

**Zero `duplicate` records**, for the reason given for `solar_challenge`.
Every admitted peer is `distinct`, and every category forms zero `true_dup`
pairs.

### Per-canonical accounting

| canonical | topic | `gate_id` (agent_id) | category | dup | distinct | off_category | child_record | post_sitting_accretion | superseded_deleted |
|---|---|---|---|---|---|---|---|---|---|
| `0159f20d…` | `mem0_evidentiary_anchor_deletion_pattern` | `curator-recon-sitting-2026-09-12` | observations_and_summaries | 0 | 11 | 0 | 0 | 1 | 0 |
| `69752e58…` | `task-204-esc-204-4-unblock-churn` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 4 | 0 | 0 | 1 | 3 |
| `e86d80c0…` | `task-239-esc-239-3-unblock-churn` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 3 | 0 | 2 | 0 | 1 |
| `323d58aa…` | `task-270-esc-270-3-unblock-churn` | `recon-stage-task_knowledge_sync` | observations_and_summaries | 0 | 2 | 0 | 0 | 0 | 0 |
| `9f4aa4a9…` | `task-252-esc-252-3-unblock-churn` | `recon-stage-memory_consolidator` | observations_and_summaries | 0 | 0 | 0 | 4 | 1 | 0 |
| `95cabb48…` | `task-173-liveness-investigation` | `curator-scp-185-rollup-split-2026-09-27` | observations_and_summaries | 0 | 6 | 0 | 0 | 0 | 1 |
| `f515b56b…` | `per-tick-metric-set-vs-metric-enum` | `recon-stage-memory_consolidator` | preferences_and_norms | 0 | 0 | 0 | 0 | 0 | 3 |
| `3fb8e09c…` | `settlement-max-gap-seconds-zero-energy` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 2 |
| `27b6fba2…` | `settlement-hh-bucket-start-vs-half-hour-end` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 2 |
| `26651f59…` | `billing-congruence-gate-importfrom-alias-gap` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 5 |
| `bb809ee9…` | `cross-project-actionable-disposition-convention` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 3 | 0 | 0 | 0 | 0 |
| `7027445c…` | `bash-tool-git-commit-heredoc-mangling` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 0 | 0 | 3 | 0 | 3 |
| `c05b41d4…` | `bash-tool-cat-silent-truncation-gotcha` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 1 | 0 | 0 | 5 | 5 |
| `4a0ef137…` | `register-seed-static-source-no-lookback` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 2 | 0 | 0 | 0 | 1 |
| `c91a09c3…` | `billing-statement-numeric-round-trip-carve-out` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 4 | 0 | 2 | 1 | 0 |
| `985610ee…` | `verify-suite-duration-and-timeout` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 11 | 0 | 20 | 16 | 0 |
| `e0aee2e3…` | `agent-followup-task-dependency-prose-only` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 1 | 0 | 0 | 1 | 4 |
| `17e2bb4e…` | `submit-task-metadata-files-directory-rejection` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 2 |
| `c118ef48…` | `browser-e2e-lane-playwright` | `recon-stage-memory_consolidator` | procedural_knowledge | 0 | 6 | 0 | 0 | 1 | 3 |
| `0c42ccd7…` | `admin-samples-docsgen-render` | `curator-l2-watcher-2026-10-05` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 2 |
| `1e1b0eb2…` | `frontend-npm-vitest-jsdom-pins` | `curator-l2-watcher-2026-10-06` | procedural_knowledge | 0 | 0 | 0 | 0 | 1 | 2 |
| `b270fce8…` | `frontend-component-test-harness` | `curator-l2-watcher-2026-10-06` | procedural_knowledge | 0 | 0 | 0 | 0 | 0 | 2 |

### Coverage

<!-- SOLAR_CHALLENGE_PLATFORM_COVERAGE:BEGIN -->
Snapshot taken **2026-10-21** from the live `solar_challenge_platform` store:
**22 canonicals** (`count_memories_by_metadata(filters={'canonical': True,
'category': c})` = 6 `observations_and_summaries` + 15
`procedural_knowledge` + 1 `preferences_and_norms`).

**Records emitted: 76** across **22 clusters**.

| category | `canonical` | `duplicate` | `distinct` | total |
|---|---|---|---|---|
| `observations_and_summaries` | 6 | 0 | 28 | 34 |
| `procedural_knowledge` | 15 | 0 | 26 | 41 |
| `preferences_and_norms` | 1 | 0 | 0 | 1 |
| **total** | **22** | **0** | **54** | **76** |

Accounting against the 135 live topic members (canonicals included) plus the
41 superseded ids, every one of which answers `found: false`:

| disposition | n |
|---|---|
| emitted canonical | 22 |
| emitted peer | 54 |
| excluded — `off_category` | 0 |
| excluded — `child_record` | 31 |
| excluded — `post_sitting_accretion` | 28 |
| excluded — `superseded_deleted` | 41 |
| **total** | **176** |

Pairs per category, as `partition_pairs_by_category` forms them:
`observations_and_summaries` 0 true_dup / 465 unrelated / 96 hard_negative;
`procedural_knowledge` 0 true_dup / 722 unrelated / 98 hard_negative;
`preferences_and_norms` forms no pair (one record); 1469 cross-category
pairs dropped.
<!-- SOLAR_CHALLENGE_PLATFORM_COVERAGE:END -->

### Known label ambiguities

- **Per-occurrence and per-reading INDEX peers.** None of these is a
  restatement stamp, and all of them are `distinct`:
  - `0159f20d…` rules its eight relay notes "each … the sole surviving record
    of a DISTINCT, non-overlapping occurrence range";
  - `69752e58…`, `e86d80c0…` and `323d58aa…` name each peer as one dated
    "reading". `3ca18d8e…` is "one further re-block/re-arm cycle, unchanged
    root cause";
  - `95cabb48…` names `4ef2518b…` "passes 3–7, no drift";
  - `985610ee…` names "the dated full-suite measurements";
  - `e0aee2e3…`'s `58eaad1e…` is one entry in an "Observed repeatedly" list.
- **"Independently reconfirming" is not about a peer.** In `69752e58…` and
  `9f4aa4a9…` the phrase describes the task's `metadata.dry_run_proposals`,
  not any stored peer.
- **The canonical's own count disagrees with admission.** `0159f20d…` says
  "only 8 Stage-2 relay notes survive". A ninth relay-kind member,
  `21a8e2c0…`, pre-dates the sitting and is never named, so it is admitted.
  It is `distinct` either way, covered by the sitting's "RETAIN ALL" ruling.
- **Cross-category peers form no in-cluster pairs.** They keep their own
  category: `228978c8…` (procedural_knowledge, in observations cluster
  `0159f20d…`), and `7221e605…`, `24d15d91…` (in `c91a09c3…`) and
  `78425f10…` (in `bb809ee9…`), which are observations_and_summaries in
  procedural_knowledge clusters.
- **An unnamed peer under a canonical with no peer statement.** `c05b41d4…`
  wrote neither a blanket peer statement nor an ACCRETION instruction, so
  `c684004a…`'s `ruling` quotes the canonical's opening claim, per the solar
  ruling rule above.
- **Canonicals edited after creation.** `69752e58…`, `323d58aa…`,
  `985610ee…` and `e0aee2e3…` name peers created after their own
  `created_at`. Those peers are admitted by naming.

---

## `memory_eval_topic_registry.json`

The probed-topic registry for the **E1 retrieval-health** eval
(`docs/prds/memory-eval-program.md` §5 leaf β, task 3208). Loaded by
`fused-memory/src/fused_memory/eval/topic_registry.py::load_topic_registry`,
which the probe script, the metadata census, `retro_stamp_topics.py` and
the LME harness all use; its shape is still contract-tested in
`fused-memory/tests/test_memory_eval_retrieval_probe.py`, its
`briefing_query` topics are pinned to their source in
`fused-memory/tests/test_memory_eval_briefing_topics.py`, and its re-keyed
canonicals to their frozen live records in
`fused-memory/tests/test_memory_eval_registry_live_canonicals.py`.

### Purpose

Each entry names a topic, the memory that topic's queries are *expected* to
return (its **canonical**), several query phrasings, and the substantive
claims that should come back. The probe issues every phrasing and records
what the store returned; it emits measurements only and never evaluates a
limit (D1/G6 — thresholds, grandfather sets and alarms all live in the
limits evaluator, not here).

### Record schema

Top level is `{"schema_version": 1, "_disclosures": {...}, "entries": [...]}`.
`_disclosures` is described under "What the registry does **not** cover"
below. Per entry:

| field | meaning |
|---|---|
| `topic` | Stable slug. **This is a persisted key** — the tripwire item key is `t-<topic>`, which the grandfather set stores. Renaming one silently re-releases a grandfathered item. Slugs must be unique after the `normalize_topic` fold (lowercased, `_` read as `-`), so two entries spelling one topic with `-` and `_` are a load failure. |
| `project_id` | `dark_factory` or `reify` — which corpus to probe. |
| `derived_from` | Provenance tag: `curator_gate`, `census_topic`, `topic_guard_cluster`, `briefing_query`, `hand`. Lets a later run tell which entries auto-derivation has taken over from hand-authoring. |
| `canonical.content_hash` | `content_key()` of the expected entry — sha256 of whitespace-normalised content, `hexdigest()[:16]`. The **primary** matcher. |
| `canonical.last_known_id` | Fallback matcher. Memory UUIDs rot on re-consolidation (D5), so the probe tries the hash first and discloses which matcher fired. |
| `canonical.content_prefix` | Human anchor for the report. **Never** used for matching. |
| `phrasings[]` | `{text, held_out}`. At least three per topic, at least one `held_out`. |
| `claim_queries[]` | `{query, needles}`. A claim is recalled when **all** needles appear in some returned entry — deliberately weaker than canonical identity, so a consolidation that moved a claim into a different entry does not read as knowledge loss. |
| `members[]` | Content hashes of entries the curator adjudicated as the same claim. |
| `supersedes_pairs[]` | `{superseded_hash, successor_hash}`, recorded **offline**. |
| `search_scope` | Optional `{stores, categories}` the probe forwards to `search`, for a topic whose real caller scopes its own search. Absent means unscoped (the router picks). Parsed strictly: an empty or misspelt scope is a load failure, not a silent widening. |
| `briefing_scopes[]` | `briefing_query` topics only: the pinned `BriefingScope` inputs (`task_id`, `title`, `files`) the tuned phrasings are rendered from. Read only by `test_memory_eval_briefing_topics.py`; the probe carries it in `RegistryEntry.extra`. |

Unknown keys on an entry load untouched (the loader is required-strict /
additive-tolerant), so 3201's widened derivation is an improvement rather
than a fixture rewrite.

### Why `held_out` exists

A held-out phrasing is authored **fresh** for this eval and was never used to
write, consolidate or retrieve the entry it probes. Without it, a fix that
tunes the known phrasings saturates canonical-presence and the metric stops
discriminating (the Goodhart guard, D5). Three invariants are test-enforced:
no held-out phrasing may duplicate a tuned phrasing anywhere in the registry,
none may equal a `_default_topic_guard_clusters()` phrase (those phrases were
used to *build* the entries they would retrieve), and held-out phrasings are
unique across topics.

### Why `supersedes_pairs` is recorded, not parsed

The probe never reads `metadata.supersedes`. That parser is
`normalize_supersedes()` (task 3196), leaf γ/E4's hard dependency, and a
second one here would be exactly the lockstep duplication INV-5 forbids. The
relation is therefore recorded at derivation time from committed sources, and
the runtime metric reduces to "is `index(superseded) < index(successor)` in
this one result list" — no pointer-shape knowledge at runtime at all.

### Provenance

- **20 `curator_gate`** — one per adjudicated cluster in
  `write_triage_calibration.jsonl` (17 `esc-55xx`/`56xx` gates). The
  `canonical`-labelled row is the topic canonical; `duplicate`-labelled rows
  become `members` and `supersedes_pairs`. 15 canonicals still derive from
  that fixture's verbatim `content`. The other 5 (`docs-prd-landing`,
  `harness-layout-gate-decision-rule`, `pkill-pgrep-self-match`,
  `reify-debug-mcp-tool-addition`, `tracing-interest-cache-poisoning`) were
  re-keyed by task 6094 to their live `canonical: true` record, whose content
  is frozen verbatim in `memory_eval_registry_live_canonicals.json` (below).
  Either way **every hash here is computable offline** — no Qdrant, no
  embedder, no `OPENAI_API_KEY` — so a reviewer can re-derive and audit any
  entry. `provenance.cluster_id` still names the calibration cluster, the join
  key E2 and `retro_stamp_topics.py` read, even where
  `canonical.last_known_id` has moved on.
- **4 `topic_guard_cluster`** — slugs from
  `fused_memory/config/schema.py:_default_topic_guard_clusters()`.
- **4 `census_topic`** — multi-entry topics from
  `plans/memory-metadata-census-report.json`.
- **3 `briefing_query`** — one per query spec in
  `shared/src/shared/briefing_queries.py::QUERY_SPECS`, keyed by the spec's
  own `slug` (PRD `docs/prds/memory-briefing-and-fusion.md` D9). This is the
  highest-leverage query surface in the system: these queries run against
  every dispatched task's context window. The tuned phrasings are the
  queries `queries_for()` fires for the pinned `briefing_scopes`, and the
  conventions topics carry the conventions channel's `search_scope`; both are
  **pinned by `test_memory_eval_briefing_topics.py`, not hand-maintained**,
  so a reworded template fails that test rather than silently leaving the
  probe measuring a query nobody issues. These topics key a query the
  briefing fires, not a `metadata.topic` value, so the metadata census does
  not gauge them.
- **3 `hand`** — single-entry dark_factory topics.

### Also read by E2

The E2 storage-shape bake-off (`fused-memory/scripts/bake_off_storage_shape.py`)
reads only each `curator_gate` entry's `provenance.cluster_id` → `topic`,
which lands in its arm records' metadata. Its committed fetch cache
(`e2_fetch_cache.json`) therefore pins this file through the per-shape corpus
fingerprint, not through the file's bytes; the merge lane asserts that in
`fused-memory/tests/test_bake_off_fetch_cache.py::TestMeasurementAnchor::test_the_committed_fixtures_still_materialize_the_cached_corpus`.
An E1-only edit or a canonical re-key needs no fetch-cache re-pin. An edit
that moves a fingerprint, such as renaming a `curator_gate` topic, needs a
live `--dump-fetches` re-seed. Any content edit to this file, an E1-only one
included, still moves its git-blob stamp in the read-transform selection
report (`fused-memory/scripts/read_transform_selection.py::main` stamps it),
so the report must be regenerated: see step 5 of "Re-keying a topic" below,
and the coupling rule in the module docstring of
`fused-memory/tests/test_read_transform_selection_regeneration.py`.

### What the registry does **not** cover (`_disclosures`)

The committed topics are a *selection*. `scripts/memory_eval_retrieval_probe.py
--derive-registry` emits 74 candidates from the committed offline sources,
and the census tail it never offered at all is larger still. Every one of
those narrowings is recorded in the top-level `_disclosures` block and
rendered into the run report's registry-composition section, because a
narrowing nobody can see reads downstream as "there was nothing there".

| key | meaning |
|---|---|
| `curator_gate_clusters` / `census_topics_emitted` / `topic_guard_clusters` | Candidates derivation KEPT, per source, after slug collisions were dropped. |
| `census_topics_skipped_singleton` | Census topics with `count <= 1`. A one-entry topic answers "is the canonical in the top k" by that entry's mere existence — presence, not retrieval. |
| `curator_clusters_without_canonical` | Calibration clusters carrying no `canonical`-labelled row, so no entry could be built. |
| `census_rows_malformed_value` / `census_rows_malformed_count` | Census rows whose `value` / `count` was the wrong shape. Counted **separately** from the singleton skip: a malformed row is a broken census, a singleton is a healthy one — folding them together reports a schema break as a corpus property. |
| `slug_collisions_dropped` | Candidates dropped because their slug names a topic already kept, compared with `normalize_topic` (lowercased, `_` read as `-`), so `architect_report_…` and `architect-report-…` are one topic. The richer source wins: `curator_gate` > `topic_guard_cluster` > `census_topic`. Between two census spellings, the more-used one is kept, and on a tie the lexically first, whatever order the census file lists its rows in. The three per-source counts plus this one account for every candidate derivation generated. |
| `derived_candidates_not_carried` | Candidates derivation emitted that this fixture does **not** contain. Mostly census topics whose canonical `content_hash` is unknown offline (derivation leaves it empty) and which no operator has resolved against a live read-only scroll yet. |

`--derive-registry` refuses a census whose `grand_total.topic.entries` table
is absent or not object/list-shaped, or which is not decodable JSON: it exits
2 naming the census path and prints nothing. A census file it cannot read
at all, such as a wrong path, is a run failure instead (exit 1), like any
unreadable derivation source. An EMPTY table is a healthy
census of a corpus with no topic values, and derives zero census candidates.
The two are told apart because both read zero in every census counter, as the
2026-08-31 stub `{"baseline": true}` did.

Regenerate the derivation half with `--derive-registry` and merge; the flag
prints and never overwrites, because the hand-authored held-out phrasings
are the part a machine cannot regenerate.

A `_disclosures` value that is not an integer is a **named load failure**,
not a silently dropped key — dropping it would erase the record that a
narrowing happened, which is exactly the state the block exists to prevent.

The `topic_guard_cluster`, `census_topic` and `hand` canonicals were resolved
by a **read-only Qdrant payload scroll** on 2026-07-30 (no embedder, no
writes), because unlike the curator clusters their content is not committed
anywhere in this repo. The `briefing_query` canonicals were hand-adjudicated
on 2026-09-30 by read-only searches under each topic's own `search_scope`,
chosen as the entry that SHOULD answer the query rather than whatever ranked
first. Both sets of hashes are therefore re-derivable only against a live
store; the curator-gate 20 are not. The one exception is the
`topic_guard_cluster` topic `pytest-xdist-serial-override`: task 6094
likewise re-keyed its canonical and froze the content in
`memory_eval_registry_live_canonicals.json`.

### Exclusions

- **`architect-plan-revalidation-requeue-lock`** is a
  `_default_topic_guard_clusters()` slug but is **not** a registry topic: its
  named canonicals (`6a96a020…`, `974b0adb…`) were not resolvable in the
  scroll, and inventing a hash that can never match would manufacture a
  permanent tripwire failure indistinguishable from a real retrieval defect.
  Four of the five guard slugs are covered.
- **`distinct` and `pseudo_contradiction` rows are not members.** The curator
  adjudicated them as separate claims that only *read* as contradictory;
  folding them in would poison the contamination metric with entries that
  legitimately answer a different question.
- **Two rotated curator canonicals have nothing live to re-key to:**
  `harness-layout-gate-move-gotchas` (`417d86d0…`) and
  `reify-debug-mcp-gotchas` (`c8ca5f55…`). Measured 2026-10-26: neither
  registry hash nor id occurs anywhere in `fused_reify`, and neither topic
  carries a `canonical: true` record. They stay on the census split's
  absent-with-records worklist until a canonical is stamped, then get
  re-keyed by the procedure below. The other two rotated canonicals
  (`0e954870…`, `168c3a6b…`) were re-keyed by task 6094.

### `memory_eval_registry_live_canonicals.json`

The verbatim live record each re-keyed topic's canonical keys derive from:
`{"records": [...]}`, one per topic, sorted by `topic`, each carrying
`topic`, `project_id`, `collection`, `id`, `mem0_hash`, `content` and its own
`read_at`. Each was read by a read-only Qdrant `points/scroll` filtered on
`topic = T AND canonical = true` (no embedder, no writes). `mem0_hash` is
mem0's own md5 of `content`, so a hand-edited copy fails
`fused-memory/tests/test_memory_eval_registry_live_canonicals.py`. That
module also asserts, through the probe's `canonical_hit`, that each entry
finds its record by `content_hash`, falls back to its `id`, and anchors
`content_prefix` on its opening, and that every `supersedes_pairs` successor
is its entry's canonical. In the other direction, it asserts that every
`curator_gate` canonical hash is the `content_key` of its calibration row or
of its record here. A re-key that skips step 3 below therefore fails.

Re-keying a topic:

1. Read its live `canonical: true` record read-only, as above. Exactly one
   must exist; with none or several there is nothing to adjudicate yet.
2. Adjudicate it against the topic's phrasings, held-out included.
3. Replace or add its record here, serialised with `indent=2,
   sort_keys=True, ensure_ascii=False`.
4. From it, set the entry's `canonical.content_hash`
   (`fused-memory/scripts/memory_eval_retrieval_probe.py::content_key`),
   `content_prefix` (whitespace-normalised content, first 160 characters) and
   `last_known_id`, and re-point every `supersedes_pairs[].successor_hash` at
   the new hash. Never change `provenance.cluster_id`.
5. No E2 fetch-cache re-pin is needed: the cache anchors on the corpus
   fingerprint (see "Also read by E2" above). If that anchor test fails
   anyway, the edit moved a `topic`, and the cache needs a live
   `--dump-fetches`. The registry is also a stamped fixture of the
   read-transform selection report, so AFTER the registry edit is committed,
   regenerate `plans/read-transform-selection-report.{json,md}` with
   `uv run --project fused-memory python fused-memory/scripts/read_transform_selection.py`
   and commit both files in the same change. Never hand-edit a blob;
   `fused-memory/tests/test_read_transform_selection_regeneration.py::TestEveryCommittedFixtureBlobIsWhatHeadHolds`
   enforces it.

---

## `transcript_corpus/`

A miniature **agent-transcript archive** for the retro replay-corpus
extractor (`docs/prds/memory-eval-program.md` §5 leaf θ, decision D9, task
3214). Consumed by `fused-memory/scripts/memory_eval_transcript_corpus.py`
(via `--archive-root` and `--transcript`) and asserted end-to-end in
`fused-memory/tests/test_memory_eval_transcript_corpus.py`.

Unlike the two fixtures above this one is a directory of JSONL files, not a
single file: the extractor's provenance parsing reads task/session/subagent
identity **out of the path**, so a flat fixture could not exercise it.

### Purpose

The fixture is the committed, reviewable stand-in for the live archive at
`<main-checkout>/data/orchestrator/agent-transcripts/` — untracked runtime
state that exists on one machine, cannot be committed, and grows under the
fleet. It is a hand-written miniature of the record **shapes** measured
there, deliberately **not** a pasted real transcript: a real one carries
incidental session content that would drift, bloat the diff, and make a
failure hard to read.

Its round-trip is one half of the capability manifest's
`coverage-report-discloses-failures` check
(`docs/prds/memory-eval-program.capability-manifest.yaml`); the other half is
an all-unparseable-input case, which is built in a temp dir because a
deliberately-corrupt transcript is not something to commit.

### Layout

Mirrors the two path shapes `shared/src/shared/transcript_archive.py`
writes:

```
transcript_corpus/
└── 4242/                                            # <task_id>
    └── -home-leo-src-dark-factory--worktrees-4242/  # <encoded cwd>
        ├── 11111111-…-555555555555.jsonl            # main session
        └── 11111111-…-555555555555/
            └── subagents/
                └── agent-abc123def4567890.jsonl     # subagent session
```

Task id, session id, `is_subagent` and the subagent id are all recovered
from these path components — never from the record bodies — so renaming a
directory changes what the extractor reports.

**Why plain `.jsonl` and not the live archive's `.jsonl.gz`.** The
extractor accepts both suffixes (`scan_archive` globs `*.jsonl.gz` and
`*.jsonl`; `load_transcript` / `iter_json_lines` pick the reader off the
suffix), so the committed copy is uncompressed for two reasons. First,
`.gz` is a binary blob: a fixture whose whole value is that its authored
facts are *reviewable* must be readable in a diff, and the line-by-line
table below is only auditable against a plain file. Second, the
`gz` extension is absent from the α/γ lock-charter extension allowlist
(`shared/src/shared/locking.py::FILE_EXTENSIONS`, mirrored in
`fused_memory.middleware.lock_charter_guard` and reify's
`scripts/lock-charter-guard.sh`), so committing a tracked `.gz` fails
`fused-memory/tests/test_lock_charter_guard.py
::test_every_tracked_extension_is_allowlisted` — widening that vector is a
coordinated cross-repo change (α leads, γ mirrors) that this fixture does
not need. The **gzip** read path is still covered end to end: every
archive-scan test writes real gzipped transcripts into a temp tree
(`_write_transcript`), including the corrupt-gz and partially-written
cases.

### What each line exercises

The main transcript is 9 physical lines yielding 7 records; the two missing
ones are the point:

| line | record | exercises |
|---|---|---|
| 1 | `{"type": "queue-operation", …}` | a non-message record interleaved mid-session — must be skipped, not crashed on |
| 2 | first `user` record | the briefing **Agent Identity** line, `agent_id:** ` + backticked `claude-task-4242-architect` — the only place caller identity is recoverable (see below) |
| 3 | *(blank)* | reader-level skip — **not** a parse failure |
| 4 | `{"type": "user", "message": {broken` | corrupt JSON — reader-level skip, **not** a parse failure. A fire-and-forget writer can truncate its last line; that must not lose the whole file, and must not inflate `parse_failures` (which counts unreadable **files**) |
| 5 | `assistant` + `tool_use` | an `mcp__fused-memory__search` call: `input.query` / `project_id` / `limit` |
| 6 | `user` + `tool_result` | its answer — `content` is a JSON **string** decoding to `{"results": [...]}`, two results at **distinct** `relevance_score`s so rank order is observable |
| 7 | `{"type": "queue-operation", …}` | a second interleaved skip, *between* a search and its successor |
| 8 | `assistant` + two `tool_use` | `Read` and `mcp__fused-memory__add_memory` — non-search tools that must contribute **nothing** |
| 9 | `assistant` + `tool_use` | a second search with **no** matching `tool_result` anywhere: the truncated-transcript case, which must be emitted with `result_status: "missing"` rather than dropped |

The subagent transcript is 3 records: a briefing whose agent_id
(`claude-task-4242-code-reviewer`) has a **hyphenated role**, plus one
answered search. Its records also carry `isSidechain` / `agentId` /
`gitBranch`, mirroring the live shape — the extractor ignores them and
derives `is_subagent` from the path, so the fixture keeps them available for
a future cross-check without asserting one today.

### The `caller` name collision

Every search `tool_use` block in the fixture carries its own
`"caller": {"type": "direct"}`, exactly as the live archive does. That is a
Claude Code harness field, uniform across every measured call, and it is
**not** agent identity — it is reproduced here precisely so the extractor is
tested against the collision. The corpus record's `caller` field means *who
issued the search*, recovered from the briefing text on line 2.

### Record schema

Unlike the two fixtures above, this fixture's own records are *transcripts*
(shapes tabulated under "What each line exercises"). The schema worth stating
here is the one the round-trip **produces** from them — the corpus record. The
normative definition, field by field, lives in the extractor's module
docstring (`fused-memory/scripts/memory_eval_transcript_corpus.py`, "Record
schema"); this is the reader's-digest version, kept here because the
round-trip test asserts against it.

One JSON object per line, keys sorted:

| field | meaning |
|---|---|
| `schema_version` | `SCHEMA_VERSION`, stamped per **record** (not in a header) so a consumer reading one line still knows what it holds. |
| `transcript` | Archive-**relative** posix path (in `--transcript` mode, the bare file name), so the corpus is portable across machines. |
| `task_id`, `session_id`, `is_subagent`, `subagent_id` | All derived from the archive **path** by `parse_archive_path` — never from record bodies. This is why the fixture must be a directory tree. |
| `tool_use_id` | Correlates the `tool_use` call to its later `tool_result` answer. |
| `tool_name` | The matched tool. A frozenset, widenable via `--tool-name`, because the archive spans months of tool-name history. |
| `query` | `input.query`, lifted out so it stays greppable. |
| `params` | Everything else that was passed (`project_id`, `limit`, …). |
| `caller` | `{agent_id, task_id, role}` — *who issued the search*, from the briefing's Agent Identity line. **Not** the `tool_use` block's own `caller` key (see above). Its nested `task_id` is who the agent thinks it is; the top-level `task_id` is how the archive filed it — keeping both makes a disagreement visible. |
| `result_status` | `ok` \| `error` \| `unparsed` \| `missing`. Only `ok` measures the store; the rest are gaps in the instrument, kept distinct from a genuine zero-hit search (`ok` with `result_count == 0`) so a decoding bug cannot read as a recall collapse. Line 9 of the main transcript pins `missing`. |
| `result_count` | `len(results)`. |
| `results[]` | `{rank, id, score, source_store, category, content_chars}`. `rank` is 1-based and positional — the order the agent **saw**. `content_chars` is a **length, never the text**: the corpus records what was retrieved and how well it scored, and copying result bodies would duplicate the live store into a gitignored file that stales the moment a memory is edited. Look the `id` up if you need text. |

A run writes three artifacts (named here in text because the lock-charter file
lint's extension allowlist has no `jsonl` entry, so they cannot be declared in
`metadata.files`):

```
fused-memory/data/memory-evals/transcript-corpus/corpus-<STAMP>.jsonl
fused-memory/data/memory-evals/transcript-corpus/coverage-<STAMP>.json
fused-memory/data/memory-evals/transcript-corpus/report-<STAMP>.txt
```

`fused-memory/data/` is gitignored, so no run dirties a diff — and no artifact
is committed. Declared consumers: PRD leaf η's **write-after-miss validation
set**; **operators** reading `report-<STAMP>.txt` for how much of the archive a
run covered and what it could not read; and future **E3 / E8 runners** and the
**shadow-replay harness**, which need a fixed, re-runnable set of historical
queries. Scope boundary (PRD §7): this leaf produces the corpus **only** — no
shadow-replay harness, no E3 golden query set, no E8 re-derivation audit, and
no write or mutation of the live memory corpus.

### Regenerating

The two `.jsonl` files are plain text and hand-authored (< 1 KB each) —
edit them directly, no decompress/recompress step. Keep them uncompressed:
see "Why plain `.jsonl` and not the live archive's `.jsonl.gz`" above.
Changing a query, an id, or a score will fail the round-trip test by
design — the test asserts the fixture's authored facts verbatim, which is
what makes it a fixture rather than a smoke test.

---

## `e2_arm_claims.jsonl`, `e2_query_set.jsonl`, `e2_distractor_slab.jsonl`

The three fixtures the **E2 storage-shape bake-off** (task 3199,
`scripts/bake_off_storage_shape.py`, PRD `memory-metadata-vocabulary.md`
leaf ζ / D9) is run over. They are documented together because they are
one experiment's controlled inputs and are only meaningful as a set.

E2 materialises the *same* knowledge in three storage shapes —
`status_quo` / `c_peers` / `b_grouped`, each × the 3111 topic-anchor pin
on or off — into seeded ephemeral collections, queries all of them with
one shared query set, and emits a per-arm decision table to
`plans/e2-storage-shape-bakeoff-report.{json,md}`.

All three are **frozen**: this is what makes the experiment controlled
and rerunnable (eval-design §5 E2, *"Drift: none — frozen fixture"*).
Regenerating one silently would invalidate comparison against any report
already committed.

### Blind-authoring protocol (resolves PRD §10's open question)

The eval doc names E2's own biggest weakness: *"arm quality reflects
authoring skill — the experiment is gameable by authoring one arm well
and another lazily."* PRD §10 left the mitigation open (two-agent
cross-check vs single-author-blind-to-metrics).

Resolved here as **single-author-blind-to-metrics, mechanized by commit
ordering**: `e2_arm_claims.jsonl` (`2e365d5435`) and `e2_query_set.jsonl`
(`600fd8441b`) were authored and committed as *prerequisites*, before a
single metric function existed in `scripts/bake_off_storage_shape.py` —
which at those commits was a docstring-only stub (`b1100b1856`). **Git
history is the audit trail**: it proves no metric code was in the tree
when the arms were decomposed, so the arms cannot have been tuned toward
a number. The report records these SHAs.

The anti-laziness floor is **claim-coverage parity** — every claim id
must be realizable in every arm, asserted mechanically by the bake-off.
It is deliberately **not** total-content-length parity: arm (a)'s long
originals versus arm (c)'s short peers differ *by construction*, and that
difference IS the tokens-per-query metric (D4). Asserting it away would
delete the result.

### Record schema

`e2_arm_claims.jsonl` — 176 rows, the editorial decomposition of each
cluster into short single-claim peers:

| field | meaning |
|---|---|
| `claim_id` | `<topic>-NN`, contiguous per cluster |
| `cluster_id` | the α cluster this claim was decomposed from |
| `topic` | taken **verbatim** from the E1 registry entry whose `provenance.cluster_id` matches (PRD D4: one namespace — no slug is invented here) |
| `text` | the short single-claim peer body (80–400 chars) |
| `source_memory_id` | which original α record carries this claim; always a record of its **own** cluster. This is what makes claim-coverage parity checkable for the `status_quo` arm |
| `canonical` | exactly one `true` per cluster — the short index claim |
| `b_arm_role` | `canonical`, or a `KIND_REGISTRY` member (`amendment` 122, `sighting` 34) used as the `kind` of a `b_grouped` child |
| `contested` | 18 rows, concentrated in the two `pseudo_contradiction` clusters — the data pinning PRD V2's *"a contested child is NEVER suppressed"* |

`e2_query_set.jsonl` — 236 rows:

| field | meaning |
|---|---|
| `query_id` | `<topic>-pNN` for a phrasing, `<claim_id>-q` for a claim query |
| `kind` | `topic_phrasing` (60) or `claim` (176) |
| `text` | the query as typed |
| `topic`, `cluster_id` | the target topic and its cluster |
| `expects_claim_ids` | the topic's canonical claim for a phrasing; the single targeted claim for a claim query |
| `held_out` | 20 rows — one per topic, inherited from the registry |

`e2_distractor_slab.jsonl` — 300 rows, `{distractor_id, content,
category}` only. A distractor carries **no** vocabulary metadata key
(`topic`, `canonical`, `kind`, `parent_id`, `supersedes`) — by
construction it must never be topic-anchorable, or it would stop being a
distractor.

### Derivation provenance

**Claims** — decomposed from the 20 curator-gate clusters of the
charter-locked `write_triage_calibration.jsonl`, read **read-only**
(`shared/tests/test_locking.py:122`,
`tests/test_lock_charter_guard.py:191`). Topic slugs come read-only from
`memory_eval_topic_registry.json`, whose 20 curator-gate cluster ids
overlap the α fixture 20/20. Claim counts per cluster are 4–20, scaled to
the canonical's length, not equalized — see the parity note above.

**Queries** — the 60 `topic_phrasing` rows are seeded **verbatim** from
the registry's `phrasings`, so E1 and E2 share phrasings and E2 inherits
a held-out probe per topic for free. The 176 `claim` rows are authored,
one per claim id: that per-claim coverage is what makes claim-recall@k
measure *"does the specific claim a query targets surface"* rather than
mere topic proximity.

Claim queries are authored as **questions, never as restatements of the
claim**. Copying claim text into a query would hand arm (c) a trivially
exact lexical match against its own short peers and invalidate the
comparison. Measured on the committed file: median query-vs-claim
`SequenceMatcher` ratio **0.090**, max **0.538** (the max falls on the
shortest claims, where a question unavoidably shares their small
vocabulary). Each query carries at least one discriminating specific — a
symbol, path, flag, error string or number — so it separates from its
topic siblings.

**Distractor slab** — the realistic contamination every arm's collection
is seeded with (eval-design §5 E2: *"seed each arm's collection with a
realistic slab of distractor entries — worth doing, the contamination
result today says distractors matter"*). Sampled 2026-08-01 by read-only
Qdrant payload scroll (no embedder, no writes) of the live `fused_reify`
and `fused_dark_factory` collections. Exact sampling parameters:

- categories `observations_and_summaries` and `procedural_knowledge`
  only (the former is 16k of the 24k live corpus per PRD §2);
- content length 200–4000 chars, so a distractor is realistic
  competition rather than a stub;
- survivors sorted by point id, then an **even stride** taken per
  (project, category) cell to the quota below — deterministic, not
  random, so the slab is re-derivable;
- quotas 105/105 `observations_and_summaries` and 45/45
  `procedural_knowledge` for `dark_factory`/`reify` = **300 rows**,
  drawn from a survivor pool of 14 622 (dark_factory 4 430 + 1 656,
  reify 6 633 + 1 903);
- emitted sorted by `distractor_id`.

### Exclusions

A candidate distractor was dropped if **any** of these held — the point
is that no distractor may accidentally be a right answer:

- its point id appears in the α fixture as a `memory_id` **or** a
  `cluster_id`;
- its stored `hash`, or the md5 of its content, matches an α record's
  content; or its whitespace-normalised content equals an α record's;
- its content contains any registry `claim_queries[].needles` string
  (≥5 chars) — those are the exact strings E1 probes for;
- its content contains **≥2 distinctive tokens of a single fixture
  topic**, where distinctive tokens are that topic's slug segments of ≥4
  chars minus a stoplist of generic ones (`task`, `test`, `main`,
  `gate`, `only`, …). Two topic-specific tokens co-occurring is the
  signal that a candidate is about a fixture topic rather than merely
  sharing a common word with it.

Verified on the committed file: 300/300 ids unique, zero α id or content
overlap, zero reserved vocabulary keys present.

---

## `e2_regrowth_injection.jsonl`

The fixture the E2 **+1-re-emission regrowth probe** (task 4012,
`scripts/bake_off_storage_shape.py`) injects. It is consumed **only** by
that probe — no other fixture, script, or test reads it, and the five
fixtures above are unaffected by its existence.

### Purpose

esc-3200-3 ratified Option C's *write* shape and delegated the *read*
transform to task 4004, which selected the promoting topic pin. Neither
decision answered the question the 3111 implementer is owed: what does
**one** organic re-emission of an already-canonical claim cost
retrieval under that ratified shape, and does the selected transform
absorb it? The probe answers it by materialising the `c_peers` arm
twice more — once per injection mode — with exactly one extra
near-duplicate record per topic, and reporting the per-metric delta
against the un-injected arm's own rankings.

The **+1** is the experiment. One re-emission per topic, never two: the
quantity is the independent variable, so a second injection on any topic
is a fixture defect and cross-validation rejects it.

### Record schema

20 rows — **exactly one per topic** in `e2_arm_claims.jsonl`:

| field | meaning |
|---|---|
| `injection_id` | `<topic>-regrowth-01`; unique across the file |
| `topic` | the topic slug, **verbatim** from the claims fixture (which took it verbatim from the E1 registry — one namespace, no slug invented here) |
| `cluster_id` | that topic's α cluster; must agree with the claims fixture |
| `reemits_claim_id` | the claim this row re-emits — pinned by cross-validation to be that cluster's `canonical: true` claim |
| `text` | a fresh near-duplicate body restating the canonical claim |

### Join keys

`topic` joins to `e2_arm_claims.jsonl` (and through it to
`memory_eval_topic_registry.json`); `cluster_id` joins to the α
`write_triage_calibration.jsonl` cluster; `reemits_claim_id` joins to a
`claim_id` in the claims fixture. `cross_validate_regrowth_injections`
checks all three on every probe run, before any collection is created.

`reemits_claim_id` is named in the fixture rather than derived because
the materialised record carries `claim_ids = [reemits_claim_id]`: a
near-duplicate that restates the canonical's claim genuinely *does*
realize it, and crediting it is both the truthful modelling and the
conservative one (scoring it as realizing nothing would make claim
recall able only to fall under injection, rigging the probe toward the
conclusion it exists to test). Naming the re-emitted claim in the
fixture keeps that choice auditable here rather than buried in the
materializer.

### Authoring rules

Each `text` **restates** its canonical claim in different words — the
organic re-emission pattern esc-3200-3 documents, where four
near-verbatim re-emissions of a trigger signature arrived for a claim
the canonical already documented in full. It is neither a copy of the
canonical's sentence nor a reuse of any existing `e2_arm_claims.jsonl`
body, and its length sits in the same band as the peer claims it
competes with, so the probe measures **displacement** rather than a
token-count artifact.

Measured on the committed file, following the sibling convention of
reporting ratios rather than asserting a bound on them: injected-vs-
canonical `difflib.SequenceMatcher` ratio **median 0.371, min 0.040,
max 0.779**; body length **227–382 chars** (median 294) against the
claims fixture's 139–473. Zero injected bodies are byte-identical to any
claim body. No test asserts any similarity threshold — a bound here
would be a guess dressed as a finding (gate G6).

### Blind authoring — **not** claimed

Unlike the three fixtures above, this one carries **no** blind-authoring
protection and must not be read as if it did. The E2 protocol mechanized
blindness by commit ordering — arms and queries committed while
`scripts/bake_off_storage_shape.py` was still a docstring-only stub — and
that is **unrecoverable** for this probe, because the whole metric
apparatus was already in the tree when these rows were written. The
fixture was committed on its own, ahead of any probe code, as a partial
audit trail and nothing more. The rendered report says so in its own
voice; see `REGROWTH_BLIND_AUTHORING_DISCLOSURE`.

### Exclusions

A row carries **no** `canonical`, `parent_id`, `contested` or `kind`
key, and the materializer never writes one: a second `canonical: true`
on a topic would make `build_canonical_by_topic` raise, and `contested`
has no writer in the live system, so an injection must not inherit
contested-ness from the claim it re-emits. The `topic` key is written
into record metadata only under the `stamped` mode — the `unstamped`
mode, which models reality today, carries no `topic` key at all.

---

## `curator_transcripts/`

Five **redacted structural copies** of real TaskCurator CLI transcripts:
the Exhibit A for each branch of the curator's timeout classification, and
for the rule that only a verdict the CLI ACCEPTED is ever salvaged (task
3995). Consumed by `fused-memory/tests/test_task_curator_timeout_evidence.py`,
which materializes each file at
`<curator config dir>/projects/<slug>/<session_id>.jsonl` and drives
`TaskCurator.curate` against it, and which also feeds the records straight
to `shared.cli_invoke.transcript_evidence`.

The source files live in the operator's home under random neutral-cwd slugs
and are subject to CLI retention, so a test reading them would skip on every
other machine. These copies make the classification reproducible in CI.

### Provenance

The first three sources were read on 2026-09-27. Turn counts and tool
sequences were re-measured at extraction and match the counts cited in the
task.

| fixture | source (`~/.claude/projects/…`) | session id | assistant records | tool_use sequence | evidences |
|---|---|---|---|---|---|
| `esc_curator_33_salvageable.jsonl` | `-tmp-fm-neutral-classifier-cwd-wgm-f3h8/` | `d9b60a7a-a675-40cb-964d-eb5a2e20ff1e` | 2 | `StructuredOutput` | esc-curator-33: the verdict was COMPLETED in the transcript but never reached stdout |
| `esc_curator_2_tool_wandering.jsonl` | `-tmp-fm-neutral-classifier-cwd-ds70bqzs/` | `91c4bcfd-d262-4f77-8df8-09a60321cc4c` | 6 | `ToolSearch` → `TaskGet` → `ToolSearch` | esc-curator-2: a "pure classifier" loading and running deferred tools, no verdict |
| `esc_curator_4_pre_turn_stall.jsonl` | `-tmp-fm-neutral-classifier-cwd-3zgf473k/` | `42efe70b-26b4-426b-8adc-682b8544175e` | 0 | none | esc-curator-4: the only genuine pre-turn stall of the three |

The other two are **rejected-only** transcripts: the model called
`StructuredOutput` with a dict input, the CLI answered with an `is_error`
tool_result, and no `structured_output` attachment (the CLI's acceptance
record) was ever written. Each is one of the 24 rejected-only curator
transcripts measured on 2026-09-28, when both sources were read and their
turn counts re-measured. Salvaging either would turn a rejected attempt into
a verdict.

| fixture | source (`~/.claude/projects/…`) | session id | CLI | assistant records | tool_use sequence | rejection |
|---|---|---|---|---|---|---|
| `schema_tool_denied_rejected_only.jsonl` | `-tmp-fm-neutral-classifier-cwd-5daj6zhy/` | `33f5159c-b127-43a1-87cf-a71013b1471d` | 2.1.222 | 2 | `StructuredOutput` (denied) | permission denial, "The user doesn't want to proceed with this tool use...": the shape of a `--tools ''` regression that denies the schema tool |
| `schema_rejected_only.jsonl` | `-tmp-fm-neutral-classifier-cwd-6nd89svh/` | `50df7bda-6c99-48ee-8cfa-72c524161007` | 2.1.283 | 2 | `StructuredOutput` (rejected) | schema mismatch, "Output does not match required schema: /rewritten_task: must be object,null" |

### What is preserved, and what is redacted

Preserved exactly, because classification depends on it:
- every record's `type`, in the original ORDER, including the interleaved
  `queue-operation` / `attachment` / `last-prompt` / `user` records a parser
  must skip;
- the `record['message']['content']` nesting, plus `message.role`,
  `message.model` and `message.stop_reason` on assistant records;
- every `tool_use` block's `name`, and the KEY SET of each `input`;
- `timestamp`, which carries the latency evidence (for example, the
  salvageable run's first assistant record arrived ~102s after its prompt);
- the `tool_reference` lists a `ToolSearch` returned, which show which
  deferred tools the model loaded.

Redacted to the placeholder `"redacted"`: all prose (prompts, `thinking`
text and signatures, justification strings, `ToolSearch` queries, `TaskGet`
ids, and string tool results). `tool_use` ids are renumbered
`toolu_fixture_NN`, consistently across a file, so each `tool_use` still
pairs with its `tool_result`. Every other record key (`cwd`, `uuid`,
`sessionId`, `version`, attachment bodies, …) is dropped.

The two rejected-only fixtures additionally keep each tool_result's
`is_error` flag and its text verbatim, plus the trailing
`[Request interrupted by user for tool use]` marker: these are CLI output,
not prose, and the error text is the evidence of why the call was rejected.
`action` and `priority` are enum values and are kept; `schema_rejected_only`'s
real `target_id` is replaced by the synthetic `"9001"`, and its other string
inputs (including the malformed string `rewritten_task` the schema rejected)
become `"redacted"`, so the value types the rejection depends on survive.

**One value is deliberately changed.** The real esc-curator-33 verdict was
`action: "create"` with a null `target_id`. The fixture's `StructuredOutput`
input (and the matching `structured_output` attachment's `data`) is
`action: "drop"`, `target_id: "9001"`. The curator's failure path degrades
to `create`, so a `create` verdict could not show whether it was salvaged or
defaulted, while a salvaged `drop` can only come from the transcript. A test
using it must put a pool entry with id `9001` in the pool.

### Regenerating

These are hand-checkable plain JSONL (< 4 KB each). Edit them directly. A
change to a record type, its order, a tool name or the `StructuredOutput`
key set changes what the fixture is evidence of: re-measure it against the
source, and update the table above in the same commit.

---

## `combine_audit_2951.json`

The recorded combine of a curator candidate into task 2951 while 2951 was
already `in-progress`: the incident PRD
`plans/task-amendment-delivery-prd.md` §2.5 measures and §10 row 15 replays.
Consumed by `fused-memory/tests/test_amendment_delivery_boundary.py` (task
4037, η), which seeds a target with the recorded `old` text, submits a
candidate with the recorded `new` text, and stages the same race against the
live store: the target moves to `in-progress` between the curator's snapshot
and the combine's execution.

### Record schema

One JSON object with two keys:

| key | meaning |
|---|---|
| `provenance` | where `record` was copied from, and when |
| `record` | the combine-audit line, **verbatim**: `ts`, `project_id`, `target_id`, `curator_decision_id`, `old` (`title`, `description_truncated`, `status`), `new` (`title`, `description_truncated`), `justification_truncated` |

### Provenance

`record` is line 455 of `/home/leo/src/dark-factory/data/combine_audit.jsonl`,
the only record whose `target_id` is `"2951"` (ts
`2026-07-22T16:56:08.933690+00:00`), read on 2026-12-01. Its `old.status` is
`in-progress`, while its `justification_truncated` asserts that "Task 2951 is
pending, high priority, and combine_eligible=True". That contradiction inside
one record is the evidence: the curator's snapshot said `pending`, and the
live target had moved on.

The descriptions are the audit's own truncations, not the task's full text.
A test that seeds a target from `old.description_truncated` is replaying the
recorded prefix, which is all the audit kept.

### Regenerating

Do not regenerate. The source line is an append-only audit record of one
incident. Edit nothing under `record`; a change there would make the fixture
evidence of something that did not happen.
