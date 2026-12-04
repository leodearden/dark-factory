# Dangling episode references in live edges: census, cause, policy

**Task 4876 (coalescing #4779) · swept 2026-12-03T09:28Z · read-only**

One question: which live `RELATES_TO` edges cite, in `r.episodes`, an
`Episodic` uuid that no longer exists in their own graph?

- Tool: `fused-memory/scripts/audit_dangling_episode_refs.py`, committed and
  read-only by construction (`GRAPH.RO_QUERY` only; no mutation path, pinned by
  `fused-memory/tests/test_audit_dangling_episode_refs.py::TestReadOnlyByConstruction`).
- Run: `report.json` (the script's stdout, byte for byte) and
  `provenance.json` (argv, timings, read populations) beside this file.
- Read discipline: per graph, every live edge, then every Episodic uuid, each
  as a census-proven paged read. The set difference is taken in Python, and
  each candidate is confirmed by one `{uuid: $uuid}` point lookup. All 26
  reads were complete, and no candidate raced the confirm.
- Graphs: the 13 project graphs in `GRAPH.LIST`. Excluded:
  `evalmem_lme_ref_incumbent_a` (evaluation), `_probe` and `default_db`.

Each dangling uuid is classified as one of:

- **`absent`**: no swept graph holds an Episodic node with that uuid.
- **`relocated`**: another swept graph holds it.

An edge is **fully dangling** when none of the episodes it cites survives in
its own graph, and **partially dangling** otherwise.

## 1. The numbers

| graph | live edges | episodes | cited uuids | dangling | absent | relocated | edges fully / partially dangling |
|---|---:|---:|---:|---:|---:|---:|---:|
| dark_factory | 69 703 | 16 128 | 15 070 | 72 | 5 | 67 | 228 / 3 |
| reify | 48 102 | 11 456 | 10 489 | 104 | 10 | 94 | 443 / 0 |
| know_live | 1 668 | 668 | 499 | 45 | 5 | 40 | 174 / 2 |
| autopilot_video | 743 | 351 | 263 | 24 | 8 | 16 | 57 / 5 |
| solar_challenge | 22 844 | 10 421 | 7 087 | 4 | 0 | 4 | 9 / 0 |
| solar_challenge_platform | 26 387 | 6 439 | 6 089 | 3 | 0 | 3 | 11 / 0 |
| pump_web_ui | 1 945 | 330 | 327 | 2 | 2 | 0 | 4 / 0 |
| scoping_intake | 15 527 | 4 341 | 3 981 | 0 | 0 | 0 | 0 / 0 |
| stream_touch | 12 111 | 2 539 | 2 421 | 0 | 0 | 0 | 0 / 0 |
| market_predictor | 20 | 3 | 3 | 0 | 0 | 0 | 0 / 0 |
| mission_control, autotrade, knowlive | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 |
| **total** | **199 050** | **52 676** | **46 229** | **254** | **30** | **224** | **926 / 10** |

- **Edges with no provenance** (null or empty `r.episodes`): 0 in every graph.
- **Rates.** 254 of 46 229 distinct cited uuids are dangling (0.55%):
  dark_factory 0.48%, reify 0.99%. 936 of 199 050 live edges cite at least one
  of them (0.47%).
- **Relocated is the dominant class.** It holds 224 of the 254 uuids (88%) and
  865 of the 937 edge citations. The moves are mostly between dark_factory and
  reify (56 uuids one way, 52 the other) and between know_live and reify (32
  and 29).
- **Truly un-adjudicable from the graph.** A relocated episode's text can still
  be read from the graph that holds it. So the edges that cannot be adjudicated
  anywhere are the fully dangling ones whose missing uuids are all `absent`:
  **62 edges**. reify has 30, dark_factory 12, autopilot_video 9, know_live 7
  and pump_web_ui 4. Another 9 edges cite only absent uuids but keep a
  surviving episode.

## 2. Against what was known before

- **#4779 (2026-08-27)** knew 7 dangling uuids, found incidentally among the
  episodes cited by the wrong-binding findings. The corpus-wide census finds
  254.
- **The 2026-09-17 planning run** of this task saw 73 dangling in dark_factory
  and 108 in reify, against 2 971 and 4 141 cited. That probe's population was
  never recorded, and it predates the committed tool.
  - Its numerators are close to today's: 72 and 104.
  - Its denominators are about a fifth of today's: 15 070 and 10 489.
  - So its ~2.5% rate is not comparable with the 0.48% and 0.99% above. Only
    the dangling counts agree.

## 3. The seven original specimens, re-checked by name

All seven still dangle in their own graph. None of them is deleted: each
exists as an Episodic node in another project's graph.

| graph | uuid | location | found in | live edges citing it |
|---|---|---|---|---:|
| dark_factory | `64315ec6-cdb6-4b45-bedd-25104fb24634` | relocated | autopilot_video | 5 |
| reify | `6ee043e1-862d-429a-b7f6-f4b29f94157a` | relocated | dark_factory | 1 |
| reify | `4b64388f-964b-4e3c-9c15-5e6407fb1aea` | relocated | dark_factory | 4 |
| reify | `71dcbcde-343c-4984-b934-172350d7714e` | relocated | dark_factory | 3 |
| reify | `9ee72340-c610-4e72-a9ce-320bc06dab60` | relocated | dark_factory | 1 |
| reify | `5735728d-e633-4951-b570-6393711df0aa` | relocated | know_live | 6 |
| reify | `15a1b133-e81c-497d-9e99-6a3320ebb51e` | relocated | dark_factory | 5 |

The wrong-binding investigation called these edges "permanently
un-adjudicable from the graph alone". That holds only for the graph the edge
lives in: the source text of all seven is readable in the graph named above.

## 4. Cause

**`absent`: deleting an episode never touches its edges.**
`fused-memory/src/fused_memory/backends/graphiti_client.py::GraphitiBackend.remove_episode`
calls graphiti's `EpisodicNode.delete`. On FalkorDB that is a `DETACH DELETE`
of the Episodic node alone, which removes its MENTIONS links and nothing else.
Every `RELATES_TO` edge extracted from the episode keeps the uuid in
`r.episodes`. Until task 4876,
`fused-memory/src/fused_memory/services/memory_service.py::MemoryService.delete_episode`
accepted `cascade=True` by default, journaled it, and echoed it back as if it
had been honoured, while never acting on it. It now reports
`cascade_requested` and `cascade_applied: false`.

One absent uuid is attributed by record. reify
`fd103f5f-bdb9-41cc-86c3-b0e5744244ea` (8 live edges) was removed on
2026-07-27 under curator gate esc-5603-1, through
`delete_episode(..., cascade=False)`. The edges it left were kept on purpose:
the record says they are true, and they "MUST NOT BE 'REPAIRED' BY DELETION".
The other 29 absent uuids are not attributed. Matching them against
`delete_episode` rows in the live write journal was optional, and was not done
because that database holds tens of millions of rows. *Hypothesis:* most of
them are `delete_episode` calls too, the only path in fused-memory that
removes an Episodic node without moving it.

**`relocated`: an episode moved to another graph, and some of its edges did
not.** `fused-memory/src/fused_memory/maintenance/cross_graph_move.py::delete_source_episode`
is Phase C of the episode relocation (task 2502). It `DETACH DELETE`s the
Episodic node from the source graph after recreating it in the target. A
graphiti episode uuid is a fresh uuid4, so the same uuid in two graphs means
it was copied or moved. *Hypothesis:* the edges still in the source graph are
ones the cross-graph-leak migration did not carry with the episode. For
example, an edge whose endpoints stayed in the source graph, or one also cited
by an episode that stayed. The census does not settle which edges are
correctly where they are, and which are stranded leak residue.

## 5. Reader warning

An Episodic lookup by uuid that returns nothing means the episode is ABSENT
from that graph, not that the query was malformed. Before concluding it was
deleted, look it up in the other project graphs: 88% of dangling uuids are
there.

## 6. Policy — proposed, NOT applied

Each option is scoped by what it can reach. Options (a) and (b) act at delete
time, so they address only the `absent` class: 30 uuids, of which 62 edges are
fully dangling. Neither reaches the `relocated` class (863 fully dangling
edges), which no `delete_episode` produced.

**(a) Cascade on delete, with upstream graphiti semantics.** Delete the edges
whose first episode is the deleted one, and the entities only it mentions.
- Affects every future delete. Had it been in force, it would have deleted
  at most 72 edges: the absent class's 62 fully dangling edges, plus the 10
  others that cite an absent uuid (9 partially dangling, and 1 fully dangling
  edge that also cites a relocated uuid). Each one goes only if the deleted
  episode was its first. Upstream deletes such an edge even when a later
  episode survives. report.json sorts `missing` and `surviving`, so it cannot
  tell which episode came first.
- Cost: it destroys knowledge that is valid. esc-5603-1 deliberately kept the
  true edges of `fd103f5f`, and redaction exists because deleting
  `d12b0eb4` would have destroyed valid collateral. It is also irreversible.

**(b) On delete, prune the uuid from surviving edges' `r.episodes`, and
invalidate edges left with no provenance.**
- Affects the same 62 edges by invalidation (lossless and reversible). It also
  rewrites the provenance list of the 9 edges that keep a surviving episode.
- Cost: pruning erases the evidence that an edge came from a deleted episode,
  which is exactly what this census reads. Invalidation would also retire the
  true edges esc-5603-1 chose to keep.

**(c) Tolerate and document.** Keep deletion as it is, now honestly reported
(`cascade_applied: false`). Keep this reader warning, and re-run this census
to measure accrual.
- Affects nothing.
- Cost: the 62 edges stay un-adjudicable, and each future delete adds its
  episode's edges to them.

**Recommendation: (c) for the delete path, plus a separate investigation of the
`relocated` class.**
- The delete-path population is small: 62 edges across 13 graphs, 0.03% of
  live edges.
- Both alternatives would act against a recorded human ruling that kept true
  edges whose source was deleted.
- The 88% majority is not produced by delete at all. It needs a cross-graph
  answer (re-home or invalidate the stranded edges), which none of (a)-(c)
  provides.

## 7. What this run did not do

This sweep invalidated nothing, reassigned nothing and deleted nothing. No
option above is applied. The cascade policy awaits human ratification, filed
as described in the next section.

## 8. Ratification

Filed for human ratification as `submit_task` ticket
`tkt_0RXPTBAM0YEV6DB8AQ6D21B6CP` (`execution_class: decision`, so it reaches a
human at dispatch). The `relocated` investigation is filed separately as
ticket `tkt_0RXPTBFYQYR0CDX7JM038YKFV1`.
