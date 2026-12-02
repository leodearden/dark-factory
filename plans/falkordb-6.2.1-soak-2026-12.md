# FalkorDB 6.2.1-redis soak on a private copy of production (task 12459, 2026-12-02)

## Purpose and ruling

Gate 7795 asks whether fused-memory's FalkorDB can move from 4.18.0 to a 6.x
release. Leo ruled on 2026-12-02 (esc-7795-1, "do your rec") that the gate is
re-armed for **2026-12-15T09:00Z** and is to rule on evidence from a soak of
`6.2.1-redis` on a private copy of real data. This document is that evidence.
Each number below names the raw record it comes from, under
`plans/falkordb-6.2.1-soak-2026-12/`.

The verdict criteria were fixed in the plan before any measurement was taken,
and are applied in "Verdict for gate 7795" below. This soak only recommends;
Leo rules at the gate.

## Verdict for gate 7795

**HOLD.** 6.2.1-redis fails three of the six pre-registered criteria. It
cannot boot production's AOF as it stands: the 4.18.0-written incr file stops
it with "effects buffer is version 1, this build reads 3", and it boots with
data equal to the control only after a 4.18.0 `BGREWRITEAOF` (criterion 1).
Its one-hop graphiti BFS, `edge_bfs_d1`, is 9.9x slower at p95 because 6.2's
planning drops the origin index scan, and `valid_edges_for_node` is 2.5x
slower at p95. Both ratios lie outside the round-to-round spread on both
versions, which makes both regressions under the pre-registered rule
(criterion 4). And 80 fused-memory live
tests that pass on 4.18.0 fail on it, 75 of them because it refuses
fused-memory's node FULLTEXT provisioning call, so a new or re-provisioned
graph would get no node fulltext index (criterion 6). Restarts, workload
errors and `FALKORDB_ARGS` pass, and 6.2.1 fixes the task-7548 string range
superset. It also offers no rollback, since 4.18.0 refuses its RDB, and its
entrypoint locks the host user out of the bind-mounted data dir.

### What a later upgrade would need

A re-soak becomes worthwhile once all of the following hold:

- fused-memory provisions node fulltext indexes with
  `CREATE FULLTEXT INDEX … ON (…)`, which 6.2.1 accepts;
- the BFS planning regression is fixed upstream or worked around in the
  query;
- a re-measurement brings `valid_edges_for_node`'s p95 within 1.5x of
  4.18.0's, or inside the round-to-round spread. Its 2.46x here was a
  tail-latency ratio with an unchanged p50 on a heavily loaded host (step 4),
  so the re-soak should check it on a quieter host or with more iterations.
  The same re-soak should settle `entity_by_uuid` (2.32x). That ratio lies
  inside 6.2.1's spread but outside 4.18.0's, and the criterion does not say
  which spread governs;
- the upgrade procedure includes a `BGREWRITEAOF` on 4.18.0 before the
  switch, and keeps a set-aside copy for rollback. With no downgrade path,
  rolling back means restoring that copy and losing the writes made since;
- there is a plan for data-dir ownership. 6.2.1 runs the server as uid 999
  with umask 0077, and `scripts/falkordb_aof_gate.py` and the copy tools read
  that dir as the host user.

### The pre-registered criteria, applied

| # | Criterion (plan design decision) | Result | Evidence |
|---|---|---|---|
| 1 | AOF-mode load of the copy serves PING; every graph and expected index OPERATIONAL; label/type counts equal the 4.18.0 control | **FAIL** as stated: the production AOF exits 1, twice. After a 4.18.0 `BGREWRITEAOF`, PASS (16/16 graphs equal) | step1-load-summary.json, logs-v621-aof-load.txt, v621-aof-reboot.json, census-diff.json |
| 2 | 0 EXITED, 0 STALLED over ≥30 term + ≥10 kill restarts of the #3483 shape and the real-data restarts; manifest unchanged | **PASS**: 30/30, 10/10 and 3/3 served, manifest unchanged | step2-restart-summary.json |
| 3 | Zero workload errors, sequential and concurrent | **PASS**: 0 errors in 4 rounds | workload-summary.json `error_free` |
| 4 | Read and traversal p95 ≤ 1.5x the 4.18 p95, episode_write ≤ 2x, judged against the round-to-round spread | **FAIL**, two ops outside both spreads: edge_bfs_d1 9.85x (spread 1.46 / 1.06) and valid_edges_for_node 2.46x (spread 2.00 / 1.06). Context, not the ruling: valid_edges_for_node's p50 ratio is 0.95 on a host at loadavg 150 to 300 | workload-summary.json |
| 5 | Compose `FALKORDB_ARGS` honored; fused-memory's settings, identity and index-catalog readers work unchanged | **PASS** | step6-config-and-pin.json |
| 6 | No fused-memory live test passes on 4.18.0 and fails on 6.2.1 | **FAIL**: 80 tests | suite-compat.json |

## Images tested

| Role | Reference | Local image Id | Server versions (census) |
|---|---|---|---|
| Target | `falkordb/falkordb@sha256:50f95836dbd6b6624f407ffdf1372dfc076bd0c57588a7eb3c610345a431dc0c` (OCI index of tag `6.2.1-redis`, pushed 2026-11-24); linux/amd64 manifest `sha256:0631d224f3f6fd39f528684eae67d5ccc81c9bbba083054f4ff9f095c39b6434` | `sha256:7bf6fde3f92b8914558575fad404f8acbb6ce6da5ebec54daf2b15e0334e1bc0` | Redis 8.10.2, graph module 60201 |
| Control | `falkordb/falkordb@sha256:58a95a33d591b25648bbb13268a23329aa39e70b4cbeff0752c65f8b4beba6db` (production's compose pin, FalkorDB 4.18.0) | `sha256:80c87fd15ca54e1ec532f96ffe36285efa477f4154ff3ae3793898e6a419561c` | Redis 8.6.2, graph module 41800 |

The task text names `falkordb/falkordb:v6.2.1-redis`. That tag does not exist:
`docker manifest inspect` answers "no such manifest". Only the 4.x line uses
`v` tags. `6.2.1-redis` and `latest-redis` name the index tested here.
`6.2.1`, `latest` and `latest-valkey` are the Valkey build, which cannot read
Redis 8 RDBs, so it was excluded. Everything was pulled and run by digest.
Records: images.json.

## Method and environment

- **Copy.** Production's data was copied while production served, with
  reads only: `scripts/falkordb_soak_container.py copy-out`. It took 63.7 s
  for 7,352,914,578 bytes: `dump.rdb`, plus the AOF manifest's base 20
  (2.55 GB) and incr 20 (2.07 GB). No AOF rewrite or RDB save landed during
  the copy (copy-out.json). Production's per-graph node and edge counts were
  read by hand with `GRAPH.RO_QUERY` straight after the copy
  (production-counts.json).
- **Private containers.** Every container was named `falkordb-soak-12459-*`;
  the harness refuses any other name before issuing a docker command. Each
  ran with `--restart no` and `--memory 16g`, and published only an
  ephemeral `127.0.0.1` port. Data went in by `docker cp`, so writes stayed
  in the container layer. Each ran compose's exact `REDIS_ARGS`
  (`--appendonly yes --appendfsync everysec`) and `FALKORDB_ARGS`
  (`MAX_QUEUED_QUERIES 25 TIMEOUT 30000 RESULTSET_SIZE 10000`) unless a step
  says otherwise. At most two loaded servers ran at a time, and the workload
  ran on one server at a time.
- **Host.** 32 cores, 125 GB RAM. The host was heavily shared throughout:
  the 1-minute loadavg was 115 to 300, and production's container CPU was
  1 to 24 %. Both are recorded beside every timing (step1-load-summary.json,
  workload-env-*.json).
- **Tools.**
  - `scripts/falkordb_soak_container.py`: container lifecycle, restart soak
    and read-only copy-out.
  - `fused-memory/scripts/falkordb_soak_census.py`: read-only census and
    diff.
  - `fused-memory/scripts/falkordb_soak_shapes.py`: the #3483 AOF shape and
    the task-7548 probe.
  - `fused-memory/scripts/falkordb_soak_workload.py`: the graphiti workload.
  - Each fused-memory script refuses production's endpoint before it
    connects.

## Step 1: load, census, rollback

| Boot | Data | Outcome | Time | Load avg at start |
|---|---|---|---|---|
| 4.18.0 control, AOF | production copy (base 20 + incr 20) | served | 128.3 s to PONG (base 59.1 s + incr 68.0 s) | 161 |
| 6.2.1, AOF | the same copy | **exited 1**, twice | 102.3 s / 103 s | 115 |
| 6.2.1, AOF | the control's appendonlydir after `BGREWRITEAOF` (79 s; base 21, empty incr) | served | 98.3 s (base 95.6 s) | 171 |
| 6.2.1, RDB (`--appendonly no`) | production copy `dump.rdb` | served | 102.3 s | 180 |
| 4.18.0, RDB (rollback) | `dump.rdb` written by `SAVE` on 6.2.1 | **exited 1** | 1.7 s | n/a |

Both 6.2.1 boots of the as-is AOF loaded the base RDB (about 100 s), then
stopped on the incr file (logs-v621-aof-load.txt, v621-aof-reboot.json):

> `<module> Diverged applying GRAPH.EFFECT on graph 'reify' while loading from disk: effects buffer is version 1, this build reads 3. A full resync cannot repair already-loaded state, shutting down.`

An in-place image swap on production's live AOF would therefore not come
back up. The 6.2.1 server used for the census and for steps 2 to 6
(`falkordb-soak-12459-v621`) is the one booted from the rewritten AOF. It
holds exactly the control's data.

The rollback boot failed with `Can't handle RDB format version 15` and
`Fatal error loading the DB` (logs-rollback418.txt). There is no downgrade
path once 6.2.1 has saved.

**Census.**

- **6.2.1 (rewritten AOF) against the 4.18.0 control** (census-diff.json).
  The only differences are three GRAPH.CONFIG keys new in 6.2.1. Every
  graph's label counts, type counts and index catalog are equal on all 16
  graphs.
- **Against production's hand-read counts** (census-vs-production.json).
  The node and edge totals of all 16 graphs equal production's on both
  versions.
- **Expected index set.** Every registered graph lists
  `falkor_indices.expected_index_set` in full on both versions, Entity and
  RELATES_TO `name`/`group_id` RANGE and FULLTEXT included. No index is
  unsettled and no catalog read failed. The unregistered empty graphs
  `_probe`, `default_db` and `knowlive` lack indexes identically on both.
- **RDB mode** (census-diff-rdb.json). Beyond the three config keys and the
  expected `appendonly no` shortfall, `reify` has 9 fewer Entity nodes,
  1 fewer Episodic node, 24 fewer MENTIONS edges and 20 fewer RELATES_TO
  edges. That is because `dump.rdb` predates the AOF copy by about
  2 minutes. Every other graph is equal.

## Step 2: AOF restart soak (the #3483 shape)

**The shape.** A private empty 6.2.1 container ran with
`--auto-aof-rewrite-percentage 0`, so that no rewrite could compact the shape
away (start-shape.json). It was seeded for 6 cycles (shape-seed.json):
production's own index-creation statements on graph `soak_shape_<n>`, a few
indexed Entity/RELATES_TO writes, and a `GRAPH.DELETE` of that graph on
alternate cycles. One deleted name was re-created.

- 162 statements were accepted and 18 were refused. The refused ones were
  every node FULLTEXT `createNodeIndex` call; see step 6 and suite-compat.
- The incr file then held 3 `GRAPH.DELETE` and 168 `GRAPH.EFFECT` entries.
  6.2.1 logs index creation and writes as `GRAPH.EFFECT`, not as query text.

| Run | Restarts | Deadline | Served / exited / stalled | Seconds to PONG (min / mean / max) | Manifest unchanged | "crashed by signal" lines |
|---|---|---|---|---|---|---|
| shape, SIGTERM (`docker restart -t 10`) | 30 | 120 s | 30 / 0 / 0 | 0.18 / 0.72 / 2.62 | yes | 0 |
| shape, SIGKILL (`docker kill` + start) | 10 | 120 s | 10 / 0 / 0 | 0.34 / 0.65 / 1.21 | yes | 0 |
| real data (v621) + a 2-cycle shape, SIGTERM | 3 | 295 s (3x step 1) | 3 / 0 / 0 | 73.3 / 76.8 / 79.8 | yes | 0 |

Records: restart-soak-term.json, restart-soak-kill.json,
restart-soak-real.json, shape-seed-real.json and step2-restart-summary.json.
Their "crashed by signal" counts cover each container's whole log, not only
the soak, because the harness learned to subtract pre-soak lines after these
runs. A whole-log count of 0 bounds the soak's own count at 0.

- After 40 restarts, all three surviving shape graphs still held 6 nodes and
  9 indexes.
- After the real-data restarts, the v621 census differs from its pre-soak
  census only by the throwaway `soak_shape_real_0` graph
  (census-diff-v621-after-restarts.json).

## Steps 3 and 4: graphiti workload and RELATES_TO traversal timing

**Sample.** A seeded sample (seed 12459) of 40 entities and 40 active
RELATES_TO facts on `dark_factory` was read from the 4.18.0 control before any
write (workload-sample-summary.json). The populations were 74,073 entities and
84,689 edges.

**Driver and doubles.** The workload drives production's own driver class
(`graphiti_client._MultiTenantFalkorDriver`) through `GraphitiBackend`. Search
queries embed with the sample's own vectors. The LLM and cross-encoder are
doubles that refuse every call.

**Write op.** `episode_write` is add_episode's database half: the graphiti
0.28.2 dedup searches, then `add_nodes_and_edges_bulk`. Its ids are uuid5 of
(round, iteration), so both servers receive identical writes.

**Rounds.** The rounds ran A-B-A-B (r1-v418, r1-v621, r2-v418, r2-v621), one
server at a time. Each had 200 timed iterations per read or traversal op and
50 episode_writes, then a concurrent phase: 8 workers drawing 400 seeded ops.
Records: workload-r{1,2}-v{418,621}.json, workload-env-*.json and
workload-summary.json.

**Errors: 0**, in both phases, on both versions.

Sequential phase, p50 / p95 in ms, with the ratio of the 6.2.1 mean p95 to
the 4.18 mean p95, and the round-to-round p95 spread (max/min) on each
version:

| Op | r1 4.18 | r2 4.18 | r1 6.2.1 | r2 6.2.1 | p95 ratio | p50 ratio | spread 4.18 / 6.2.1 |
|---|---|---|---|---|---|---|---|
| search_edges | 728.5 / 1066.7 | 758.8 / 1428.8 | 706.9 / 1101.7 | 724.5 / 1091.2 | 0.88 | 0.96 | 1.34 / 1.01 |
| search_nodes | 433.6 / 802.5 | 395.3 / 766.1 | 318.7 / 474.7 | 317.1 / 467.3 | 0.60 | 0.77 | 1.05 / 1.02 |
| search_centered | 796.6 / 1062.1 | 725.3 / 1228.8 | 733.2 / 1023.9 | 701.2 / 1019.3 | 0.89 | 0.94 | 1.16 / 1.00 |
| retrieve_episodes | 61.0 / 82.0 | 73.9 / 136.1 | 87.1 / 161.4 | 82.8 / 140.3 | 1.38 | 1.26 | 1.66 / 1.15 |
| entity_by_uuid | 2.4 / 14.1 | 2.5 / 9.3 | 2.3 / 41.0 | 2.3 / 13.1 | 2.32 | 0.92 | 1.52 / 3.13 |
| valid_edges_for_node | 1.9 / 17.0 | 1.7 / 8.5 | 1.9 / 30.5 | 1.5 / 32.3 | 2.46 | 0.95 | 2.00 / 1.06 |
| connected_entities | 1.3 / 5.5 | 1.5 / 6.6 | 1.5 / 4.1 | 0.8 / 4.3 | 0.70 | 0.84 | 1.21 / 1.05 |
| edges_by_node | 10.2 / 168.1 | 15.3 / 334.9 | 10.1 / 349.0 | 13.5 / 366.5 | 1.42 | 0.93 | 1.99 / 1.05 |
| **edge_bfs_d1** | 9.0 / 30.1 | 7.8 / 43.8 | 255.8 / 374.4 | 258.0 / 353.2 | **9.85** | **30.59** | 1.46 / 1.06 |
| edge_bfs_d2 | 13.0 / 48.8 | 12.5 / 23.0 | 13.2 / 45.7 | 13.2 / 56.6 | 1.42 | 1.03 | 2.12 / 1.24 |
| edge_bfs_d3 | 15.3 / 55.9 | 13.1 / 55.3 | 22.2 / 44.0 | 22.1 / 101.1 | 1.30 | 1.56 | 1.01 / 2.30 |
| episode_write | 2095.3 / 2696.1 | 2383.2 / 3337.1 | 1928.9 / 2603.7 | 1889.4 / 2432.3 | 0.83 | 0.85 | 1.24 / 1.07 |

**Concurrent phase.** Throughput was 6.07 and 5.04 ops/s on 4.18 against
5.58 and 6.11 ops/s on 6.2.1. Every op's mean-p95 ratio is at most 1.27. The
largest p50 ratios are edge_bfs_d1 at 2.40 and valid_edges_for_node at 2.00.
Per-op figures are in workload-summary.json.

**Traversal p95 ratios (6.2.1 / 4.18).**

| Op | Ratio |
|---|---|
| valid_edges_for_node | 2.46 |
| connected_entities | 0.70 |
| edges_by_node | 1.42 |
| edge_bfs_d1 | 9.85 |
| edge_bfs_d2 | 1.42 |
| edge_bfs_d3 | 1.30 |
| search_centered | 0.89 |

Criterion 4 counts a ratio outside the round-to-round spread as a
regression. Two traversal ratios lie outside both versions' spreads, so both
are regressions under that rule:

- edge_bfs_d1 at 9.85x (spreads 1.46 / 1.06);
- valid_edges_for_node at 2.46x (spreads 2.00 / 1.06). Both 6.2.1 rounds'
  p95s (30.5 and 32.3 ms) sit above both 4.18 rounds' (17.0 and 8.5 ms).

The two differ in what lies behind them, and that is context, not the
ruling. edge_bfs_d1's p50 moves with its p95 (30.59x), and its plan explains
it (below). valid_edges_for_node's p50 ratio is 0.95: its p95 is a tail
sample of a millisecond-scale op on a host at loadavg 150 to 300. Its plan
changed exactly as connected_entities' did, and connected_entities got
faster (0.70x).

The read op entity_by_uuid (2.32x) lies inside 6.2.1's spread (3.13) but
outside 4.18's (1.52). The criterion does not say which spread governs, so it
is left open for the re-soak to settle.

**Plans.** The workload issued 22 distinct Cypher statements. Every one was
EXPLAINed on every run.

- Plans were stable within each version.
- All 22 differ between versions. In 11 the differences are only in how
  the plan is printed: 6.2 no longer prints `Results`, and it adds `Filter`
  operators. Four of these 11 (connected_entities, edges_by_node,
  search_centered, valid_edges_for_node) also print their undirected
  traverse as `-` on 6.2.1, where 4.18 printed `->`. That change is shared
  by ops that got faster and ops that got slower.
- The other 11 are:
  - the fulltext procedure calls, which became `Node/Edge By Fulltext Index
    Scan`;
  - the writes, which gained `Commit` and `Include Pending`;
  - the three graphiti BFS queries.
- No traversal on 6.2.1 gained a RELATES_TO index scan, which is the #3376
  mechanism. The only RELATES_TO edge index scan is the vector search's
  `group_id` scan, and it is present on both versions.

**The edge_bfs_d1 regression** (workload-explain-edge-bfs-d1.txt):

- **Plans.** On 4.18 each `UNION` branch starts at `Node By Index Scan |
  (origin:Entity)` or `(origin:Episodic)`, then runs a
  `Conditional Traverse` over `RELATES_TO|MENTIONS`. On 6.2.1 the
  `*1..1` branches become `Conditional Traverse | (origin)->(@anon:Entity)`
  over an `Argument`, with no origin index scan.
- **Server time.** For 10 origins, server-side execution time is a flat
  230 to 261 ms on 6.2.1, against 6 to 51 ms on 4.18.
- **Results.** The results are identical for every origin
  (workload-edge-bfs-d1-parity.txt).
- **d2 and d3.** These keep their origin index scans.
- **The plan gate.** fused-memory's own discriminating plan gate,
  `test_issued_cypher_plans_without_a_per_row_scan` in
  `test_falkor_edge_search_integration.py`, fails on 6.2.1 for the edge-BFS
  leg and both node-BFS legs (suite-compat.json, cause
  `bfs_plan_per_row_scan`).

## Step 5: task 7548 string RANGE-index superset

The 33-edge throwaway window graph carries production's 26 RANGE indexes. Its
seed is the same as `fused-memory/tests/test_falkor_string_upper_bounds.py`'s.
The window is 2026-10-01..10 (string-range-v{418,621}.json). The rows are
re-run with an index-settle barrier and give identical results
(string-range-v{418,621}-settled.json).

| Read | 4.18.0 | 6.2.1-redis |
|---|---|---|
| throwaway graph, raw `valid_at <= $end` | **19** (truth 9; superset) | **9** (= truth) |
| throwaway graph, exact (`+ ''` workaround) | 9 | 9 |
| raw plan | `Edge By Index Scan` | `Filter` over `Edge By Index Scan` |
| `dark_factory` RELATES_TO window, raw / exact | 22,901 / 10,929 | 10,929 / 10,929 |
| `dark_factory` Entity `uuid < '80000000'`, raw / exact | 42,080 / 37,421 | 37,421 / 37,421 |

6.2.1 returns exact rows for the raw range read while still serving it from
the index, so "exact" is not an unindexed fallback.

`test_falkor_string_upper_bounds.py -m integration` passes 7/7 on both
versions (string-bounds-pins.json), so the `+ ''` workaround stays exact on
6.2.1. Retiring it is task 7548's decision. Production still runs 4.18.0,
where the superset remains.

## Step 6: FALKORDB_ARGS and the digest pin

Records: step6-config-and-pin.json, timeout-probe.txt, bindmount-perms.json,
fulltext-syntax-probe.json and suite-compat.json.

**The image.**

- `FALKORDB_ARGS` defaults are identical on both images
  (`MAX_QUEUED_QUERIES 25 TIMEOUT 1000 RESULTSET_SIZE 10000`). Compose's
  value therefore still restates the image defaults and raises only
  `TIMEOUT`.
- `run.sh` still runs
  `redis-server ${REDIS_ARGS} … --dir /var/lib/falkordb/data --loadmodule … ${FALKORDB_ARGS}`.
- `redis-cli` (8.10.2) exists, so compose's healthcheck works.
- Both images also start the FalkorDB browser in the container. Compose
  publishes only 6379.

**GRAPH.CONFIG.**

- Three keys are added: `EFFECTS_COMPRESSION=0`, `INDEX_WORKER_THREADS=0`
  and `WRITE_LOCK_POLL_INTERVAL=5`. None is removed or renamed.
- Compose's three args are accepted and echoed in `MODULE LIST`.
- `TIMEOUT_DEFAULT` and `TIMEOUT_MAX` stay 0.

**Legacy `TIMEOUT` still bounds reads only.** Under `TIMEOUT 1`, a
300,000-node `CREATE` completed on both versions (314.7 ms on 4.18, 647.8 ms
on 6.2.1), and a cartesian read timed out on both.

**fused-memory's readers.** `read_falkor_server_settings` gives `ok`, with no
shortfalls or read errors, on both. The identity and `CALL db.indexes()`
catalog reads parse unchanged.

**Digest pin.**

- `docker pull falkordb/falkordb@sha256:50f95836…` resolves, and the
  image's RepoDigests carry the index digest. The amd64 digest is not a
  local reference.
- Compose would pin `image: falkordb/falkordb@sha256:50f95836dbd6b6624f407ffdf1372dfc076bd0c57588a7eb3c610345a431dc0c`.
- `fused-memory/tests/test_docker_compose_config.py` checks the form with
  `falkordb/falkordb@sha256:<64 hex>`. It requires the `falkordb-scratch`
  image to equal production's, so an upgrade edits both image lines plus
  the comment above them. Its `FALKORDB_ARGS`, `REDIS_ARGS`, data-dir and
  healthcheck pins all still hold for the 6.2.1 image.
- Compose was not edited.

**New in 6.2.1: data-dir ownership** (bindmount-perms.json). The entrypoint
chowns the data dir to uid 999 when the dir holds only `*.rdb`,
`nodes*.conf` and `appendonlydir`. It sets umask 0077 and drops to uid 999.
On a host bind mount like production's `fused-memory/data/falkordb`:

- the host user can no longer list `appendonlydir` or read `dump.rdb` or the
  manifest;
- `SKIP_DROP_PRIVS=1` keeps root, but the files are still `0600 root`.

`scripts/falkordb_aof_gate.py::_manifest_bytes_on_host`,
`scripts/falkordb_export_copy.py` and this soak's `copy-out` all read that
dir as the invoking user.

**The live suite** (suite-compat.json). All 40 fused-memory modules that
import `_fm_falkor_live` ran with integration tests included, `-n 4`, against
fresh empty private servers:

| Server | Passed | Failed | Errors | Wall |
|---|---|---|---|---|
| 4.18.0 | 1444 | 9 | 0 | 274 s |
| 6.2.1-redis | 1364 | 66 | 23 | 190 s |

Nine fail identically on both. Seven are environment-bound: the
`test_lane_dependency_probe` tests fail because the agent sandbox cannot
write `~/.mem0`.

The other two are not an environment property. The 2
`test_falkor_index_barrier_guard` cases failed on this task's own defect: the
string-range probe read its RANGE indexes without waiting for them to
settle. That was fixed in the commit "fix(12459): the string-range probe
settles its indexes before it reads".

80 tests pass on 4.18.0 and not on 6.2.1:

| Cause | Tests | What happens on 6.2.1 |
|---|---|---|
| `node_fulltext_procedure_refused` | 75 | See the paragraph below this table. |
| `bfs_plan_per_row_scan` | 3 | The BFS legs plan an index scan below `Apply`/`Union`; see steps 3 and 4. |
| `drop_rebuild_phantom_absent` | 1 | A pin of a 4.18 behaviour: the transient rebuild row after `DROP VECTOR INDEX` no longer appears. The task-4748 barriers become unnecessary, and the pin would need updating. |
| `index_statistics_unchanged_by_write` | 1 | The test's precondition, that a write moves a `CALL db.indexes()` statistic, does not hold on 6.2.1. |

`node_fulltext_procedure_refused`: `CALL db.idx.fulltext.createNodeIndex({label,
stopwords}, field, …)` (from `falkor_indices.plan_index_statements`) fails
with "Received N arguments … expected at most 1". Every provisioning,
expected-set, fulltext-parser, seed-reference and arm_harness test then fails
downstream. `CREATE FULLTEXT INDEX FOR (n:L) ON (n.a, n.b)` is accepted,
including `OPTIONS {stopwords: […]}`; whether the stopword list is applied
was not verified. Fulltext indexes built by 4.18.0 survive the load and serve
on 6.2.1.

## Risk table

| Risk (esc-7795-1 triage) | Measurement | Finding |
|---|---|---|
| #3483: AOF holding index creation plus `GRAPH.DELETE` crashes or stalls on restart (fixed in 6.2.0, PR #3511) | Step 2 | Not reproduced: 43/43 restarts served, 0 stalls, manifest unchanged |
| RediSearch#29 (fixed with #3483 via PR #3511) | Step 2's restart soak covers the shared shape | Not separately measurable here; no failure seen |
| #3484 (an old blocker, fixed in 6.0.4) | Step 1 loads | The RDB and rewritten-AOF loads serve with equal data. The as-is AOF load fails on a different, new cause: the `GRAPH.EFFECT` buffer version |
| 6.2.0 MATCH-clause planning change | Steps 3 and 4 plans | Plans changed for all 22 statements, 11 beyond cosmetics. edge_bfs_d1 lost its origin index scan, a 9.9x p95 regression, and fused-memory's BFS plan gate fails. Results are identical |
| #3376: a relationship-property range index slows traversals | Steps 3 and 4 traversal plans and timings | Mechanism not seen: no RELATES_TO index scan inside a traversal on 6.2.1. Traversal ratios are in steps 3 and 4 |
| #4088: slower writes | episode_write; step 6 timeout probe | episode_write p95 ratio 0.83 (sequential), 0.95 (concurrent). One bulk 300,000-node `CREATE` took 2.06x as long (647.8 against 314.7 ms, n = 1) |
| #4066 / #4059: RediSearch thread-safety | Concurrent phase: 8 workers, 2 x 400 ops including fulltext queries | 0 errors, no crash. Absence over 800 ops is weak evidence |
| #4118 / #4119: no rollback | Step 1 rollback boot | Confirmed: 4.18.0 exits on 6.2.1's RDB ("Can't handle RDB format version 15") |

## Caveats

- LLM time is excluded from write latency by design. It is the same on both
  versions, seconds long and nondeterministic.
- The host was shared and heavily loaded (loadavg 115 to 300 on 32 cores).
  Ratios are therefore judged against the A-B-A-B spread, and tail
  percentiles of millisecond-scale ops are noisy.
- The #3483 AOF shape is synthetic. It is built from production's own index
  statements, but it is not production's history.
- The 6.2.1 server for steps 2 to 6 was booted from the control's rewritten
  AOF, because production's AOF does not boot on 6.2.1 (step 1).
- The live suite ran without API keys, inside the agent sandbox, against
  empty servers. Failures identical on both servers are not counted as
  findings.
- Production's counts drift by design. The exact equality baseline is the
  4.18.0 control loaded from the same copy.

## Reproduction

The tools are committed. `<v418>` and `<v621>` stand for the ephemeral ports
that `start` reports. Run from the repo root, with
`CONFIG_PATH=fused-memory/config/config.yaml` for the fused-memory scripts.

```
python3 scripts/falkordb_soak_container.py copy-out --source-container docker-falkordb-1 --dest /tmp/falkordb-soak-12459/copy --out copy-out.json
python3 scripts/falkordb_soak_container.py start --name falkordb-soak-12459-v418 --image falkordb/falkordb@sha256:58a95a33d591b25648bbb13268a23329aa39e70b4cbeff0752c65f8b4beba6db --data /tmp/falkordb-soak-12459/copy --redis-args '--appendonly yes --appendfsync everysec' --falkordb-args 'MAX_QUEUED_QUERIES 25 TIMEOUT 30000 RESULTSET_SIZE 10000' --deadline-secs 3600 --out start-v418.json
python3 scripts/falkordb_soak_container.py start --name falkordb-soak-12459-v621 --image falkordb/falkordb@sha256:50f95836dbd6b6624f407ffdf1372dfc076bd0c57588a7eb3c610345a431dc0c --data /tmp/falkordb-soak-12459/copy --redis-args '--appendonly yes --appendfsync everysec' --falkordb-args 'MAX_QUEUED_QUERIES 25 TIMEOUT 30000 RESULTSET_SIZE 10000' --deadline-secs 3600 --out start-v621.json
.venv/bin/python fused-memory/scripts/falkordb_soak_census.py read --host 127.0.0.1 --port <port> --out census.json
.venv/bin/python fused-memory/scripts/falkordb_soak_census.py diff census-v418.json census-v621.json --out census-diff.json
.venv/bin/python fused-memory/scripts/falkordb_soak_shapes.py seed-aof-shape --host 127.0.0.1 --port <port> --cycles 6 --out shape-seed.json
python3 scripts/falkordb_soak_container.py restart-soak --name falkordb-soak-12459-shape --restarts 30 --stop-mode term --deadline-secs 120 --out restart-soak-term.json
python3 scripts/falkordb_soak_container.py restart-soak --name falkordb-soak-12459-shape --restarts 10 --stop-mode kill --deadline-secs 120 --out restart-soak-kill.json
.venv/bin/python fused-memory/scripts/falkordb_soak_workload.py sample --host 127.0.0.1 --port <v418> --graph dark_factory --seed 12459 --size 40 --out workload-sample.json
.venv/bin/python fused-memory/scripts/falkordb_soak_workload.py run --host 127.0.0.1 --port <port> --graph dark_factory --sample workload-sample.json --round <1|2> --label <label> --read-iterations 200 --write-iterations 50 --concurrency 8 --concurrent-ops 400 --out workload-<label>.json
.venv/bin/python fused-memory/scripts/falkordb_soak_shapes.py string-range --host 127.0.0.1 --port <port> --real-graph dark_factory --out string-range.json
FALKOR_HOST=127.0.0.1 FALKOR_PORT=<port> uv run --project fused-memory pytest <the 40 modules in suite-compat.json> -n 4 -m 'integration or not integration' -p no:cacheprovider --junitxml=junit.xml
python3 scripts/falkordb_soak_container.py remove --name <falkordb-soak-12459-*>
```

The per-round wrapper that recorded loadavg and production CPU (via
`docker stats --no-stream`, a read), and the tabulation behind
workload-summary.json and suite-compat.json, were ad hoc shell and Python
under `/tmp`. Their outputs are the committed JSON, and each figure can be
recomputed from the per-run records.

## Production untouched

`safety-before.json` (13:59Z) and `safety-after.json` (16:11Z) carry the same
values:

- **Production** (`docker-falkordb-1`): StartedAt
  `2026-11-23T09:14:31.351685059Z`, image `sha256:80c87fd1…`, run_id
  `f845e3daa2ad01ad7c48460603d5ab7e7bb8b258`, Redis 8.6.2, and the same
  `MODULE LIST`. Uptime advanced by 7,924 s, so there was no restart.
- **Scratch** (`docker-falkordb-scratch-1`): StartedAt
  `2026-11-23T09:14:31.35415879Z`, the same image.

Production was touched only by `docker inspect`, by `redis-cli` reads
(`INFO`, `CONFIG GET`, `MODULE LIST`, `GRAPH.LIST`, `GRAPH.RO_QUERY`), by
`docker stats`, and by the read-only filesystem copy-out. The scratch
instance was not touched.

At the end of the task, `docker ps -a --filter name=falkordb-soak-12459`
listed nothing, and `/tmp/falkordb-soak-12459` was deleted.
