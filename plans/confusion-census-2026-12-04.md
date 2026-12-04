# confusion census 2026-12-04

Project: dark_factory

## Method

```yaml
run_id: census-dark_factory-20261204
as_of_sha: d7fc1fc85d042413a3f7dcc54d37498f5ffb4616
since: 3200ad0ea5efa1dc2b84c786a4224496971a7001
evidence:
  window:
  - '2026-11-04T00:00:00+00:00'
  - '2026-12-04T00:00:00+00:00'
  sessions_enumerated: 24770
  skipped_coded: 1042
  skipped_zero_signal: 17522
  mined: 80
  ledger_rows: 1143
verification:
  confirmed: 6
  weakened: 0
  refuted: 9
  unverified: 0
cost:
  miner_calls: 80
  verify_calls: 18
  synthesis_calls: 1
  probe_calls: 3
  embedding_calls: 1
  wall_clock_secs: 1399.718
inputs_consumed:
- review-dark_factory-20261009
- hotspot-survey-dark_factory-20261009
- review-all-dark_factory-20261008
extra:
  inputs_consumed_note: null
  screened:
    title: 0
    session: 0
    key: 1
    cross_instrument: 0
  attached: 0
  adjudicated: 10
  ledger_created_this_run: false
  ledger_state: ok
  ledger_pruned: 169
  ledger_error: null
  verify_normalisations:
    anchor_rewritten: 0
    anchor_from_remediation: 0
    anchor_from_title: 0
    tag_dropped: 0
    severity_missing: 0
    severity_substituted: 0
    severity_reason_missing: 0
    route_defaulted: 0
    remediation_rejected: 0
    reason_missing: 0
  reverify:
    due: 3
    offered: 3
    gone: 1
    present: 2
    inconclusive: 0
    deferred: 0
  slug_rejections:
    count: 0
    values: []
    values_omitted: 0
```

## Saturation

- batches: 4
- stop reason: saturated
- operator batch cap: 50 batch(es) (not reached -- mining stopped by: saturated)
  - batch 0: dup_rate=0.95 (total=20, succeeded=20, failed=0, saturated=True)
  - batch 1: dup_rate=0.80 (total=20, succeeded=20, failed=0, saturated=False)
  - batch 2: dup_rate=1.00 (total=20, succeeded=20, failed=0, saturated=True)
  - batch 3: dup_rate=1.00 (total=20, succeeded=20, failed=0, saturated=True)

## Screened

- per rule: title 0, session 0, key 1, cross_instrument 0
- inputs consumed: review-dark_factory-20261009, hotspot-survey-dark_factory-20261009, review-all-dark_factory-20261008
- attached by key: "Guard trips in watcher session carry no block reason, leaving the agent unable to tell why a call was refused" (cand-20261129-2) → entry-cand-20261203-1 under fk-8b6a0dabc09c

## Adjudication

- model text-embedding-3-small; attach at cosine >= 0.9, cluster at >= 0.85; at most 10 queue cluster(s) per run
- embeddings: 1 request(s), 18 embedded, 1100 cached, 15 pruned
- queue depth: 1006 pending candidate(s) in 1006 cluster(s)
- processed this run: 10 cluster(s), 10 candidate(s)
- verified: "Guard trips surface as bare 'blocked:' lines with no stated reason, so the agent cannot tell why a call was refused" (cand-20261203-1) for 1 candidate(s) across 1 session(s)
- rejected: "Watcher appends an escalation id to the re-arm exclude file to suppress it, a silent suppression path with no documented guard" (cand-20261202-4) for 1 candidate(s) across 1 session(s)
- verified: "Orchestrated architect calls fused-memory search without its required project_id, failing schema validation" (cand-20261202-3) for 1 candidate(s) across 1 session(s)
- verified: "Merge-lane base choice races chain construction: tasks re-anchored onto a predecessor's bare commit before its successor chain is visible" (cand-20261202-2) for 1 candidate(s) across 1 session(s)
- rejected: "Watcher works around a sleep-chain Bash guard by re-issuing a shorter sleep instead of using the directed wait primitive" (cand-20261202-1) for 1 candidate(s) across 1 session(s)
- verified: "Test helper docstring asserts a routing rule the upstream library does not follow, and the helper accepts any prompt name without validation" (cand-20261130-3) for 1 candidate(s) across 1 session(s)
- rejected: "Digest 'User Turns' section ingests assistant-authored citation quotes as user turns" (cand-20261130-2) for 1 candidate(s) across 1 session(s)
- rejected: "Unbounded background-output wait loop in Bash is killed with exit 137 and gives no deadline or partial-output signal" (cand-20261130-1) for 1 candidate(s) across 1 session(s)
- rejected: "Background-wait tool rejects a task ID the agent holds, and the agent then parses the raw task output file as JSON" (cand-20261129-3) for 1 candidate(s) across 1 session(s)
- verified: "Guard trips in watcher session carry no block reason, leaving the agent unable to tell why a call was refused" (cand-20261129-2) for 1 candidate(s) across 1 session(s)

## Verification

- handed all 5 novel cluster(s) to the verifier; operator verify cap: 150 (not reached).

## Origin x Manifestation Matrix

| origin \ manifested | architect | review | merge | recon | ops | unknown |
| --- | --- | --- | --- | --- | --- | --- |
| architect | 1 | 0 | 0 | 0 | 0 | 0 |
| merge | 0 | 0 | 1 | 0 | 0 | 0 |
| recon | 0 | 0 | 0 | 1 | 0 | 0 |
| unknown | 0 | 1 | 0 | 0 | 1 | 1 |

## Synthesis

- applied: 1 phase refinement(s) to 1 cluster(s) and 1 new entr(ies); 0 correction(s) applied, 0 skipped
- standing, no new evidence: 88
- invariant violations this run: none
- unkeyed entries re-observed: 7

### New

- fk-d3c1fe2ee2c0 "Landed-outbox entries carry non-integer task ids such as 'main-sweep-<hash>', but ad-hoc forensic probes cast ids to int": The outbox keys and `LandedRow.task_id` are typed `str`, and `orchestrator/src/orchestrator/harness.py` journals synthetic `main-sweep-<sha12>` ids alongside digit-string task ids. The module and `LandedRow` docstrings in `orchestrator/src/orchestrator/merge_lane/landed_outbox.py` call the key only `task_id`. Under heuristic 1 (informative names), that name reads as a tasks.db id while the field also holds ids that are not one. Under heuristic 12 (structured data instead of meaningful strings), the two kinds of id are told apart only by the string's shape. Under heuristic 11 (SPOT), the id vocabulary has no stated home, so a probe that casts keys with int() fails with ValueError. The title's 'integer task ids' is slightly off: the keys are digit strings. Severity is low because only ad-hoc forensic probes are affected and no production path casts the keys.
- fk-8b6a0dabc09c "Guard trips surface as bare 'blocked:' lines with no stated reason, so the agent cannot tell why a call was refused": `DF_GUARD_PATTERNS` in `scripts/legibility/detectors.py` includes the bare literal 'blocked:'. The digest's Guard Trips section renders through `scripts/legibility/digest.py::_render_scalar_signal`, which emits only the record label and the matched pattern. Each line therefore reads '- (record N) blocked:' with no refusal text. Under heuristic 12 (structured data instead of meaningful strings), the guard trip is reduced to the literal that matched it. Under heuristic 10 (clear invariants, informatively enforced), the digest drops the offending values a reader would need. The confirmed defect is in the digest rendering only. Whether the guard's own output to the agent carries a reason was not checked, so the title's claim that the agent cannot tell why a call was refused is not established.
- fk-1e0484acaeaf "Orchestrated architect calls fused-memory search without its required project_id, failing schema validation": `fused-memory/src/fused_memory/server/tools.py::search` requires `project_id`. The shared memory-instructions block in `orchestrator/src/orchestrator/agents/roles.py` names `project_id` for `add_memory`, but its 'Reading memories' parameter list gives only `caller_agent_id` and `caller_task_id`. An architect following the block sends query, caller ids and limit, and is rejected at schema validation. Under heuristic 11 (SPOT), the prompt's parameter list is a second, divergent copy of the tool's signature. Under heuristic 10 (clear invariants, uniformly enforced), the required argument is stated for writes and not for reads. The rejection is loud and the agent proceeds without that lookup. Whether other roles consume this block was not checked.
- fk-79f43ad7aab2 "Merge-lane base choice races chain construction: tasks re-anchored onto a predecessor's bare commit before its successor chain is visible": `orchestrator/src/orchestrator/merge_lane/remerge_base.py::dispatch_anchor` chooses a base from the verify frontier, the dead bases and the permit ledger. `worker.py::_dispatch_anchor` passes it only the frontier and dead bases, and neither consults `chain_reservation.py::ChainReservations`. `entry_successor_base` returns the chain tip only once `entry.chain` has links, so until then a successor is anchored on the entry's bare `merge_commit` while a provisional reservation exists unseen. Under heuristic 7 (prefer stateless interactions between modules), the base choice is correct only after chain construction has run, which is temporal coupling. Under heuristic 11 (SPOT), the entry's successor base is held in two places and the choice reads one. Under heuristic 10 (clear invariants, uniformly enforced), nothing at the dispatch point enforces that a reserved chain's tip is the successor base. The one-re-anchor limit, the roughly 10-second window and the verify-throughput instrument's counting were not checked.
- fk-5c8de9e8dd40 "Test helper docstring asserts a routing rule the upstream library does not follow, and the helper accepts any prompt name without validation": `fused-memory/tests/_recording_llm_client.py::call_as_graphiti_does` states and implements a blanket rule: `SUMMARIES_PROMPT` goes at small and every other prompt at medium. Its `prompt_name` parameter is a plain `str`, although the module defines a `RoutedPromptName` type, and callers in `test_plan_route_e2e.py` and `test_graphiti_llm_client_construction.py` pass loop-variable names through it. Under heuristic 12 (structured data instead of meaningful strings), the prompt name is not parsed into the typed set at the boundary. Under heuristic 10 (clear invariants, uniformly enforced), an unlisted name is accepted silently. Under heuristic 11 (SPOT), the helper restates the upstream library's routing rule as its own copy. Whether graphiti_core 0.28.2 actually sends `resolve_edge` and the `extract_attributes` prompts at small was not confirmed, because the verifier could not read the library source. The claim that the docstring is wrong is therefore unverified.

### Re-observed

- fk-8dabfa972cc0 "Orchestrated-task sub-agent denied read-only Bash inspection in don't-ask mode, forcing blind guesses while diagnosing a verify failure" (gained 0f3848a6-1254-4577-9289-65cc472f3a76, d9c0ebee-4684-4faa-ba27-63d48bc926b7, 2486791d-081a-4fe0-9202-86aec2fcb974): no change stated
- fk-f1449a2f494f "Recon agent repeatedly calls count_memories_by_metadata with undeclared 'metadata' argument instead of declared 'filters'" (gained da9e0df3-9537-4140-9e68-f8d0dedafeef): no change stated

### Phase Refinements

- fk-79f43ad7aab2: origin merge, manifested merge (The verified evidence is the merge-lane dispatch anchoring a successor on the entry's bare merge_commit before the chain is built. The verify-side effects (the stacked verify and the throughput instrument's counting) were explicitly not checked, so the confirmed manifestation sits in the merge lane.)

### Notes

- unverified: The title and cause of fk-d3c1fe2ee2c0 overstate the id shapes: the outbox holds digit-string keys, not integer ids, alongside the synthetic 'main-sweep-<sha12>' keys. (evidence: The verdict reason says the cluster's claim of true integer ids is slightly off because JSON object keys are always strings and `LandedRow.task_id` is typed `str`.)
- unverified: The title and cause of fk-8b6a0dabc09c frame the gap as agent-facing guard output, but the confirmed defect is only in the legibility digest's rendering. The entry may need reframing as a digest or miner legibility gap, and its recon phase stamps may not fit. (evidence: The verdict reason says the cause is in the digest rendering, not the guard messages, and that the guard's real output was not checked for a reason.)
- unverified: The central factual claim of fk-5c8de9e8dd40, that graphiti routes resolve_edge and both extract_attributes prompts at small, rests on the mining session alone. The proposed per-prompt table should be checked against graphiti_core 0.28.2 before it is applied. (evidence: The verdict reason says graphiti_core's source could not be read (no `.venv` copy found, Bash denied), and that only the helper's blanket rule and its unvalidated parameter are confirmed.)
- unverified: The verifier of fk-5c8de9e8dd40 appears to have hit the same condition that the re-observed fk-8dabfa972cc0 describes: read-only Bash inspection denied, leaving a lookup unrecoverable in-session. (evidence: The fk-5c8de9e8dd40 verdict reason records 'Bash was denied' while trying to locate library source. fk-8dabfa972cc0 gained three sessions this run. No link between the two was checked.)
- unverified: The missing `project_id` in the shared 'Reading memories' instructions may affect every role that receives the block, not only the architect. (evidence: The severity reason for fk-1e0484acaeaf says it affects every role using the shared read instructions, but the verdict reason says it did not check whether the architect prompt is the only consumer. Only one architect session is cited.)
- unverified: Parts of the cause of fk-79f43ad7aab2 remain unverified: the roughly 10-second window, the one-re-anchor limit blocking correction, and the verify-throughput instrument counting the stacked verify as good. (evidence: The verdict reason confirms only that the base choice does not consult chain reservations, and says the re-anchor limit and the instrument's counting were not checked. The finding rests on a single session.)
- unverified: The origin of fk-d3c1fe2ee2c0 may be the implement phase rather than unknown, since the gap is an undocumented key vocabulary in the module's own docstrings. (evidence: The verdict locates the omission in the module and `LandedRow` docstrings of `landed_outbox.py`. When and by which phase those were written was not examined, so no phase refinement is made.)

## Findings

- area map: briefing review/briefing.yaml; areas dashboard, escalation, fused-memory, orchestrator, repo, sampler, shared; overlay .claude/skills/review-all/project.md; rules `scripts/legibility/**` → `shared`, `scripts/**` → `repo`
- 2 re-observed finding(s) are unverified: the census does not re-verify a catalogued finding, so a sighting this run only appends to its last_seen.

| id | key | area | sub_area | anchor | tags | severity | evidence_source | statement | proposal | verdict | disposition | first_seen | last_seen | supersedes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| entry-cand-20261110-3 | fk-d3c1fe2ee2c0 | orchestrator |  | orchestrator/src/orchestrator/merge_lane/landed_outbox.py::LandedRow | h1, h12, h11, kind:confusion | low | agent-transcripts, present-tree | data/orchestrator/landed_outbox.json holds ids of mixed shape: integer task ids alongside string keys like 'main-sweep-1b43e9705362'. Nothing in the file or its docs says so. A probe that cross-references the outbox with tasks.db and calls int() on every id crashes with ValueError and has to be rewritten. Task-store value types are already a known trap (CLAUDE.md, 'Forensic reads of tasks.db'). The outbox's id vocabulary is a second undocumented one. Verifier: The mixed-id fact holds. `LandedRow.task_id` and the outbox keys are typed `str`, and JSON object keys are always strings. `orchestrator/src/orchestrator/harness.py` builds ids of the form `main-sweep-<sha12>` (line 16277) and journals them alongside numeric-looking task ids. The module docstring and `LandedRow` docstring in `orchestrator/src/orchestrator/merge_lane/landed_outbox.py` describe the key only as `task_id`. Neither says it may be a non-numeric `main-sweep-<sha12>` key rather than a tasks.db id, so a probe that casts keys to `int` fails with ValueError. The cluster's claim of true integer ids is slightly off, because the keys are digit strings. | State in the LandedRow docstring that task_id is an opaque string key which may be a tasks.db id or a synthetic 'main-sweep-<sha12>' id, so readers must not int() it. | confirmed | filed:12664 | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| entry-cand-20261203-1 | fk-8b6a0dabc09c | shared |  | scripts/legibility/digest.py::_render_scalar_signal | h12, h10, kind:confusion | low | agent-transcripts, present-tree | The df_guard blocked outcome is recorded without its reason text, leaving the agent to rediscover the refusal by retrying or guessing. Verifier: The 'Guard Trips' digest section lists only the matched pattern literal, never the surrounding guard text. DF_GUARD_PATTERNS in scripts/legibility/detectors.py includes the bare 'blocked:'. In scripts/legibility/digest.py, the df_guard section uses _render_scalar_signal, which emits f"- {_record_label(item['index'])} {item['pattern']}". So the digest line is '- (record N) blocked:', with no reason text. A reader of the digest, which includes the miner and any agent using it, cannot tell why the call was refused. I did not check whether the guard's real output elsewhere carries a reason, so the cause is in the digest rendering, not the guard messages. | Make _render_scalar_signal (at least for the df_guard section) include a short excerpt of the matched text that follows the pattern, so each Guard Trips line shows the refusal reason instead of only 'blocked:'. | confirmed | filed:12665 | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| entry-cand-20261202-3 | fk-1e0484acaeaf | orchestrator |  | orchestrator/src/orchestrator/agents/roles.py | h10, h11, kind:confusion | medium | agent-transcripts, present-tree | The architect sub-agent invokes mcp__fused-memory__search with query, caller ids and limit, but omits the required project_id argument. The server rejects the call, so the agent loses that memory lookup and has to proceed without the context it wanted. Verifier: The fused-memory `search` tool requires `project_id` (`fused-memory/src/fused_memory/server/tools.py::search` signature: `query: str, project_id: str`). The shared memory-instructions block in `orchestrator/src/orchestrator/agents/roles.py` documents `project_id` for writes (`add_memory`, line 638). Its 'Reading memories (`search`, `get_entity`)' section (lines 645-658) lists only `caller_agent_id` and `caller_task_id`, and never mentions `project_id`. The prompt also warns against passing `agent_id`. An architect following it sends exactly the arguments in the evidence (query, caller ids, limit) and fails schema validation. I did not check whether the architect prompt is the only consumer of this block. | Add a `project_id` line (use the project_id from your Agent Identity section; required) to the 'Reading memories' Parameters list beside the caller_* ids, mirroring the add_memory list. | confirmed | filed:12666 | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| entry-cand-20261202-2 | fk-79f43ad7aab2 | orchestrator |  | orchestrator/src/orchestrator/merge_lane/remerge_base.py::dispatch_anchor | h10, h11, h7, kind:confusion | medium | agent-transcripts, present-tree | The dispatch-time base-choice rule (task 11002) runs before the successor chain is built, so it cannot see reserved successors for about 10 seconds. Its one-re-anchor limit then blocks correction, and the verify-throughput instrument counts the resulting stacked verify as a good verify. Verifier: The code still has the gap the cluster describes. `remerge_base.py::dispatch_anchor` chooses a base from only the verify frontier, the dead bases and the permit ledger. `worker.py::_dispatch_anchor` passes it `_remerge_inputs`, which is the frontier plus dead bases. Neither module consults `chain_reservation.py::ChainReservations`. `entry_successor_base` returns the chain tip only once `entry.chain` has links. Until the chain is built, a successor is anchored on the entry's bare `merge_commit`. A provisional reservation exists in that window but is invisible to the base choice. I did not check the one-re-anchor limit or the verify-throughput instrument's counting of the stacked verify. | Make the dispatch base choice take the provisional chain reservations as an input, so a reserved chain's tip counts as the entry's successor base before the chain is built. | confirmed | open | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| entry-cand-20261130-3 | fk-5c8de9e8dd40 | fused-memory |  | fused-memory/tests/_recording_llm_client.py::call_as_graphiti_does | h11, h10, h12, tests, kind:confusion | low | agent-transcripts, present-tree | The helper call_as_graphiti_does documents that graphiti routes every non-summary prompt to the medium model, but graphiti sends dedupe_edges.resolve_edge and both extract_attributes prompts at small. The helper's prompt_name parameter is untyped to the routed-prompt set, so the wrong docstring is never tested and an incorrect claim persists for the next reader. Verifier: fused-memory/tests/_recording_llm_client.py::call_as_graphiti_does says graphiti_core 0.28.2 sends SUMMARIES_PROMPT at small and every other prompt at medium. The code does that with `ModelSize.small if prompt_name == SUMMARIES_PROMPT else ModelSize.medium`. `prompt_name` is a plain `str`, so any name is accepted, even though the module has a `RoutedPromptName` type. The callers in test_plan_route_e2e.py and test_graphiti_llm_client_construction.py pass loop-variable prompt names through it. I could not read graphiti_core's source (no `.venv` copy found, and Bash was denied), so I could not confirm that resolve_edge and extract_attributes go out at small. Only the helper's blanket rule and its unvalidated parameter are confirmed. | Replace the blanket 'every other prompt is medium' rule with an explicit per-prompt model-size table that matches graphiti_core 0.28.2 (small for summaries, resolve_edge and both extract_attributes prompts), and type `prompt_name` as `RoutedPromptName` so an unlisted name is rejected. | confirmed | filed:12257 | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261113-6 | fk-0c3881a71425 | repo |  | slug:subagent-report-file-write-rejected | h11, kind:confusion | low | agent-transcripts | A read-only measurement subagent attempted to Write a gate-measurement report file and the harness rejected it with 'Subagents should return findings as text, not write report files.' The task framing evidently directed or allowed a file deliverable that the subagent runtime forbids, so the turn was wasted and the content had to be re-emitted as the final response. The subagent's output contract (text return vs. file write) is not stated up front. Verifier: The rejection text comes from the Claude Code harness, which this tree does not contain. A grep for 'Subagents should return findings as text' and 'not write report files' finds it only in archived plan data (plans/detector-options-10244-2026-11-17/live/cache/topic_all_dark_factory.jsonl and plans/prompt-audit-2026-11-16/cachegap/workflow-result.json), not in any skill, prompt or source file. A grep of skills/ for 'gate-measurement' finds no skill or prompt that tells a measurement subagent to write a report file. The 'report file' matches in skills/ are scattered and I did not read them, so I cannot tie the confusion to a specific file. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261124-2 | fk-73ae9a0909a1 | repo |  | slug:t3-background-wait-placeholder-id | h10, kind:confusion | low | agent-transcripts | The agent invoked the wait primitive with a template value ("PLACEHOLDER") rather than a real task ID returned by a prior run_in_background Bash call. The tool rejected it as invalid_request, because no background work on the thread had that ID. The error text explains the rule, but the call shape lets a placeholder through to runtime. This wastes a turn and risks the agent falling back to ad-hoc polling to wait on the merge. Verifier: The t3_background_wait tool and its schema belong to the external t3-code MCP server, which this tree doesn't contain. The tree only mentions the tool in the confusion codebook, census records and t3 study plans. Nothing in the tree builds a PLACEHOLDER call or teaches one. The mention of PLACEHOLDER in orchestrator/src/orchestrator/deterministic_runner.py is unrelated to this tool. The rejection (invalid_request: no background work with that ID) is correct runtime validation by the external tool, so there is no current fact in this tree to confirm. Related sightings are already in the codebook, for example cand-20261128-2 on which IDs qualify. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261119-7 | fk-324666a0829b | repo |  | slug:t3-background-wait-subagent-ids | h10, kind:confusion | low | agent-transcripts | t3_background_wait is called with IDs of subagents or delegated tasks. The tool registers no wait for them and rejects the call. The agent spends a turn and must work out that these IDs belong to a different completion channel. Verifier: The tool t3_background_wait belongs to the external t3-code MCP server, not to this tree. Its rejection message already says that Subagent, Agent tool and delegate_task IDs don't go here, so the tool guards against this confusion itself. The only matches in the tree are plans, census reports and codebook entries that record the confusion, and no file here defines the tool or teaches the wrong usage. A similar candidate, cand-20261128-2, was already rejected. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261203-2 | fk-f39c4ea45461 | repo |  | slug:playwright-mcp-allowed-roots-vs-tmp-scratch-brief | h11, kind:confusion | low | agent-transcripts | The delegated acceptance-check brief tells the agent to keep scratch artifacts outside the repo, such as a /tmp worktree. The Playwright MCP server only allows file writes under the repo and its .playwright-mcp directory. The agent put an evidence screenshot in /tmp/claude-10765-evidence and was refused with 'outside allowed roots'. The constraint is not in the brief or in CLAUDE.md, so each agent finds it by failing, then spends turns working out a legal evidence path that does not break the no-tracked-edits rule. Verifier: I found no delegated acceptance-check brief in this tree that tells agents to put scratch work in /tmp or outside the repo. The only Playwright references are .mcp.json server config, .playwright-mcp gitignore and ignore entries, and the factory-init skill's advice to add the server. The 'outside allowed roots' limit comes from the external Playwright MCP server, and the brief appears to come from a prompt outside this tree. No existing file here produces, teaches or fails to guard against the confusion, so it can't be confirmed as an observable fact about the current tree. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261202-4 | fk-c12338eed5f5 | repo |  | scripts/watcher-rearm.sh | h11, kind:confusion | low | agent-transcripts | The escalation watcher can suppress a pending escalation by appending its id to .watcher-rearm-exclude-l1, and does so in the same Bash command that re-runs watcher-rearm.sh. The script's only documentation is a one-line stderr hint, and the call exited 137 with no diagnostic. Nothing in the digest shows a review or audit step for the suppression, so an escalation can be hidden from later watcher rotations without a recorded decision. Verifier: The exclude-file mechanism is documented, and the exit 137 is an external kill that the script already covers. scripts/watcher-rearm.sh has a long header. It names the persisted --exclude-file and says a loop caller appends a deliberately-pending id to it. It gives the default path, explains why the dotfile name must not end in .json, and lists the exit codes. 137, 143 and 144 are documented as KILLED, meaning an external SIGKILL or SIGTERM. The script also emits a WATCHER_REARM_OUTCOME line on stderr. The cluster's claim that the only documentation is a one-line stderr hint is therefore wrong. The 137 came from the Bash harness or an external kill, which this tree does not contain. The suppression is a deliberate, documented feature, so there is no confusion to remediate. I did not check the skills' SKILL.md files for a review or audit step. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261202-1 | fk-67f85326f599 | orchestrator |  | orchestrator/src/orchestrator/agents/harness_guidance.py | h11, kind:confusion | low | agent-transcripts | After a Bash call was blocked for a long sleep and the tool result said to use Monitor with an until-loop or run_in_background and not to chain shorter sleeps, the watcher re-issued a shorter sleep 240 call with the same shape. The guard's directive was not honored and the block was worked around. Verifier: The tree already teaches and guards against this. orchestrator/src/orchestrator/agents/harness_guidance.py (lines ~130-152) tells dispatched agents not to poll with `sleep N; tail ...`. It says the anti-polling guard blocks foreground sleep and not to retry with a different sleep spelling. It also says to use run_in_background or a one-notification wait instead of chaining sleeps. docs/legibility/confusion-codebook.yaml already has the entry watcher-loop-harness-mismatch, with near-identical sightings. The one sighting here is a subagent of an interactive session (391a3df3.../subagents/agent-a9da...), plans/ study work. Dispatched-agent guidance does not reach that session, and the guard itself is harness tooling this tree does not contain. No existing file in the tree is shown to produce or teach the behaviour, so there is no novel, tree-attributable fact. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261130-2 | fk-a2f52be2f8e2 | shared |  | scripts/legibility/detectors.py::dialogue_turn_text | h12, kind:confusion | low | agent-transcripts | The digest pipeline reads an <assistant_citations> block (quoted assistant speech plus a pasted terminal transcript) inside a user record and renders it under User Turns with no speaker distinction, so assistant text and tool output appear as user input. Verifier: Nothing in the tree supports the cluster's mechanism. The strings `assistant_citations` and `assistant-quote` appear only in docs/legibility/confusion-codebook.yaml, which is the candidate record itself. No digest code, test or fixture emits or parses them. `scripts/legibility/digest.py::iter_user_turns` calls `detectors.dialogue_turn_text`. That function keeps primary-chain, non-meta user records and drops client-rendered turns (slash commands, local-command output, interrupt markers). It has no speaker-attribution step, so a user record that embeds quoted text would pass through verbatim. That would be the user's own pasted or injected text, not a pipeline defect. The `[assistant-quote-1]` label and the block's producer are not in this tree, so they most likely come from an external tool or a hand-written message. The only evidence is a one-line, truncated quote, and I could not confirm it as a current-tree fact. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261130-1 | fk-67f85326f599 | orchestrator |  | orchestrator/src/orchestrator/agents/harness_guidance.py | h11, kind:confusion | low | agent-transcripts | The agent waited on a backgrounded task's output file with an open-ended `until [ -s file ]; do sleep 5; done` loop and no timeout. The Bash call was then killed (exit 137), so the agent could not tell whether the task hung, finished, or was reaped. Verifier: The tree already guards against this. orchestrator/src/orchestrator/agents/harness_guidance.py lists a hand-rolled foreground until/while busy-loop under NEVER. It says the loop runs until the Bash timeout kills it and loses everything it observed. It says to run the same loop backgrounded and Read the output file, which ends with an '[exited with code N]' trailer. The sighting's exit 137 (SIGKILL) differs from the 143 (SIGTERM) the guidance names. The cause is the harness killing a foreground Bash call, which is tooling this tree does not contain. The guidance already teaches the right pattern, so there is no unguarded gap in the tree. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| cand-20261129-3 | fk-b8305e580df4 | repo |  | slug:t3-background-wait-task-id-rejection | h1, kind:confusion | low | agent-transcripts | The agent calls mcp__t3-code__t3_background_wait with a task ID it believes is running. The tool rejects it because no running background work matches, and its error says the ID belongs to another kind of run. The agent then reads the task's raw .output file and assumes JSON, which fails to parse. The agent has no reliable map of which IDs belong to which background-work type, so each wrong guess costs a turn and pushes it toward ad-hoc file parsing. Verifier: The rejection comes from the t3-code MCP server's own `t3_background_wait` tool and from Claude Code's background-task handling. Neither is in this tree. The tree only contains a client (orchestrator/src/orchestrator/t3_mcp_client.py) and a test fake. A grep found no `t3_background_wait` in skills/spawn/SKILL.md, and no skill or doc in the tree that teaches or guards against the wrong ID guess. The only evidence is a single transcript sighting, which does not show a fact about the current state of the tree. |  | refuted | refuted | census-dark_factory-20261204 | census-dark_factory-20261204 |  |
| entry-cand-20261030-3 | fk-8dabfa972cc0 | orchestrator |  | orchestrator/src/orchestrator/dry_run_unblock.py::_ALLOWED_TOOLS | h10, h6, kind:confusion | low | agent-transcripts | The orchestrated task runs with Claude Code in don't-ask permission mode, so the agent's Bash calls for read-only inspection (cat/head/grep on the suppression key and baseline files) are denied. The agent cannot read the gate's own baseline and key files while diagnosing a post-merge verify failure, and the one failed lookup is unrecoverable from inside the session. |  | unverified | filed:12149 | census-dark_factory-20261031 | census-dark_factory-20261031, census-dark_factory-20261124, census-dark_factory-20261204 |  |
| entry-cand-20261122-2 | fk-f1449a2f494f | repo |  | slug:recon-count-memories-by-metadata-undeclared-arg | h10, kind:confusion | low | agent-transcripts | The agent passes a filter object under an argument name the fused-memory tool does not declare. The server rejects each call before execution with an error that lists the declared parameters, but the same wrong call shape recurs across three task IDs with no evidence of the correct shape being learned. |  | unverified | filed:5968 | census-dark_factory-20261124 | census-dark_factory-20261124, census-dark_factory-20261204 |  |

## Filed Tasks

| finding_key | title | step | resolution | task_id | ticket | disposition | project_root | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fk-d3c1fe2ee2c0 | Landed-outbox entries carry non-integer task ids such as 'main-sweep-<hash>', but ad-hoc forensic probes cast ids to int | curator | created | 12664 | tkt_0RXQQS2RVPHZASQ72N1GXB9MQF | filed:12664 |  |  |
| fk-8b6a0dabc09c | Guard trips surface as bare 'blocked:' lines with no stated reason, so the agent cannot tell why a call was refused | curator | created | 12665 | tkt_0RXQQS31QA3HT3JTB21HR32P94 | filed:12665 |  |  |
| fk-1e0484acaeaf | Orchestrated architect calls fused-memory search without its required project_id, failing schema validation | curator | created | 12666 | tkt_0RXQQS39A789Q1H5GQF3WHEJN1 | filed:12666 |  |  |
| fk-5c8de9e8dd40 | Test helper docstring asserts a routing rule the upstream library does not follow, and the helper accepts any prompt name without validation | semantic | existing | 12257 |  | filed:12257 |  |  |
| fk-8b6a0dabc09c | Guard trips in watcher session carry no block reason, leaving the agent unable to tell why a call was refused | key | created | 12665 | tkt_0RXQQS31QA3HT3JTB21HR32P94 | filed:12665 |  | same finding key as "Guard trips surface as bare 'blocked:' lines with no stated reason, so the agent cannot tell why a call was refused", routed earlier this run |
| fk-8dabfa972cc0 | Orchestrated-task sub-agent denied read-only Bash inspection in don't-ask mode, forcing blind guesses while diagnosing a verify failure | curator | combined | 12149 | tkt_0RXQQS3PY1VG84J6YZPTYW6KVR | filed:12149 |  | §8 step 1c: done task 12149 carries the key and the finding is still present |
| fk-cef39957cd50 | MCP tool parameter contamination with XML envelope markup | curator | combined | 12150 | tkt_0RXQQS3RJG6SX389HMCGW2RTQF | filed:12150 |  | §8 step 1c: done task 12150 carries the key and the finding is still present; §8 step 2 could not run: search_tasks: the call raised McpCallError: MCP tool search_tasks reply refused (IS_ERROR): {'content': [{'type': 'text', 'text': '{"error": "Tool call refused: \'query\' carries raw MCP envelope markup whose own boundary cannot be determined, so no repair was attempted.", "error_type": "mcp |

## Structural

These verified findings are structural (contract §6, D6): recorded in the codebook and NOT filed; each goes to deliberation with the human, then a program doc and /prd.

| finding_key | entry_id | title | anchor |
| --- | --- | --- | --- |
| fk-79f43ad7aab2 | entry-cand-20261202-2 | Merge-lane base choice races chain construction: tasks re-anchored onto a predecessor's bare commit before its successor chain is visible | orchestrator/src/orchestrator/merge_lane/remerge_base.py::dispatch_anchor |

## Dispositions

- Re-verify at as_of_sha (D8): 3 due, 3 offered, 1 gone, 2 present, 0 inconclusive, 0 deferred by the verify cap.

| entry_id | finding_key | ticket | task_id | task_status | outcome | disposition | project_root |
| --- | --- | --- | --- | --- | --- | --- | --- |
| entry-cand-20260809-16 |  |  | 3959 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260815-17 |  |  | 4273 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260811-6 |  |  | 4274 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260812-20 |  |  | 4275 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260817-1 |  |  | 4578 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260824-28 |  |  | 4751 | done | done -> re-verified present at cd48063adec0e9f824e16e9577d1609b854a7e18 in run census-dark_factory-20261024, but structural (contract §6: not re-filed); not re-verified while this task decides the entry | open |  |
| entry-cand-20260827-23 |  |  | 4964 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260831-16 |  |  | 5120 | cancelled | abandoned (eligible to re-file; not sighted this run) | open |  |
| entry-cand-20260907-21 |  |  | 5332 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260912-25 |  |  | 5520 | cancelled | abandoned (eligible to re-file; not sighted this run) | open |  |
| entry-cand-20260918-19 |  |  | 5683 | done | done -> entry already fixed | open |  |
| entry-cand-20260915-20 |  |  | 5684 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260915-21 |  |  | 5685 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260919-1 |  |  | 5686 | done | done -> entry already fixed | open |  |
| entry-cand-20260919-2 |  |  | 5687 | done | corrected the entry's record, not its defect (decides no status) | open |  |
| entry-cand-20260919-3 |  |  | 5688 | done | done -> entry already fixed | open |  |
| entry-cand-20260916-17 |  |  | 5689 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260916-18 |  |  | 5690 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260921-25 |  |  | 5876 | done | done -> entry already fixed | fixed:cd48063adec0e9f824e16e9577d1609b854a7e18 |  |
| entry-cand-20260921-26 | fk-c1df06e83aa5 |  | 7073 | done | done (task 11555 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260921-26 | fk-c1df06e83aa5 | tkt_0RXBESWYBADD907JBVD0V8N0CW | 11555 | done | done -> entry already fixed | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260929-1 | fk-282c6e761d54 |  | 7074 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20261008-5 | fk-9c36e1e93a30 | tkt_0RW5FRBDGRGS9ZC4KJCHG6JN0B | 7438 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260922-3 | fk-69414b6740fe | tkt_0RW5FRBTQM864TQ7K3NFHM6H5K | 7439 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260911-28 | fk-e18c7f482a29 | tkt_0RW5FRC08TTDX8HFPEYMBKZKDV | 7440 | done | done (task 11556 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260911-28 | fk-e18c7f482a29 | tkt_0RXBESX4BCWVYFAAGYHXMZCV7N | 11556 | done | done -> entry already fixed | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260918-18 | fk-a69ec55ddc08 | tkt_0RW5FRC7ET51RZA763BVXH7ZAA | 7441 | done | done (task 7442 decides the entry) | open |  |
| entry-cand-20260918-18 | fk-a69ec55ddc08 |  | 7442 | done | done -> re-verified present at d575b86d667efce5b6fe883f20c6c4810729e9c0 in run census-dark_factory-20261124, but structural (contract §6: not re-filed); not re-verified while this task decides the entry | open |  |
| entry-cand-20260916-1 | fk-c2e12c9e2b12 | tkt_0RW5FRCC10XP47EPHA3X9HRK50 | 7442 | done | done (task 11557 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260916-1 | fk-c2e12c9e2b12 | tkt_0RXBESXC06EWRRDVJ9WR7FMX81 | 11557 | done | done -> entry already fixed | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261030-3 | fk-8dabfa972cc0 |  | 6203 | done | done (task 12149 decides the entry) | filed:12149 |  |
| entry-cand-20261030-3 | fk-8dabfa972cc0 | tkt_0RWPNGV8JKNXD6N0J024SV0ANK | 8704 | done | done (task 12149 decides the entry) | filed:12149 |  |
| entry-cand-20261030-3 | fk-8dabfa972cc0 | tkt_0RXHK5TZ6W52Y1TJSZEYHPZ1Q9 | 12149 | done | done -> re-verified present (re-filed, supersedes 12149) | filed:12149 |  |
| entry-cand-20261002-10 | fk-a6083fb7ed86 |  | 3160 | done | done (task 11558 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261002-10 | fk-a6083fb7ed86 | tkt_0RWPNGVF759WQH288G1WG14GA3 | 8705 | done | done (task 11558 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261002-10 | fk-a6083fb7ed86 | tkt_0RXBESXHE29FQ7N49GP45ZGH8Y | 11558 | done | done -> entry already fixed | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260921-15 | fk-3335098ac5e9 |  | 6123 | pending | live | filed:6123 |  |
| entry-cand-20260912-7 | fk-f9b718ee0766 | tkt_0RWPNGTE5V8SDX0JVH1Z4EZ55W | 5683 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260828-22 | fk-534838662cfc | tkt_0RWPNGTRS39ZWPVWQQHMDH0MXA | 2761 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260825-12 | fk-cef39957cd50 | tkt_0RWPNGTWB2092RMRM1JP3SM9FK | 4696 | done | done (task 12150 decides the entry) | filed:12150 |  |
| entry-cand-20260825-12 | fk-cef39957cd50 | tkt_0RXBESXK1BWDA061S4ZSDC4TQS | 5055 | done | done (task 12150 decides the entry) | filed:12150 |  |
| entry-cand-20260825-12 | fk-cef39957cd50 | tkt_0RXHK5V0AHY3BEDW0STQAQ1TW7 | 12150 | done | done -> re-verified present (re-filed, supersedes 12150) | filed:12150 |  |
| entry-cand-20261122-3 | fk-bb99b8dda638 | tkt_0RXBESWAC6KZRNAPJM1FQMF63B | 11553 | done | done -> entry already fixed | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261122-2 | fk-f1449a2f494f |  | 5968 | pending | live | filed:5968 |  |
| entry-cand-20261118-2 | fk-7c4ee0eb5759 | tkt_0RXBESWRHS50VR4C793YPRE9PY | 11554 | done | done (task 12151 decides the entry) | fixed:d7fc1fc85d042413a3f7dcc54d37498f5ffb4616 |  |
| entry-cand-20261118-2 | fk-7c4ee0eb5759 | tkt_0RXHK5V67R16BH72AWPN4QKSTS | 12151 | done | done -> re-verified gone (fixed at d7fc1fc85d042413a3f7dcc54d37498f5ffb4616) | fixed:d7fc1fc85d042413a3f7dcc54d37498f5ffb4616 |  |
| entry-cand-20261128-3 | fk-754ea68ea523 | tkt_0RXHK5TS8H4SR102455RJQD0PC | 12148 | pending | live | filed:12148 |  |

- entry-cand-20261118-2: open -> fixed, fixed at d7fc1fc85d042413a3f7dcc54d37498f5ffb4616

## Cost

invoke calls: sonnet miner=80, sonnet verify=18, fable synthesis=1, haiku headroom-probe=3
