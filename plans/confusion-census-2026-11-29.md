# confusion census 2026-11-29

Project: dark_factory

## Method

```yaml
run_id: census-dark_factory-20261129
as_of_sha: 3200ad0ea5efa1dc2b84c786a4224496971a7001
since: d575b86d667efce5b6fe883f20c6c4810729e9c0
evidence:
  window:
  - '2026-10-30T00:00:00+00:00'
  - '2026-11-29T00:00:00+00:00'
  sessions_enumerated: 23585
  skipped_coded: 1014
  skipped_zero_signal: 16115
  mined: 40
  ledger_rows: 1106
verification:
  confirmed: 2
  weakened: 0
  refuted: 9
  unverified: 0
cost:
  miner_calls: 40
  verify_calls: 19
  synthesis_calls: 1
  probe_calls: 4
  embedding_calls: 1
  wall_clock_secs: 1084.211
inputs_consumed:
- review-dark_factory-20261009
- hotspot-survey-dark_factory-20261009
- review-all-dark_factory-20261008
extra:
  inputs_consumed_note: null
  screened:
    title: 0
    session: 0
    key: 0
    cross_instrument: 0
  attached: 0
  adjudicated: 10
  ledger_created_this_run: false
  ledger_state: ok
  ledger_pruned: 132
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
    due: 8
    offered: 8
    gone: 5
    present: 3
    inconclusive: 0
    deferred: 0
  slug_rejections:
    count: 0
    values: []
    values_omitted: 0
```

## Saturation

- batches: 2
- stop reason: saturated
- operator batch cap: 50 batch(es) (not reached -- mining stopped by: saturated)
  - batch 0: dup_rate=1.00 (total=20, succeeded=20, failed=0, saturated=True)
  - batch 1: dup_rate=0.95 (total=20, succeeded=20, failed=0, saturated=True)

## Screened

- per rule: title 0, session 0, key 0, cross_instrument 0
- inputs consumed: review-dark_factory-20261009, hotspot-survey-dark_factory-20261009, review-all-dark_factory-20261008

## Adjudication

- model text-embedding-3-small; attach at cosine >= 0.9, cluster at >= 0.85; at most 10 queue cluster(s) per run
- embeddings: 1 request(s), 14 embedded, 1102 cached, 23 pruned
- queue depth: 1005 pending candidate(s) in 1005 cluster(s)
- processed this run: 10 cluster(s), 10 candidate(s)
- rejected: "Agent acts on a recalled memory claim about code state without re-verifying it against the tree, and the claim is false" (cand-20261128-5) for 1 candidate(s) across 1 session(s)
- verified: "Pinned review clone keeps an inline verify_runners block after upstream removed it, and the loader hard-fails on the dual declaration" (cand-20261128-4) for 1 candidate(s) across 1 session(s)
- verified: "load_config accepts only a Path, and a str argument fails deep inside config.py with an unrelated AttributeError" (cand-20261128-3) for 1 candidate(s) across 1 session(s)
- rejected: "t3_background_wait is called with task IDs that are not background work and the agent has no way to tell which IDs qualify" (cand-20261128-2) for 1 candidate(s) across 1 session(s)
- rejected: "Agent sub-dispatch retried verbatim after a concurrency-limit refusal that said not to retry" (cand-20261128-1) for 1 candidate(s) across 1 session(s)
- rejected: "Project module imports fail under bare system python3 outside the project environment" (cand-20261127-1) for 1 candidate(s) across 1 session(s)
- rejected: "Hand-maintained baseline provenance comment in code goes stale when a new row is added, contradicting the comment" (cand-20261126-1) for 1 candidate(s) across 1 session(s)
- rejected: "git grep stops option parsing at the first positional argument, so a trailing -A is treated as a revision and fails" (cand-20261125-2) for 1 candidate(s) across 1 session(s)
- rejected: "Escalation resolve_issue rejects ruled_by_human parameter with a pydantic unexpected-keyword error" (cand-20261125-1) for 1 candidate(s) across 1 session(s)
- rejected: "Test assertion failure message hardcodes one causal interpretation that is false for other failure modes it also covers" (cand-20261124-1) for 1 candidate(s) across 1 session(s)

## Verification

- **ALL 1 verified-candidate cluster(s) were REJECTED and none survived.** Suspect a SYSTEMIC verifier failure (model unreachable, tool access denied, or unparseable verdicts) rather than genuinely unfounded claims: this is the observable signature of the 2026-08-03 sandbox incident, in which the verify subprocess was rooted outside the censused tree and every read was permission-denied. Check the run's per-cluster 'verify failed' warnings before reading this census as unremarkable -- a run with real findings is being reported as an empty one if this is systemic.
- handed all 1 novel cluster(s) to the verifier; operator verify cap: 150 (not reached).

## Origin x Manifestation Matrix

| origin \ manifested | review |
| --- | --- |
| implement | 1 |
| ops | 1 |

## Synthesis

- applied: 2 phase refinement(s) to 2 cluster(s) and 2 new entr(ies); 0 correction(s) applied, 0 skipped
- standing, no new evidence: 91
- invariant violations this run: none
- unkeyed entries re-observed: 4

### New

- fk-f2d14091ec12 "Pinned review clone keeps an inline verify_runners block after upstream removed it, and the loader hard-fails on the dual declaration": In one review session the loader raised VerifyRunnersDeclaredTwiceError because a config declared verify runners both inline and through the roster file. The guard at orchestrator/src/orchestrator/config.py::_roster_verify_runners is still in the tree and behaves as heuristic 10 (clear invariants, informatively enforced) asks: the error names the inline runners, the roster hosts, both file paths and the fix in SETUP.md §12. The tracked dark-factory-orchestrator.yaml has no inline verify_runners block, so the dual declaration is not in this tree. The verifier attributes it to the pinned reviewer clone under ~/.cache/reviewer-r2/df-pin, but could not read that clone because shell access was denied. No tree change is proposed; severity is low because the failure is loud and actionable.
- fk-754ea68ea523 "load_config accepts only a Path, and a str argument fails deep inside config.py with an unrelated AttributeError": orchestrator/src/orchestrator/config.py::load_config is annotated `Path | None` and calls `config_path.exists()` with no coercion or type check, and its docstring does not state the expected type. A str argument therefore fails with `AttributeError: 'str' object has no attribute 'exists'` rather than a typed error. This rests on heuristic 12 (structured data instead of meaningful strings), because the argument is not parsed into a typed value at the boundary. It also rests on heuristic 10 (clear invariants informatively, redundantly, uniformly enforced), because the violation names neither the invariant nor the offending value. The same-named scripts/legibility/config.py::load_config accepts `Path | str`, so the two loaders disagree on the same input. Observed in one review session; severity is low because the failure is loud and costs one retry. The proposal is to coerce with `Path(config_path)` at the top or widen the signature to `Path | str | None`.

### Re-observed

- fk-282c6e761d54 "Escalation watcher emits get_task_escalations calls with an empty-valued optional parameter (`"status": ,`), producing unparseable JSON that recurs across tasks" (gained e6c18488-a471-45f1-a744-84333cc6859f, 6ae3e11f-8bd8-46f7-a80e-e60d705cf8fa): no change stated

### Phase Refinements

- fk-f2d14091ec12: origin ops, manifested review (The verdict finds no inline verify_runners block in the tracked config and places the dual declaration in a pinned reviewer clone that was not refreshed. That is a state of the operating environment, not something review work produced. The failure surfaced in a review session, so the manifested phase stays review. The clone itself was not read, so the placement rests on elimination.)
- fk-754ea68ea523: origin implement, manifested review (The verified defect is in how load_config was written: a `Path | None` signature with no coercion or type check at the boundary. That originates in implementation. A review session only hit it when it passed a str.)

### Notes

- unverified: fk-282c6e761d54 gained two sessions this run while its standing status is fixed, so either the malformed `"status": ,` call shape still occurs or these sessions predate the fix. (evidence: The brief lists gained_sessions e6c18488-a471-45f1-a744-84333cc6859f and 6ae3e11f-8bd8-46f7-a80e-e60d705cf8fa against standing status fixed. It carries no verdict for this finding and no session dates relative to the fix.)
- unverified: The stale inline verify_runners block behind fk-f2d14091ec12 is inferred, not seen. (evidence: The verdict says the pinned clone under ~/.cache/reviewer-r2/df-pin could not be read because shell access was denied. The attribution rests on the tracked dark-factory-orchestrator.yaml having no inline block.)
- unverified: orchestrator/src/orchestrator/config.py may be well past the 2,000-line alarm of heuristic 14 (no file too large). (evidence: The verdict for fk-754ea68ea523 places the `config_path.exists()` call at line 7024 of that file. No size measurement or partition was made this run.)
- unverified: Two same-named load_config functions accept different argument types, which may be a recurring source of the str-versus-Path mistake beyond the one session observed. (evidence: The verdict for fk-754ea68ea523 says scripts/legibility/config.py::load_config accepts `Path | str` while orchestrator/src/orchestrator/config.py::load_config accepts `Path | None`. Only one session shows the failure.)

## Findings

- area map: briefing review/briefing.yaml; areas dashboard, escalation, fused-memory, orchestrator, repo, sampler, shared; overlay .claude/skills/review-all/project.md; rules `scripts/legibility/**` → `shared`, `scripts/**` → `repo`
- 1 re-observed finding(s) are unverified: the census does not re-verify a catalogued finding, so a sighting this run only appends to its last_seen.

| id | key | area | sub_area | anchor | tags | severity | evidence_source | statement | proposal | verdict | disposition | first_seen | last_seen | supersedes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| entry-cand-20261128-4 | fk-f2d14091ec12 | orchestrator |  | orchestrator/src/orchestrator/config.py::_roster_verify_runners | h10, kind:confusion | low | agent-transcripts, present-tree | The reviewer's pinned clone (df-pin) still declares verify hosts inline, but upstream commit d4ffbfd1a3 moved them to the roster file. The loader treats the two declarations as an error and the error text points at a file the agent must edit by hand. Verifier: The loader still raises VerifyRunnersDeclaredTwiceError with exactly this text. This happens when the roster file yields runners for the project and config.verify_runners is also non-empty (orchestrator/src/orchestrator/config.py::_roster_verify_runners). The tracked /home/leo/src/dark-factory/dark-factory-orchestrator.yaml has no inline verify_runners block, only comments that mention the name. So the stale inline block is only in the pinned clone under ~/.cache/reviewer-r2/df-pin. I could not read that clone because shell access was denied. The error is deliberate and informative: it names the inline runners, the roster hosts, both file paths and the fix (SETUP.md §12). Tree code does not cause the confusion or fail to guard against it. The cause is a stale clone outside this tree. |  | confirmed | open | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| entry-cand-20261128-3 | fk-754ea68ea523 | orchestrator |  | orchestrator/src/orchestrator/config.py::load_config | h10, h12, kind:confusion | low | agent-transcripts, present-tree | load_config(config_path) calls config_path.exists() without type coercion, so a str argument raises AttributeError at the first attribute access instead of a typed error at the boundary. The agent must read the source to learn the expected type. Verifier: orchestrator/src/orchestrator/config.py::load_config is annotated `Path \| None` and calls `config_path.exists()` at line 7024 with no coercion or type check. A `str` argument therefore raises `AttributeError: 'str' object has no attribute 'exists'`, not a typed error. The docstring does not state the expected type. The sibling `scripts/legibility/config.py::load_config` accepts `Path \| str`, so the two same-named loaders disagree. | Coerce with `config_path = Path(config_path)` at the top of load_config, or widen the signature to `Path \| str \| None`, so a str is accepted instead of raising AttributeError. | confirmed | filed:12148 | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261101-6 | fk-3a3527ff13ba | repo |  | slug:harness-concurrent-subagent-cap | h10, kind:confusion | low | agent-transcripts | A session launches several Agent sub-dispatches in a row (S10 backend, orchestrator, interceptor and shared re-measurements) without knowing how many subagents are already running. The harness's hard cap of 20 concurrent subagents rejects four of them in succession. Each rejection costs a turn and loses the measurement the dispatcher wanted. The dispatcher cannot see the live count beforehand, so it finds the limit only by failing. The limit message says 'Do not retry', which leaves the dispatcher with no queueing or backoff path. Verifier: The cap and its 'Do not retry' message come from the Claude Code harness (CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS), which this tree does not contain. The only matches in the tree are the confusion codebook, which records earlier sightings of the same limit (cand-20260829-5), and a prompt-audit env-var listing. I found no file here that produces, teaches or fails to guard against the confusion, so I give no remediation. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261128-5 | fk-94be7c8a3cfa | repo |  | slug:stale-memory-claim-about-code-state | h11, kind:confusion | low | agent-transcripts | A memory recorded from an earlier sweep asserted that no test pins the CLI command set. The agent carried that claim forward as fact, and the session self-corrects only after the claim is found to be false. A stale memory treated as current truth can steer the next change away from the tests that would have caught a regression. Verifier: The cluster describes an agent acting on a stale recalled memory. That memory lives in the fused-memory store, not in this tree. The tree holds no file that produces, teaches or fails to guard against the stale claim. The only tree fact I could check was whether a test pins the CLI command set. A keyword grep found no clear candidate, so I could not confirm or refute that part. The failure is that memory recall is not re-verified, which is a tooling and practice matter outside this tree. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261128-2 | fk-2819559b398e | repo |  | slug:t3-background-wait-id-contract | h1, kind:confusion | low | agent-transcripts | The agent passes stale or placeholder IDs to t3_background_wait; the tool rejects them with a message that says Agent-tool and delegate_task IDs are excluded, so the agent cannot tell from the call which IDs are waitable. Verifier: t3_background_wait is not defined anywhere in this tree. It appears only in plans/t3-orchestrator-v2-study-2026-11-01/ (as a sanctioned substitute for background work) and in docs/legibility/confusion-codebook.yaml, which holds the candidate's own sighting. The rejection message "None of these IDs is running background work on this thread" is not in any file here. It comes from the external T3 harness tool, so the current tree cannot be shown to produce, teach or fail to guard against the confusion. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261128-1 | fk-2d57aafe3b7e | repo |  | slug:agent-subdispatch-retry-after-concurrency-refusal | h10, kind:confusion | low | agent-transcripts | The harness refused an Agent launch with 'Do not retry', but the orchestrating agent re-dispatched the same seat (P37) three times with identical prompts, wasting dispatches and ignoring the refusal. Verifier: I could not confirm this as a fact about the current tree. The refusal text ('Concurrent subagent limit reached ... Do not retry') comes from the Claude Code harness's Agent tool. It appears nowhere in the tree's skills. The only retry guidance my greps found is an unrelated DependencyCycle note in skills/prd/references/decompose-mode.md. The one place that does fan out seats through the Agent tool is the review-all fallback row, skills/review-all/SKILL.md line 182. I did not find a cap on concurrent seats there, but I read only the grep hits, not the full skill. I also could not confirm that a missing cap caused the three identical re-dispatches. The agent ignoring an explicit refusal is behaviour of the model and the harness, not something a file in this tree produces or teaches. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261127-1 | fk-9c36e1e93a30 | repo |  | CLAUDE.md | h11, kind:confusion | low | agent-transcripts | A sub-agent running a probe script from a scratch directory with the system python3 could not import shared.task_metadata because pydantic is not installed in that interpreter. Nothing in the digest shows the project's interpreter or environment being discoverable from the task, so the agent has to guess how to run project code. Verifier: The failure itself is expected: system python3 has no pydantic, and agent spawns deliberately drop the venv from PATH. The claim that the project's interpreter is not discoverable is contradicted by CLAUDE.md, in the sections 'Locating installed code' and 'Anchoring ad-hoc paths'. Those sections say a dispatched agent's shell has no venv, bare `python` is the system interpreter, and the agent should name the checkout's own `.venv/bin/python` and find its location with git. The guidance already exists, so this sighting looks like an agent not applying it. I did not check whether this sub-agent's context included CLAUDE.md. I could not confirm a gap in this tree's guards. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261126-1 | fk-5f50ed806e54 | repo |  | scripts/merge_lane_canary.py::CanaryFigures | comments, h11, kind:confusion | low | agent-transcripts | A section comment asserts every baseline in a block derives from one report's figure; adding a new row breaks that claim. The agent only noticed by chance mid-edit, so a later reader or agent trusting the comment would be misled. Verifier: The section comment above CanaryFigures in scripts/merge_lane_canary.py (lines 997-1001) now reads 'the baselines are the merge-throughput report's 2026-11-04 figures, except merge-verify hours per landing's weekly series (2026-11-26 ruling)'. It already names the new row as an exception, so it no longer contradicts the table. The agent's fix landed, and I found no current stale-provenance contradiction in this tree. I did not re-read D12_ROWS to confirm the exception matches the row. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261125-2 | fk-9de448537def | repo |  | slug:git-grep-trailing-option-after-pattern | comments, kind:confusion | low | agent-transcripts | The agent placed `-A 5` after the search pattern in `git grep -n 'class EscalationCategory' -A 5 -- escalation/src`. git grep ends option parsing at the first non-option argument, so `-A` is read as a revision (fatal: unable to resolve revision: -A), wasting a tool call and forcing a retry. Verifier: The cluster describes how the git binary parsed one agent-built command line. That is a fact about git and the agent's shell command, not about anything in /home/leo/src/dark-factory. I did not read the tree. No file in it was shown to produce, teach or fail to guard against this confusion, and nothing in the tree can be checked against the claim. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261125-1 | fk-5a606ae98196 | escalation |  | escalation/src/escalation/server.py | h11, kind:confusion | low | agent-transcripts | The resolve_issue tool schema does not declare a ruled_by_human argument that the escalation watcher passes, so each resume call fails validation and must be retried. Verifier: The current tree's resolve_issue tool already declares the argument: escalation/src/escalation/server.py has `ruled_by_human: bool \| None = None` at line 2452. It is documented in the docstring (around line 2566) and passed through to the queue (lines 2864 and 2993). The escalation watcher skill's resolve examples are checked by a test, escalation/tests/test_escalation_watcher_skill_resolve_examples.py, that requires `ruled_by_human` to be stated as a bool. The 2026-11-25 error was most likely a long-running escalation server process started before the parameter was added. I did not verify that cause, and no schema fault is observable in the current files. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| cand-20261124-1 | fk-b11f9c5b09c0 | orchestrator |  | orchestrator/tests/test_lane_lock_leak_guard.py | tests, kind:confusion | low | agent-transcripts | A `len(orphans) == 1` assertion's failure message asserts 'no late win to settle', but that conclusion is wrong in at least two cases the assertion also catches: a product regression that drops the asyncio.shield, and a follow-up change that turns the inner acquire into a plain Future. A failing run therefore points the next agent at a false diagnosis. Verifier: The current tree has no assertion whose message says 'no late win to settle' on a `len(orphans) == 1` check. The `== 1` assertion at orchestrator/tests/test_lane_lock_leak_guard.py:3018 says 'the cancellation must leave exactly the shielded acquire in flight; pending=...'. That message states the expected invariant and does not name a cause. The only message containing 'no single acquire whose late win to settle' is on a `len(orphans) <= 1` assertion near line 2878. Its text is 'left more than one task in flight', which accurately describes that failure. The quoted phrase appears in the repo only in the codebook entry itself. |  | refuted | refuted | census-dark_factory-20261129 | census-dark_factory-20261129 |  |
| entry-cand-20260929-1 | fk-282c6e761d54 | repo |  | skills/escalation-watcher-auto/SKILL.md | h12, h11, kind:confusion | low | agent-transcripts | When the watcher wants to omit the optional status filter, it writes the key with no value instead of dropping it. The harness then rejects the whole call with InputValidationError, wasting a turn. The same malformed shape recurred for tasks 6060 and 5813, 63 turns apart, so nothing carries the lesson forward. The tool's parameter docs or the watcher prompt could state that optional filters must be omitted, not left blank. |  | unverified | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 | census-dark_factory-20261017 | census-dark_factory-20261017, census-dark_factory-20261024, census-dark_factory-20261031, census-dark_factory-20261107, census-dark_factory-20261129 |  |

## Filed Tasks

| finding_key | title | step | resolution | task_id | ticket | disposition | project_root | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fk-754ea68ea523 | load_config accepts only a Path, and a str argument fails deep inside config.py with an unrelated AttributeError | curator | created | 12148 | tkt_0RXHK5TS8H4SR102455RJQD0PC | filed:12148 |  |  |
| fk-8dabfa972cc0 | Orchestrated-task sub-agent denied read-only Bash inspection in don't-ask mode, forcing blind guesses while diagnosing a verify failure | curator | created | 12149 | tkt_0RXHK5TZ6W52Y1TJSZEYHPZ1Q9 | filed:12149 |  | §8 step 1c: done task 8704 carries the key and the finding is still present |
| fk-cef39957cd50 | MCP tool parameter contamination with XML envelope markup | curator | created | 12150 | tkt_0RXHK5V0AHY3BEDW0STQAQ1TW7 | filed:12150 |  | §8 step 2 could not run: search_tasks: the call raised McpCallError: MCP tool search_tasks reply refused (IS_ERROR): {'content': [{'type': 'text', 'text': '{"error": "Tool call refused: \'query\' carries raw MCP envelope markup whose own boundary cannot be determined, so no repair was attempted.", "error_type": "mcp |
| fk-7c4ee0eb5759 | Agent shell cwd left pointing at a worktree another session removed, failing subsequent commands until recovery | curator | created | 12151 | tkt_0RXHK5V67R16BH72AWPN4QKSTS | filed:12151 |  | §8 step 1c: done task 11554 carries the key and the finding is still present |

## Structural

_no structural findings this run._

## Dispositions

- Re-verify at as_of_sha (D8): 8 due, 8 offered, 5 gone, 3 present, 0 inconclusive, 0 deferred by the verify cap.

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
| entry-cand-20260921-26 | fk-c1df06e83aa5 | tkt_0RXBESWYBADD907JBVD0V8N0CW | 11555 | done | done -> re-verified gone (fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260929-1 | fk-282c6e761d54 |  | 7074 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20261008-5 | fk-9c36e1e93a30 | tkt_0RW5FRBDGRGS9ZC4KJCHG6JN0B | 7438 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260922-3 | fk-69414b6740fe | tkt_0RW5FRBTQM864TQ7K3NFHM6H5K | 7439 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260911-28 | fk-e18c7f482a29 | tkt_0RW5FRC08TTDX8HFPEYMBKZKDV | 7440 | done | done (task 11556 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260911-28 | fk-e18c7f482a29 | tkt_0RXBESX4BCWVYFAAGYHXMZCV7N | 11556 | done | done -> re-verified gone (fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260918-18 | fk-a69ec55ddc08 | tkt_0RW5FRC7ET51RZA763BVXH7ZAA | 7441 | done | done (task 7442 decides the entry) | open |  |
| entry-cand-20260918-18 | fk-a69ec55ddc08 |  | 7442 | done | done -> re-verified present at d575b86d667efce5b6fe883f20c6c4810729e9c0 in run census-dark_factory-20261124, but structural (contract §6: not re-filed); not re-verified while this task decides the entry | open |  |
| entry-cand-20260916-1 | fk-c2e12c9e2b12 | tkt_0RW5FRCC10XP47EPHA3X9HRK50 | 7442 | done | done (task 11557 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260916-1 | fk-c2e12c9e2b12 | tkt_0RXBESXC06EWRRDVJ9WR7FMX81 | 11557 | done | done -> re-verified gone (fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261030-3 | fk-8dabfa972cc0 |  | 6203 | done | done (task 8704 decides the entry) | filed:12149 |  |
| entry-cand-20261030-3 | fk-8dabfa972cc0 | tkt_0RWPNGV8JKNXD6N0J024SV0ANK | 8704 | done | done -> re-verified present (re-filed, supersedes 8704) | filed:12149 |  |
| entry-cand-20261002-10 | fk-a6083fb7ed86 |  | 3160 | done | done (task 11558 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261002-10 | fk-a6083fb7ed86 | tkt_0RWPNGVF759WQH288G1WG14GA3 | 8705 | done | done (task 11558 decides the entry) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261002-10 | fk-a6083fb7ed86 | tkt_0RXBESXHE29FQ7N49GP45ZGH8Y | 11558 | done | done -> re-verified gone (fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20260921-15 | fk-3335098ac5e9 |  | 6123 | pending | live | filed:6123 |  |
| entry-cand-20260912-7 | fk-f9b718ee0766 | tkt_0RWPNGTE5V8SDX0JVH1Z4EZ55W | 5683 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260828-22 | fk-534838662cfc | tkt_0RWPNGTRS39ZWPVWQQHMDH0MXA | 2761 | done | done -> entry already fixed | fixed:d575b86d667efce5b6fe883f20c6c4810729e9c0 |  |
| entry-cand-20260825-12 | fk-cef39957cd50 | tkt_0RWPNGTWB2092RMRM1JP3SM9FK | 4696 | done | done (task 5055 decides the entry) | filed:12150 |  |
| entry-cand-20260825-12 | fk-cef39957cd50 | tkt_0RXBESXK1BWDA061S4ZSDC4TQS | 5055 | done | done -> re-verified present (re-filed, supersedes 5055) | filed:12150 |  |
| entry-cand-20261122-3 | fk-bb99b8dda638 | tkt_0RXBESWAC6KZRNAPJM1FQMF63B | 11553 | done | done -> re-verified gone (fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001) | fixed:3200ad0ea5efa1dc2b84c786a4224496971a7001 |  |
| entry-cand-20261122-2 | fk-f1449a2f494f |  | 5968 | pending | live | filed:5968 |  |
| entry-cand-20261118-2 | fk-7c4ee0eb5759 | tkt_0RXBESWRHS50VR4C793YPRE9PY | 11554 | done | done -> re-verified present (re-filed, supersedes 11554) | filed:12151 |  |

- entry-cand-20260921-26: open -> fixed, fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001
- entry-cand-20260911-28: open -> fixed, fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001
- entry-cand-20260916-1: open -> fixed, fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001
- entry-cand-20261002-10: open -> fixed, fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001
- entry-cand-20261122-3: open -> fixed, fixed at 3200ad0ea5efa1dc2b84c786a4224496971a7001

## Recorded, Not Filed

- 1 verified cluster(s) were promoted into the codebook and marked withheld, not filed: each has fewer than 2 sightings and no in-tree remediation from the verifier. Each files automatically once a later census counts 2 sightings of it.
  - Pinned review clone keeps an inline verify_runners block after upstream removed it, and the loader hard-fails on the dual declaration (sightings: 1)

## Cost

invoke calls: sonnet miner=40, sonnet verify=19, fable synthesis=1, haiku headroom-probe=4
