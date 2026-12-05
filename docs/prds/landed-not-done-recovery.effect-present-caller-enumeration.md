# Effect-present caller enumeration — the record leaf ε must cite

**Owner:** task 4647 (leaf δ) · **Consumer:** leaf ε
**Measured:** 2026-08-25; re-measured 2026-08-29 against this branch's tree
(rebased onto main after task 3539 landed — see the callout below).
**Parent PRD:** `docs/prds/landed-not-done-recovery.md`

D1's scope limit reads: *"effect-present is retired at the landing-detection
sites only (dispatch gate, Tier-3.5); its other callers are out of scope and
must be enumerated by leaf δ before removal."* This file is that enumeration.

> **Cite these anchors, not the PRD's — and cite SYMBOLS, not line numbers.**
> The parent PRD's own enumeration (`docs/prds/landed-not-done-recovery.md`
> §"Decomposition plan", the leaf-δ bullet "The enumeration deliverable is
> smaller than D1 implies") is wrong in both halves.
>
> Its COUNT is wrong. It says `commit_effect_present_in_main` "has exactly two
> production callers, both inside `validate_landing_evidence`". That was true
> when this file was first measured (2026-08-25) and stopped being true the
> next day: task 3539 landed on main on 2026-08-26 (`9b18d7efa3` /
> `12aca23a58` / `7a6245b493`) and added a third — signal 4 of
> `orchestrator/src/orchestrator/merge_gates.py::_resolve_already_landed_branch`.
> Re-measured on this branch's own tree (which is based on main *after* 3539),
> there are **three**, so the PRD's "two + one = three production sites" is
> really four. §1 and §4 below carry the corrected table and the ruling.
>
> Its ANCHORS are wrong. It names `harness.py:11733`, `git_ops.py:9155`,
> `git_ops.py:10005` and `merge_queue.py:14241`; not one of them resolves to
> the code it describes. That is the ordinary fate of a line pin, which is why
> every anchor in this file is now `path/to/module.py::symbol` in the house
> form (`CLAUDE.md`, `CONTRIBUTING.md` §2). ε should cite them the same way:
> a symbol anchor survives the edits above it that rot a line number within
> days.

---

## 1. `commit_effect_present_in_main` — exactly THREE production callers

Definition:
`orchestrator/src/orchestrator/git_ops.py::GitOps.commit_effect_present_in_main`.
Since task 3116 (`40c39cd8ee`) its whole body is
`return (await self.describe_commit_effect_in_main(commit_sha)).present` — a
**one-line wrapper** over
`orchestrator/src/orchestrator/git_ops.py::GitOps.describe_commit_effect_in_main`
→ `orchestrator/src/orchestrator/git_ops.py::GitOps._probe_commit_effect`.
ε must retire the *call sites*, not the primitive (see §4).

| # | Anchor (`path::symbol`) | Call expression | Role | ε scope |
|---|---|---|---|---|
| 1 | `orchestrator/src/orchestrator/landing_evidence.py::validate_landing_evidence` | CANDIDATE arm (`if not await git_ops.commit_effect_present_in_main(candidate_sha)`) | The FIX 1' guard applied to a caller-supplied `candidate_sha` | **IN** — **retired by task 12742**: the arm is deleted, and its callers now call `orchestrator/src/orchestrator/merge_lane/landing_evidence.py::validate_attributed_landing`, which never asks this predicate (§7) |
| 2 | `orchestrator/src/orchestrator/landing_evidence.py::validate_landing_evidence` | DISCOVERY arm (`… (effect_check_sha)`) | The FIX 1' guard applied to the branch-tip-or-citation anchor | **IN** |
| 3 | `orchestrator/src/orchestrator/merge_gates.py::_resolve_already_landed_branch` | **signal 4 (SURVIVAL)** — `if not await git_ops.commit_effect_present_in_main(landed_sha)` | The merge-lane already-landed recognizer's only non-historical signal | **OUT — see §4** |

Sites 1 and 2 are inside the one function, which is why ε's edit there is
local. Site 3 is a different subsystem entirely and is ruled OUT in §4; it is
listed here because §1's job is the CENSUS, and a census that silently omits a
caller cannot be told from one that missed it. Every other occurrence in the
tree is prose or a test stub:

- `orchestrator/src/orchestrator/landing_evidence.py` — the module docstring
  (×3), and the docstrings of `::_record_effect_divergence`,
  `::_delivered_checks_differential`, `::branch_work_landed` and
  `::validate_landing_evidence`, plus one inline comment inside
  `::validate_landing_evidence` (8 mentions).
- `orchestrator/src/orchestrator/git_ops.py` — docstrings on
  `::CommitEffectProbe` (×2), `::GitOps.branch_content_in_main` (×2),
  `::GitOps.describe_commit_effect_in_main`, and one comment in
  `::GitOps._anchor_diff_lines` (6 mentions).
- `orchestrator/src/orchestrator/harness.py::Harness._already_landed_dispatch_gate`
  — a comment explaining why the gate short-circuits *before* the git work.
- `orchestrator/src/orchestrator/merge_gates.py::_resolve_already_landed_branch`
  — its own docstring, describing site 3 above.
- `docs/prds/*.md` — prose.

Note the mention inside
`orchestrator/src/orchestrator/landing_evidence.py::branch_work_landed`'s
docstring: it names this predicate as one of the two things the new producer
may never await, pinned at a zero call count by
`orchestrator/tests/test_branch_work_landed.py::TestB2SyncMergeTip`. That pin
is a *constraint on the new producer*, not a call site.

## 2. `branch_content_in_main` — exactly ONE production caller

Definition:
`orchestrator/src/orchestrator/git_ops.py::GitOps.branch_content_in_main`.
Unchanged by 3116 and still byte-identity — it ends in `git diff --quiet`.

| # | Anchor (`path::symbol`) | Call expression | Role | ε scope |
|---|---|---|---|---|
| 4 | `orchestrator/src/orchestrator/harness.py::Harness._already_landed_dispatch_gate`, third arm | `if await self.git_ops.branch_content_in_main(branch):` | **The arm's ENTRY CONDITION**, not an inner guard | **IN** |

The distinction matters to ε and is easy to misread from the PRD's one-line
summary. This is not a check applied *after* the arm decides to look; it is
`if await self.git_ops.branch_content_in_main(branch):`, the predicate that
decides whether the arm runs at all. The DISCOVERY-mode
`validate_landing_evidence` call it gates is the third and last of that
function's three `validate_landing_evidence` calls, in the body of that same
`if`. So a False here does not weaken the verdict — it means **no verdict is produced**,
and the gate falls through as if no landing evidence existed. Replacing this
predicate changes *which tasks are examined*, not merely how they are judged.

Everything else is prose:
`orchestrator/src/orchestrator/landing_evidence.py::branch_work_landed`'s
docstring (the same zero-call-count constraint),
`orchestrator/src/orchestrator/scheduler.py::Scheduler._consult_already_landed`
and
`orchestrator/src/orchestrator/workflow.py::TaskWorkflow._reconcile_done_step_commits`
(docstrings naming the method as an example),
`orchestrator/src/orchestrator/git_ops.py::GitOps.net_diff_is_empty` (×2),
`::GitOps.describe_commit_effect_in_main`,
`::GitOps.commit_effect_present_in_main`, and three mentions in
`orchestrator/src/orchestrator/harness.py::Harness._already_landed_dispatch_gate`'s
own docstring.

## 3. The hardening asymmetry — and it points the wrong way

Found at revalidation, and it strengthens the decay argument exactly where it
matters:

| | `-z` / `core.quotePath=false` | Anchor |
|---|---|---|
| `commit_effect_present_in_main` | **hardened** (task 2500 amendment) | Documented in `git_ops.py::GitOps.commit_effect_present_in_main`'s and `::GitOps.describe_commit_effect_in_main`'s docstrings; applied in `::GitOps._probe_commit_effect` (×2), `::GitOps._anchor_diff_lines`, `::GitOps._batch_added_line_counts` and `::GitOps._compare_touched_paths_to_main` |
| `branch_content_in_main` | **NOT hardened** | `git_ops.py::GitOps.branch_content_in_main`'s **Path-quoting caveat** paragraph documents the hole explicitly |

`branch_content_in_main`'s own docstring spells out the consequence: a changed
path with non-ASCII bytes comes back quoted from `--name-only`, then fails to
match itself as a `--` pathspec on the follow-up `diff --quiet`, and an
empty/mismatched pathspec makes that call report **rc == 0**. That is a FALSE
POSITIVE for "content already landed" — the one direction this primitive is
otherwise fail-safe against.

The asymmetry is the wrong way round for the system as built: the UNHARDENED
predicate is the one at site 4, gating the dispatch gate's third arm, while
the hardened one only ever narrows an already-selected candidate. ε should
treat site 4 as the higher-value replacement of the three in scope, not the
lesser one because it is only a single call.

## 4. Explicitly OUT of scope for ε

| Item | Ruling | Why |
|---|---|---|
| The primitives themselves (`git_ops.py::GitOps.branch_content_in_main`, `::GitOps.commit_effect_present_in_main`, `::GitOps.describe_commit_effect_in_main`, `::GitOps._probe_commit_effect`) | **OUT** | D1 retires *landing-detection call sites*, not the primitives. `docs/prds/landed-not-done-recovery.md` §"Out of scope" ("Retiring `commit_effect_present_in_main` entirely") says so in as many words. Both remain live for diagnostics: `orchestrator/src/orchestrator/landing_evidence.py::_record_effect_divergence` calls `describe_commit_effect_in_main` to explain a rejection, which survives the retirement of the decision it explains. |
| **Site 3 — `orchestrator/src/orchestrator/merge_gates.py::_resolve_already_landed_branch`**, signal 4 | **OUT, owned by task 3539** | Ruled explicitly; see below. |
| **Site 8 — `orchestrator/src/orchestrator/merge_queue.py::SpeculativeMergeWorker._redrive_coalesce_members`** | **OUT** | Ruled explicitly; see below. |
| `orchestrator/src/orchestrator/harness.py::Harness._reconcile_one_stranded` | **IN — re-ruled by task 12742** (was OUT) | Ruled OUT at first as the stranded-in-progress sweep, not a dispatch gate or a Tier-3.5 arm. Re-ruled IN: its candidate is an attributed commit, the patch-id commit check judges that commit itself, and its revert re-dispatches landed work exactly as the gate's reject does. See §7. |
| `escalation/src/escalation/server.py::merge_status` (both git-authority arms) | **OUT** | A read-only status *query*. It reports what the evidence says; it never dispatches, stamps or reverts, so a decaying answer costs a wrong display, not a stranded task. |

### The ruling on site 3, stated rather than omitted

**`orchestrator/src/orchestrator/merge_gates.py::_resolve_already_landed_branch`
signal 4 is OUT of ε's scope**, for three independent reasons, any one of
which suffices — the same three-reason shape as the site-8 ruling below:

1. **It is task 3539's declared site.** 3539 landed it on 2026-08-26
   (`7a6245b493`, the amendment pass that added signal 4) as one of four
   signals in a single fail-closed ladder, and owns it. Two leaves editing the
   same call in the same window is the lock contention this decomposition
   exists to avoid.
2. **It is not the shape D1 describes.** D1's scope limit enumerates "dispatch
   gate, Tier-3.5". This is neither: it is the MERGE LANE's already-landed
   recognizer, reached from
   `orchestrator/src/orchestrator/workflow.py::TaskWorkflow._submit_to_merge_queue`
   through the never-raises guard
   `merge_gates.py::resolve_already_landed_branch`. Its outcome is
   `OutcomeKind.plan_files_already_landed` — an advisory carve-out from the
   `plan_files_not_touched` failure — not a dispatch, a stamp or a revert.
3. **The decay argument does not transfer unaltered.** Signal 4 exists
   precisely BECAUSE signals 1–3 are claims about immutable history and cannot
   see a post-hoc revert; effect-present is deliberately the one non-historical
   leg of that ladder, and it fails CLOSED (`None` = "carve nothing out" =
   today's behaviour). Replacing it there is a different design question from
   retiring a *landing-detection* guard whose failure strands a task, and
   widening D1 by interpretation is how a bounded change becomes an unbounded
   one.

Recorded for the same reason as site 8: §4 says in its own words that a reader
who finds a caller with no ruling on it cannot tell whether it was considered
and excluded or simply missed. This one was considered.

### The ruling on site 8, stated rather than omitted

The parent PRD requires δ to rule on the eighth landing-detection site it never
names.
**`orchestrator/src/orchestrator/merge_queue.py::SpeculativeMergeWorker._redrive_coalesce_members`
is OUT of ε's scope**, for three independent reasons, any one of which
suffices:

1. **It is task 4497's declared site.** Two leaves editing the same call in the
   same window is the lock contention this decomposition exists to avoid.
2. **It is not the shape D1 describes.** D1's scope limit enumerates "dispatch
   gate, Tier-3.5". A coalesce re-drive is neither: it re-drives *members of a
   coalesce train* whose landing was already established by the merge lane. Its
   recovery action is `redrive_member`, not a dispatch.
3. **D1's wording does not reach it**, and widening a scope limit by
   interpretation is how a bounded change becomes an unbounded one.

Recorded as a decision, not an omission: a reader who finds an eighth
`validate_landing_evidence` call site and no ruling on it cannot tell whether
it was considered and excluded or simply missed.

## 5. D1's precision arithmetic, RE-DERIVED

**ε must cite these figures, not the PRD's.** The parent's 95.5% / 0.04%
arithmetic (`docs/prds/landed-not-done-recovery.md` §"The revert measurement
(why effect-present goes, and what replaces it)") predates `40c39cd8ee` and is
measured against a predicate that no longer exists.

**What changed.** Task 3116 replaced byte-identity with threshold added-line
survival —
`orchestrator/src/orchestrator/git_ops.py::_EFFECT_SURVIVAL_AGGREGATE_THRESHOLD`
`= 0.98`, `::_EFFECT_SURVIVAL_PER_FILE_THRESHOLD` `= 0.90`,
`::_EFFECT_SURVIVAL_PER_FILE_MIN_ADDED_LINES` `= 25` (all module-level
constants). (These are the real symbol names; the task text abbreviates the
latter two.) On its own full-corpus
measurement of 2,827 merges (2,822 usable), it accepts **1,050 of 2,680**
previously-rejected merges — **39.2%** — leaving a **60.8% residual**.

**The original.** 5,469 `effect_absent` verdicts across both repos
(DF 2,829 + reify 2,640), against **2 genuine post-hoc reverts in 5.4 months**
⇒ 2 / 5,469 = **0.037%**, which the PRD rounds to 0.04%.

**Re-derived, two ways.** The two published denominators are not the same
corpus, so both are given rather than picking the flattering one:

| Basis | Residual denominator | Precision |
|---|---|---|
| 3116's own corpus (2,680 previously-rejected merges × 60.8%) | ≈ **1,630** | 2 / 1,630 = **0.12%** |
| Both repos, like-for-like (5,469 × 60.8%) | ≈ **3,325** | 2 / 3,325 = **0.060%** |

The like-for-like row is the honest comparison: it holds the numerator's
population fixed, and shows 3116 improved precision by exactly the reciprocal
of the residual, **1.64×** — from 0.037% to 0.060%. The 0.12% row pairs a
single-corpus denominator with a both-repos numerator and is therefore an
UPPER bound, not a better estimate. The PRD's other headline moves the same
way: the 95.5% share of landings yielding `effect_absent` at HEAD becomes
95.5% × 0.608 ≈ **58.1%**.

**The conclusion, stated plainly.** *D1's DIRECTION survives on the residual;
its original arithmetic does not.* Even taking the most favourable reading,
effect-present's precision is **≈0.06–0.12%** — still two to three orders of
magnitude short of justifying a guard whose false-negative mode is the very
defect this PRD exists to fix. Two further facts are untouched by 3116 and
should be cited alongside:

- Of the **7 firings actually recorded** in the escalation/emission corpus,
  **7 were false positives and 0 genuine**. A threshold change cannot improve
  0 true positives.
- **14 of 16 lifetime true positives came from a code path deleted on day 9**
  (`af1e7de63a`). Its replacement leaves no merge marker, so neither ancestry
  nor patch-id can false-positive on it. That class is extinct.

What 3116 *did* change is the honesty of the framing: the residual is smaller
and the predicate is no longer the byte-identity strawman §Background argues
against. ε should say so, cite 0.06–0.12%, and note that the guard's
**monotonic** false-negative mode — not its precision — is the load-bearing
argument. A merely-imprecise guard is an annoyance; a monotonically-decaying
one converts a transient miss into a permanent loss, which is what stranded
tasks 3103 and 3916.

## 6. What δ shipped beside these sites (and what it did NOT)

`branch_work_landed` (`landing_evidence.py`) is the non-decaying producer, and
δ **added it beside** the sites above rather than removing anything:

- No effect-present call site is removed by 4647. Sites 1–3 are untouched.
- `validate_landing_evidence` is re-expressed as a MODE over the shared
  producer family — one verdict type, one reason vocabulary, one exit — with
  its public surface and every emitted reason code unchanged.
- `LandingMethod` is the discriminator ε needs: `patch_id` marks the
  non-decaying contract, `merge_marker` and `citation` mark the legacy policy
  ε is retiring (task 12742 later moved `merge_marker` onto the non-decaying
  contract; see §7). A consumer can read which policy decided a verdict without
  knowing which function produced it.
- `no_attribution` is **registered** in `LandingReason` but not yet emitted.
  Registration is the load-bearing half: it guarantees that when ε flips the
  emitted spelling, no escalation renders `'Unrecognized reason code'` into an
  L1 body. Flipping the emitted value is ε's edit, made together with
  repointing the consumers.

## 7. What ε repointed, and which sites keep the legacy policy (task 4648)

ε re-pointed sites. It changed one producer in one place: it narrowed
`branch_work_landed`'s evidence tier to patch-id only, so a later main commit
that merely repeats the tip's subject is no longer stamped as the task's
landing (esc-4648-5; the reason is in
`orchestrator/src/orchestrator/merge_lane/landing_evidence.py::_resolve_main_reachable_evidence`'s
docstring). Measured on task 4648's tree. Each
verdict's `LandingMethod` says which policy decided it: `patch_id` is the
non-decaying contract, while `citation` (or `content_equivalence` when
DISCOVERY's citation-miss fallback accepts) is the legacy effect-present
policy. `reported_claim` is the non-decaying contract applied to one
agent-reported commit (task 11477), and `merge_marker` is the same contract
applied to one caller-attributed commit (task 12742,
`orchestrator/src/orchestrator/merge_lane/landing_evidence.py::validate_attributed_landing`).
Both carry the Contract's reason spellings (`landed` / `no_op_landing` /
`not_landed` / `git_error`), never the legacy `ok` / `effect_absent`. The divergence below is deliberate, and each
row is pinned by a test so it cannot drift silently.

| Site (`path::symbol`) | Producer | `LandingMethod` | Ruling and why | Pinning test |
|---|---|---|---|---|
| `orchestrator/src/orchestrator/harness.py::Harness._already_landed_dispatch_gate`, ancestry arm (live tip is an ancestor of main) | `branch_work_landed` | `patch_id` | **IN**, repointed. D1 names the dispatch gate. A reject files no escalation; it is recorded as a `landing_evidence_rejected` row. | `orchestrator/tests/test_already_landed_gate_patch_id.py::TestAncestryArmDecidesByPatchId` |
| the same function, off-main-tip arm (live tip is not an ancestor of main) | `branch_work_landed` | `patch_id` | **IN**, repointed. The `branch_content_in_main` entry condition (§2, site 4) is deleted, so every live non-ancestor tip is now examined. `no_attribution` escalates; every other reject is recorded at `LandingRejectSite.already_landed_gate_off_main_tip`. A multi-commit squash landing is no longer caught (see "The squash residual" below). | `orchestrator/tests/test_already_landed_gate_patch_id.py::TestOffMainTipArmDecidesByPatchId`; the escalation is pinned by `orchestrator/tests/test_harness_already_landed_gate_wiring.py::TestAlreadyLandedDispatchGateOffMainTipArmDispositions::test_an_unattributed_landing_escalates_no_mark_done` |
| the same function, branch-deleted marker arm | `validate_attributed_landing` | `merge_marker` | **IN**, repointed by task 12742. A deleted ref leaves no live tip for `branch_work_landed` to judge, so the marker's subject match attributes and `::_patch_id_commit_verdict` judges the marker commit itself. Every reject files a `provenance_unattributed` L1 and marks nothing done. | `orchestrator/tests/test_harness_already_landed_gate_wiring.py::TestAlreadyLandedDispatchGateMarkerPath::test_the_marker_arm_decides_by_the_patch_id_commit_check`; real git: `orchestrator/tests/test_provenance_gate_integration.py::TestAlreadyLandedGateSurvivalSemantics::test_rewritten_marker_is_stamped_done_without_asking_survival`, `::TestAlreadyLandedGateSurvivalSemantics::test_empty_marker_is_refused_as_a_no_op_landing` and `::TestAlreadyLandedGateRealGitBoundaries::test_reverted_merge_marker_is_stamped_done_revert_blind` |
| `escalation/src/escalation/git_authority.py::_ancestor_arm` → `::_branch_work_landed_arm` (Tier-3.5) | `branch_work_landed` | `patch_id` | **IN**, repointed. D1 names Tier-3.5. The degeneracy guard and the `''` citation opt-out still run first. | `escalation/tests/test_git_authority.py::TestProbeLandingAncestorArmDecidesByBranchWorkLanded` |
| `escalation/src/escalation/git_authority.py::_branch_work_landed_arm` (Tier-3.5, live tip not an ancestor of main) | `branch_work_landed` | `patch_id` | **IN**, already repointed by task 4887. | `escalation/tests/test_git_authority.py::TestProbeLandingPatchIdArm` |
| `escalation/src/escalation/git_authority.py::_marker_arm` → `::_marker_verdict` (Tier-3.5) | `validate_attributed_landing` | `merge_marker` | **IN**, repointed by task 12742, for the same reason as the gate's marker arm. Its verdict renders through the live arms' mapping (`::_rendered_verdict`): `no_op_landing` and `not_landed` are `no_signal`, `git_error` is `probe_failed`. | `escalation/tests/test_git_authority.py::TestProbeLandingMarkerArmDecidesByThePatchIdCommitCheck` |
| `orchestrator/src/orchestrator/harness.py::Harness._reconcile_one_stranded` | `validate_attributed_landing` | `merge_marker` | **IN**, re-ruled in §4 and repointed by task 12742. Its ground-truth sha is judged like a marker. Every verdict is recorded as a `landing_evidence_rejected` row at `LandingRejectSite.reconcile_sweep`; a `no_op_landing` or `not_landed` reject then reverts an in-progress task to pending and leaves a blocked one untouched, and a `git_error` does neither, leaving the task for the next sweep. | `orchestrator/tests/test_reconcile_stranded.py::TestReconcileSweepDecidesByThePatchIdCommitCheck`; `orchestrator/tests/test_reconcile_stranded.py::TestReconcileOneStrandedLandingCommitCheck` |
| Coalesce re-drive, site 8: `orchestrator/src/orchestrator/merge_lane/worker.py::SpeculativeMergeWorker._redrive_coalesce_members` → `orchestrator/src/orchestrator/merge_lane/member_redrive.py::MemberRedriver._redrive_on_main` | `validate_landing_evidence` DISCOVERY | `citation` | **OUT** per §4. | `orchestrator/tests/test_merge_lane_member_redrive.py::TestOutcomes::test_the_redrive_keeps_the_citation_policy` |
| `orchestrator/src/orchestrator/workflow.py::TaskWorkflow._discovered_landing_sha` (task 4704, added after §1 was measured) | `validate_landing_evidence` DISCOVERY | `citation` | **OUT.** It is a workflow recovery guard that decides whether a fallback arm may stamp. It is neither a dispatch-gate site nor a Tier-3.5 site. | Behaviour only: `orchestrator/tests/test_workflow_recovery_landing_evidence.py`. No test pins its method. |
| `orchestrator/src/orchestrator/workflow.py::TaskWorkflow._handle_already_done_report` → `orchestrator/src/orchestrator/merge_lane/landing_evidence.py::validate_reported_landing` (task 4704) | `validate_reported_landing` | `reported_claim` | **IN**, repointed by task 11477 after gate 4501's survey. Attribution comes from the task's declarations; the effect is judged by the patch-id contract via `::_patch_id_commit_verdict`: a no-op guard on the commit's own change (`<sha>^1` to `<sha>`), then containment by ancestry on main. Survival is retired at this site with NO fallback: every attribution rule needs `<sha>^1`, so a commit that reaches the effect step always has the first parent the no-op guard measures from. Revert-blind by the non-decay invariant. | `orchestrator/tests/test_landing_evidence.py::TestReportedLandingPatchIdRealGit`; `orchestrator/tests/test_workflow_already_done.py::TestHandleAlreadyDoneReportAttribution::test_a_reported_landing_whose_lines_were_rewritten_stamps_done_with_no_l1` |

Three other facts changed under this record:

- **Tier-3.5 has moved.** Its arms now live in
  `escalation/src/escalation/git_authority.py` (task 4887), and
  `escalation/src/escalation/server.py::merge_status` only renders a
  `GitAuthorityOutcome`. §4's `merge_status` row predates that extraction.
  For the live-ref arms it is superseded by the rows above: D1 names
  Tier-3.5, and esc-4648-3 (ruling A) confirmed the repoint.
- **`branch_content_in_main` has no landing-detection caller left.** Site 4 is
  deleted. Two production callers remain:
  - `orchestrator/src/orchestrator/merge_lane/landing_evidence.py::_content_equivalence_anchor`
    (task 4862) is DISCOVERY mode's citation-miss fallback. It is part of the
    legacy policy, so it inherits each DISCOVERY caller's ruling above.
  - `orchestrator/src/orchestrator/merge_lane/unmeasured_delivery.py::_sibling_own_work`
    (task 3918) is **OUT**. It is a merge-lane sibling filter, not a
    landing-detection site.
- **`validate_landing_evidence` now has two production call expressions, down
  from seven.** Task 4648 took seven to five; task 12742 deleted its CANDIDATE
  mode (and the `candidate_sha` parameter), moving the gate's marker arm, the
  stranded sweep and `git_authority.py`'s marker arm to
  `validate_attributed_landing`. The two left are the coalesce re-drive and the
  workflow guard. The workflow guard passes `delivered_checks`; the coalesce
  re-drive, task 4497's site, does not. Tasks 5297 and 4500 should re-measure
  against two.

**The squash residual: one shape the repoint stopped catching.** The deleted
`branch_content_in_main` entry condition compared the branch's touched paths
byte-for-byte with main, so it let a SQUASH of a multi-commit branch through to
DISCOVERY, which stamped it on the citing squash commit. `branch_work_landed`
decides by per-commit patch-id containment (`git cherry`). A squash commit's
single patch-id matches none of the branch's commits, so both repointed
live-branch consumers (the gate's off-main-tip arm and Tier-3.5's
`_branch_work_landed_arm`) now answer `not_landed`. The gate records the reject
at `already_landed_gate_off_main_tip` and dispatches the task again. A
single-commit squash is still caught, because its patch-id equals the one
commit's. The residual is accepted, not overlooked. A non-decaying squash
detector, such as comparing the patch-id of the branch's combined
`merge-base..tip` range against single commits on main, would be a producer
change, and ε only re-points sites (its one producer edit, the esc-4648-5
patch-id-only narrowing above, removed a wrong attribution and added no
detector). The byte-identity check that used to catch
squashes is exactly the decay ε retires (B1). Pinned by
`orchestrator/tests/test_already_landed_gate_patch_id.py::TestOffMainTipArmDecidesByPatchId::test_a_multi_commit_squash_landing_reads_as_unlanded_and_dispatches`.

**Merge-marker arms (task 11477 item 2, resolved by task 12742).** The three
rows above now call `validate_attributed_landing`, which hands the
caller-attributed commit to `::_patch_id_commit_verdict`: its own change
against its first parent must be non-empty (an empty marker, the task-1175
shape, is `no_op_landing`), and it must be in main's history. The no-op
guard does not apply to an empty SINGLE-PARENT commit at these sites: the
stranded sweep's ground-truth sha can be the tip of a worker-rebased
fast-forward whose newest commit is an `--allow-empty` rationale commit, and
reading that tip as `no_op_landing` would revert landed work to pending, the
false negative §5 calls load-bearing. Containment alone decides such a
commit, as `commit_effect_present_in_main` did; an empty merge commit is
still `no_op_landing`. Pinned by
`orchestrator/tests/test_landing_evidence.py::TestValidateAttributedLanding::test_an_empty_rationale_tip_of_a_rebased_fast_forward_landed`.
A marker whose
lines main later rewrote or reverted now reads `landed`: D1's accepted
revert-blind residual (§5). The delivered-checks differential is gone from
these sites, because no survival reject is left for it to rescue; at the two
orchestrator sites the mark-done delivered-checks gate
(`orchestrator/src/orchestrator/harness.py::Harness._delivered_checks_block`)
still runs after an accept. The per-site reject dispositions are in the rows.

**Post-merge measure for the reported-landing site (task 11477).** The brief
asked for `effect_absent` L1s per week from this site. That count is zero by
construction, because the site no longer emits `effect_absent`. Two other
measures matter:

- **False rejects.** Count `provenance_unattributed` L1s from
  `orchestrator/src/orchestrator/workflow.py::TaskWorkflow._handle_already_done_report`
  per week, broken down by reason (`no_attribution` / `no_op_landing` /
  `not_landed`). Compare them against gate 4501's baseline: 8 `effect_absent`
  L1s in 14 days from this site.
- **False accepts.** This is the risk the change adds. Count `reported_claim`
  `found_on_main` stamps whose commit was later reverted on main. The site is
  revert-blind by the non-decay invariant, and nothing else counts these
  stamps. The only remaining guards are the mark-done delivered-checks gate
  (`orchestrator/src/orchestrator/workflow.py::TaskWorkflow._delivered_checks_block`)
  and the architect's commit-search recipe
  (`orchestrator/src/orchestrator/agents/roles.py::ALREADY_DONE_COMMIT_SEARCH`).

Task 12743, the 14-day post-landing measurement, carries both.

**Why the repoint is worth its divergence.** Cite §5, not the PRD's
95.5% / 0.04%. Effect-present's precision is ≈0.06–0.12%, but the
load-bearing argument is its **monotonic** false-negative mode: it turns a
transient miss into a permanent loss at a site whose `False` re-dispatches
landed work. The sites with no live tip to judge by `branch_work_landed` (the
two marker arms and the stranded sweep) judge their attributed commit by
`::_patch_id_commit_verdict` instead (task 12742); the sites kept on the
legacy policy sit outside D1's scope limit (§4).
