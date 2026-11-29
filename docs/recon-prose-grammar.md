# Recon prose grammar

## Purpose

This doc is the single home for the design rationale of the recon prose
grammar's clause boundaries. The grammar itself lives in
`fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py`: count
snapshots, temporal, batch-plan and proposed-resolution framing, the
task-reference grammar, clause boundaries, and the status-claim detectors
built on them. The code keeps contracts and points here as
`docs/recon-prose-grammar.md §"<heading>"`. Edit the rationale in this doc,
not in the code.

## Clause boundaries

### WIDE_CLAUSE_BOUNDARY_RE

Sentence-ish clause boundary: `;`, newline, `!`, `?`, and a `.` that is NOT
followed by a word character.

The dot's guard was added by task 3403. The original form was a bare
character class, `[.;\n!?]`, so EVERY dot ended a clause — including the dots
inside the technical tokens recon-authored prose is made of
(`dark-factory-orchestrator.yaml`, `.envrc`, `CLAUDE.md:95`, `v1.2.3`, `1.5s`,
dotted Python identifiers like `recon_prose_grammar.TASK_REF_RE`). Each such
token shattered the sentence containing it, and when the shatter fell BETWEEN
a task reference and the status marker in that same sentence, the
clause-scoped association in
`fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::find_conflicting_task_status_ids`
and
`fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::find_present_tense_completion_claim_task_ids`
returned the EMPTY SET: both detectors were silently inert on exactly the
corpus they were written for (probe memory
80d3f4c9-c334-490e-ab14-443b8aebb5c1).

The guard is RIGHT-SIDE ONLY, deliberately. A left-side lookbehind
(`(?<!\w)\.`) or a whitespace-on-both-sides rule would also stop splitting
`'done. Task'`, and that split is the precision guarantee separating these
detectors from
`fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::is_mixed_temporal_framing`
— it is what keeps `'Task 100 is done. Task 200 is still pending.'` from
firing. No capture group, either: `re.split` on a capturing pattern
interleaves the separators into the clause list, and the clause loops of
those two detectors would then read bare `'.'`/`';'` fragments as clauses.

Three residuals, accepted:

- **(i)** Clauses are now longer, so the clause-granularity caveat documented
  at
  `fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::PRESENT_TENSE_COMPLETION_RE`
  (a clause naming several ids tags ALL of them) fires more often — one
  sentence coordinating two tasks with different statuses now tags both.
  This moves these two detectors off the fail-open-on-under-firing default of
  `fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py`
  toward over-firing. Pinned by
  `fused-memory/tests/test_recon_prose_grammar.py::TestConflictingTaskStatusFraming::test_widened_clause_tags_both_coordinated_ids`
  so the trade-off stays visible.

  What bounds that over-fire is the CONSUMER SET, not any property of the
  detectors — this constant is for ALLOWLISTED consumers only. Its consumers
  inside `recon_prose_grammar.py` are:

  - `find_conflicting_task_status_ids` -> `server/tools.py`,
    `conflicting_task_status_framing_write_blocked`
  - `find_present_tense_completion_claim_task_ids` -> `server/tools.py`,
    `premature_completion_claim_write_blocked`

  Both are early-return SOFT-BLOCK write gates: a hit costs the author a
  rephrase-and-retry. No exception, no write, no data corruption.

  A consumer on a destructive or corpus-tagging path may import this only
  when its attribution does not scale with clause length; otherwise it takes
  `fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::STRICT_CLAUSE_BOUNDARY_RE`
  — the original alphabet, exported once so the divergence needs neither a
  second copy of the pattern nor a second copy of the argument.
  `services/completion_claim_gate` qualifies: it binds each completion marker
  to its one nearest ref (task 4853), so a longer clause adds candidate refs
  without adding claims. (The task 3403 review had found it importing this
  constant with clause-wide attribution, which made the bounded-blast-radius
  claim false.) Every out-of-module importer must show its fail-safe
  direction, and is held to the AST allowlist in
  `fused-memory/tests/test_recon_prose_grammar.py::TestClauseSplitRe::test_clause_split_re_has_no_out_of_module_consumers`.
- **(ii)** `'e.g.'` / `'i.e.'` still split at their SECOND dot (the
  right-side-only rule). Harmless — that is a genuine phrase boundary, not a
  break between a ref and its status.
- **(iii)** A missing-space sentence boundary (`'done.Task'`) no longer
  splits; rare in LLM prose, and the direction is the same over-firing as
  (i).

### STRICT_CLAUSE_BOUNDARY_RE

The ORIGINAL, pre-task-3403 clause alphabet: the fail-safe-STRICT variant, for
the consumers that must NOT track `WIDE_CLAUSE_BOUNDARY_RE`'s widening. This is
the canonical home of that divergence rationale — importers carry a one-line
pointer here plus their own path-specific consequence, and nothing else.
(Hoisted next to
`fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::STRICT_CLAUSE_BOUNDARY_RE`
by the task 3403 review, which found the same ~20-line argument written out
twice, next to two byte-identical copies of this pattern: free to drift apart,
and needing every future fix applied twice.)

WHY A SECOND CONSTANT RATHER THAN JUST `WIDE_CLAUSE_BOUNDARY_RE`:

`fused-memory/src/fused_memory/reconciliation/recon_prose_grammar.py::WIDE_CLAUSE_BOUNDARY_RE`
scopes a task-ref-to-status association read by
`find_conflicting_task_status_ids` /
`find_present_tense_completion_claim_task_ids`, both of which feed
early-return SOFT-BLOCK write gates in `server/tools.py`. A LONGER clause there
costs the author a rephrase-and-retry and nothing else, so trading a little
precision for the recall win of not shattering dotted technical tokens is the
right trade.

A consumer on a DESTRUCTIVE or DURABLE-TAGGING path inverts that arithmetic: a
longer clause absorbs more incidental material into a decision that does NOT
self-heal on the next cycle — a retired Graphiti edge, an episode permanently
tagged as contradicted, an operator escalation already sitting in the human
queue. For those the original narrow alphabet is the fail-safe choice, even
though it re-imports the dotted-token shatter as an accepted recall loss.

Two consumers meet that test today; each states its own consequence at its
point of use rather than repeating the argument above:

- `reconciliation/status_snapshot_extraction.py::_list_segment` — closes a
  segment from which BARE DIGITS are harvested as task ids, ending in
  `memory_service.update_edge(invalid_at=...)`
- `middleware/dependency_direction_check.extract_dependency_assertions` —
  scopes a dependency-direction assertion that can end in a retired edge

A THIRD importer must first show the same fail-safe direction. Wanting the
WIDENING instead means joining `WIDE_CLAUSE_BOUNDARY_RE`'s allowlist (residual
(i) in §"WIDE_CLAUSE_BOUNDARY_RE") — that is a design conversation, not an
import.
