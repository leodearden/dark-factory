# `c3_field.json`

One `task_facts` reply field, and the grouping both of its renderers must
produce from it.

- `task_facts` is a C3 value: the shape is specified in
  `plans/live-task-facts-at-recall-prd.md` C3, as
  `fused-memory/src/fused_memory/server/task_facts_reply.py::task_facts_field`
  serialises it.
- `groups` is the agreed C4 grouping: each rendered line's heading, then each
  of its items in rendered order, exactly as rendered except for its quoted
  title. So an item carries its label and everything the line says about it:
  the finish on a status line, the status on the mentioned line, each
  waited-on task with its status, the reason a task could not be checked.
  Items are split on ` · `, except on the ambiguous line, whose numbers are
  joined by `, `. Titles are not part of it; cutting a title is each
  renderer's own formatting.
- `project_id` is the project the block is rendered for, so its own tasks are
  labelled by their bare id.

Three tests read it:

- `orchestrator/tests/test_live_task_status.py::TestRenderAgreesWithFusedMemory`
  renders it with the orchestrator's
  `orchestrator/src/orchestrator/agents/live_task_status.py::render_live_task_status`.
- `fused-memory/tests/middleware/test_recall_annotation.py::TestRenderAgreesWithTheOrchestrator`
  renders it with
  `fused-memory/src/fused_memory/middleware/recall_annotation.py::render_task_facts`.
- `fused-memory/tests/server/test_task_facts_reply.py::TestFixtureMatchesTheProducer`
  checks that its entries carry exactly the keys `task_facts_field` emits for
  each lookup kind, so a serialiser rename cannot leave it stale.

The two packages cannot import each other, so this file is where their
agreement is stated once. Changing it means changing both renderers, with
both in view.
