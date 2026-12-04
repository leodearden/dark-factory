# Start a task on top of finished work that is waiting to merge

**Status: design choices ruled by Leo on 2026-12-02 and 2026-12-03 (section 6); not decomposed.** Written in `/prd`
author mode. It replaces the unbuilt half of `plans/early-start-on-predecessor-branch-prd.md` ("the early-start
plan") and reuses its built half. Section 13 says what happens to that plan's tasks. A first draft was attacked by
a critic, which found ten answer-changing faults; this text folds them in (section 15).

**Code anchors** verified against main `ab4379de20` (2026-12-03) by a design scout and re-read by the critic. Main
moves fast: every anchor is a symbol, not a line; re-locate at implementation time.

**Evidence.** `plans/lock-handoff-study-2026-11-12/wider-2026-12-02/` (untracked study directory): `FINDINGS.md`
(corrected findings and rulings), `EVIDENCE.md` (measurements), `replay2/RESULTS.md` and `replay2/DIAG.md` (a trace
replay with a merge-queue model). Windows: measurements 2026-11-15 to 2026-12-02; replay 2026-11-15 to 2026-11-29.
The replay is good for direction, not size. Every gain figure below is a **projection**.

## 1. Terms

- **Slot.** One of the `max_concurrent_tasks` places a started task occupies (36) until its merge has landed.
- **File and lock key.** A task declares files; the scheduler locks one key per file. A key has a **holder limit**:
  1 for almost every file, 2 for `harness.py`, `workflow.py` and `config.py`, 99 for three generated count files,
  and no limit for documentation.
- **Hub file.** One of the handful of files most tasks declare. A **wide task** declares 8 or more files.
- **Pin.** A task the operator, or the starvation watchdog, has put ahead of the ranked order. The first pinned task
  that is blocked on files gets a **reservation**: its files are set aside so that nobody else takes them.
- **Train.** A declared group of tasks that lands as one merge request. Off in this project.
- **Delivered check.** A check a task carries that says what it must have delivered (a pattern in a file, a path,
  a script); a task that depends on it is started only when the check passes.
- **Milestone.** A date or delay a task carries; it is started only after that.
- **Merge entry.** The point in a task's workflow, after review, where it prepares and submits its merge request.
- **Round.** One pass of the merge queue: it picks requests, verifies them together and lands those that pass.
- **Attempt.** One run of a task from a start until its slot ends (section 5.2). A task that goes back to `pending`
  and starts again is a new attempt.
- **Sealed.** An attempt that has finished its work and is not changing its branch: it has a live, unresolved merge
  request, or it is waiting at merge entry with nothing to repair (section 5.2).
- **Writer.** Any holder that is not sealed.
- **Start on queued work.** Starting a pending task although some of its files are held, because every holder that
  would refuse it is sealed. Its branch starts from main plus those holders' branch tips.
- **Built on; edge.** Task N is built on attempt S when N's base contains S's branch tip. Each such link is an
  edge. A `lock` edge means N only shares a file with S. A `dependency` edge means S is an unfinished dependency
  of N.
- **Base.** The commit a task's branch starts from. For a start on queued work it is a commit made for the purpose:
  main merged with the tips of everything the task is built on.
- **Stack-base ledger.** The existing durable record of which commit a branch was started on
  (`orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger`).
- **Own commits.** The commits on a task's branch above its base.
- **Re-stack.** Replaying a task's own commits onto a fresh base (existing:
  `orchestrator/src/orchestrator/branch_stack.py::restack_own_delta`).
- **Settle.** What a task built on other work does at merge entry before it may submit (section 5.6).
- **Place in line.** The merge queue's order of service. A request carries a **first-enqueue time** that is stored
  on the task and survives a resubmission.
- **Known bad.** A submission whose merge request came back failed (a conflict, a red verify, a block) and that has
  not been submitted again.
- **Drops out.** An attempt ends without its work having landed: cancelled, blocked, deferred, sent back to
  `pending`, or cut off by a restart.
- **Requeue that does not count.** A task going back to `pending` without the event counting toward its retry limit
  or the no-progress alert.
- **Re-cut.** The existing operation that parks a task's branch, plan and agent session and cuts a fresh branch
  from main (`orchestrator/src/orchestrator/recut_ruling.py`).
- **Warm pool.** Pre-built worktrees a project keeps so that a new task does not start with a cold build.

## 2. Goal

How soon a task starts should depend on its priority, not on how many files it declares. Leo's wording, 2026-12-02:
"The (probably unobtainable) ideal is that tasks are scheduled according to priority, with no file locks width
impact (wide vs narrow makes no difference to how soon a task runs). Simply moving closer to that and bounding the
starvation would be acceptable."

This plan moves toward that by removing the main reason a wide task cannot start: files held by work that is
finished and only waiting to land.

What the operator sees when this is on:

1. An event `early_start_dispatched` naming the task, every attempt it is built on with the kind of each edge, the
   base commit and main's tip at that moment.
2. In the scheduler state, each file with its writers and its sealed holders listed separately, and each started
   task with what it is built on. The list of what blocks a waiting task says, for each blocker, whether it is a
   writer or sealed.
3. An event `early_start_settled` when such a task has replayed its own commits onto main: for each edge, whether
   that work landed as built on, landed changed, or was cut; how often the task re-stacked; how long it waited at
   merge entry; whether a conflict was resolved and a verify re-run. Then the task's ordinary merge request.
4. `early_start_base_refused` when a start is abandoned because no base could be built, with the reason and the
   tips; `early_start_returned` when a task goes back to `pending` because a dependency it was built on dropped
   out.
5. A committed report of the wait from ready to first start by priority and by declared-file count, read from the
   event store.

**Size of the gain** (replay, section 3). Of 50 wide high-priority tasks already starved at the start of the replay
window, 38 start within 13.5 days against 24 today, under the rule Leo chose for reopened work (section 6, choice
4); 43 without that wait. High and critical tasks unstarted after 7 days fall from 40.5 to 16.5. The cost falls on
low-priority starts, which Leo ruled is the intended trade.

**Not in the goal.**

- *A bound on the longest wait.* After this change the long waits that remain are tasks whose files keep being
  taken by new writers. Nothing here guarantees those tasks a start (section 12).
- *More landings.* The merge queue sets landings; raising its rate is other work (ruled out of scope 2026-12-02).

## 3. Background: what happens today

A task starts only when every file it declares is below its holder limit, takes them all at once, and holds each
until its merge has landed. It keeps its slot for the same span.

| Measured, 2026-11-15 to 2026-12-02 | |
|---|---|
| Share of landed hold-hours on the 17 hub files that is merge-queue wait | 67.6% |
| Share that falls after the holder's last commit to that file | 84.8% |
| Mean landed hold on a hub file; the part before the merge request is queued | 12.6 h; about 4.1 h |
| Tasks holding a slot since 2026-11-22: waiting in the merge queue; working | 14.7; 5.0 |
| Wide high-priority tasks ready and waiting 72 hours or more (2026-12-02) | 64 |
| Share of time all of such a task's files are free at once (median, last 7 days) | 1.9% |
| The same share if a holder with a queued merge request did not block (a static upper bound) | 47.6% |
| Queued tasks such a task would build on directly (median; 90th percentile) | 3; 4 to 6 |
| Landings that went back to work or re-queued after first queueing | 16.1% |

So the all-files-free rule decides who starts, and it decides by what happens to fit between the holds of finished
work. Every remedy tried before this one reserved files for the waiting task, which idles a file that is scarce only
because finished work sits on it; each cost throughput in replay, and Leo ruled reservations for starved tasks out
on 2026-12-01.

Replay of the fortnight 2026-11-15 to 2026-11-29 with a merge-queue model (8 seeds; the last two rows 4 seeds):

| Arm | Starved set started (of 50) | High or critical unstarted after 7 days | Wide-to-narrow median wait, high priority |
|---|---|---|---|
| Today | 24 | 40.5 | about 20 |
| Start on queued work; served at the next round after what it was built on | 43 | 10.5 | about 3 |
| The same, and it may not land before reopened work it was built on has landed again (choice 4) | 38 | 16.5 | not computed |
| The first arm with a start refused when no clean base can be built | about 43 | about 10 | not computed |

Costs the replay shows for the arm of choice 4: repairs after a base changed rise from 10.8 to 62.8 per 13.5 days;
the worst wait in the merge queue of a request that holds no wanted file rises from 44 to 95 hours; landings per
day show no detectable change over the first ten days of the window (the last four days are distorted in every
arm, where this arm reads -3.2 a day).

What the replay leaves out: machine load (about 1.8 more tasks working at once, 38% more working task-hours), agent
tokens, and breakage that merges cleanly but fails verify. The 14-day gate (section 9) reads each of them.

What remains after this change, by share of wait-hours of high or critical tasks still waiting over 72 hours: a
writer at a file's limit 72% (half of those writers took the file under 6 hours earlier), no free slot 18%, the head
pin's reservation 8.5%.

## 4. Rulings this plan stands on

1. **Locks stay held until the merge lands; the next holder builds on the merged result** (Leo, 2026-11-12). Kept:
   nothing is released early, and a task built on other work lands only after that work has landed or dropped out,
   with its own commits replayed onto what actually landed.
2. **A task may start on finished work that is waiting to merge, "regardless of whether it depends on the waiting
   work"** (Leo, 2026-12-02).
3. **Priority, not file count, should decide how soon a task runs; wide high-priority tasks taking starts from
   narrow lower-priority ones is the intended trade** (Leo, 2026-12-02).
4. **A task must never block the task it depends on** (Leo, 2026-11-15).
5. **No reservation for starved tasks** (Leo, 2026-12-01). Nothing here reserves.
6. **Deadlock between waiting tasks must be impossible by construction** (Leo, 2026-10-30, ruled for reservations;
   applied here to the waits of section 5.6).
7. **Price a restriction before adopting it; design away human attention** (Leo, 2026-11-16 and 2026-11-17). This
   plan adds no cap on how many attempts a task may be built on; the gates report the sizes.
8. **Pins are for prioritisation, not a workaround for wide tasks** (Leo, 2026-12-02). Pins are unchanged.
9. **Task 10474** (the landed question and the pausing replay, section 10): Leo ruled on 2026-12-03 that when this
   plan is decomposed its dependency on the first `git_ops.py` split task (11411) is removed and this plan's chain
   is pinned, task 10474 included.

## 5. Sketch of approach

### 5.1 One count rule

A key's holder limit counts **writers**. One helper answers "who counts against this request on this key", and
every place that asks uses it: the start, a widening, the restore of a hold at start-up, the reservation gate, the
list of blockers shown to the operator, and the estimate of when a blocked task's files will free.

| The holder is | A start, or a widening | Restore at start-up of a recovered merge request | The reservation gate |
|---|---|---|---|
| a writer with no link to the requester | counts | counts | counts |
| a sealed attempt the requester is built on | does not count | n/a | does not count |
| a sealed attempt the requester is not built on | **refuses** the key (the requester must be built on every sealed holder of a key it takes; see below for when it cannot be) | does not count: the requester is itself sealed | does not count |
| an attempt built on the requester (the requester was reopened beside it) | does not count | does not count | does not count |
| a task that depends on the requester | does not count (ruling 4) | does not count | does not count |

- A requester **cannot** be built on a sealed holder that is a train, or whose own edges lead back to the
  requester's task (section 5.3). Such a holder refuses the key until it has landed or dropped out.
- A key can have more writers than its limit only in the last two rows: a reopened attempt beside what was built
  on it, and a dependency beside its dependent.
- The second and third rows concern keys that can refuse: a holder limit below `max_concurrent_tasks`. On every
  other key (documentation, the count files) a sealed holder is simply not counted and nothing is built on it, as
  today.
- The columns are chosen by what the requester is, not by the call site: a requester that is itself sealed (a
  recovered request today; a restored task of `plans/resume-interrupted-tasks-prd.md` later) uses the middle
  column.
- A reservation keeps its owner one place on its key, as today, and refuses whoever would take that place. The one
  change in that gate: where it counts holders against a limit above 1, it counts writers, so a sealed holder takes
  no place from the owner (row 12). On a one-holder key a reservation admits no new occupant, as today.
- "Depends on" follows unfinished dependencies through any number of steps.
- The lock table is handed three synchronous answers: the state of an attempt (section 5.2); whether one task
  depends on another, answered from the task records the scheduler holds for the current pass, and at start-up
  from the task tree loaded for the restore; and whether the switch is on.
- A member of a train is never started on queued work.

**With `early_start.enabled` off, no edge is created and a task without an edge is treated exactly as today:** no
attempt is reported sealed to the count, the dependent row is not applied, and the helper reduces to today's
count. A task that already has edges when the switch goes off finishes under section 5.6, and its edges keep
counting as in the table until its attempt ends. The register of section 5.2 keeps running whatever the switch
says.

This replaces the early-start plan's pair rule (a predecessor and its one dependent do not count each other on a
one-holder key).

### 5.2 Attempts, and who is sealed

A small in-memory register of attempts, in a module of its own, is the one place that knows the state of every
holder. It answers without waiting.

- An attempt is created when a task is claimed for a start, when a hold is restored for a recovered merge request
  at start-up, and when a merge request is submitted for a task that holds files and has no running workflow (a
  hand carry, once task 10214 gives such a task its files). It has an identity that no later attempt of the same
  task shares.
- The register stores states; the lock table stores edges. Whether a waiting task's edges are "in order" is
  computed by the settle, which tells the register "sealed" or "working".
- Its state is one of:
  - **working**: from the claim; again when its merge request is answered failed; and while it settles, re-stacks
    or verifies at merge entry;
  - **sealed**: while it has a live entry in the registry of merge requests
    (`orchestrator/src/orchestrator/merge_lane/types.py::InFlightMergeRegistry`), or while it waits at merge entry
    with every edge **in order**: each built-on attempt is sealed and has not been submitted again since this
    attempt was built on it;
  - **ended**: its slot has ended, or, for an attempt with no workflow, its request was answered.
- An ended attempt has **landed** or **dropped out**; that is asked of git (section 5.6), not of the register.
- **Live** means not ended.
- It also records, for each attempt, that it "left sealed and became sealed again" (a re-submission), which is the
  trigger of section 5.6.

A train is never sealed. The merge queue may rewrite a sealed branch's tip without the task doing anything (its
mechanical rebase of a queued branch); that changes no state here and is met at the settle as "landed, changed".

### 5.3 What a task is built on

At a start, the task is built on:

- every sealed holder of any key it takes, except keys that can never refuse anyone (no holder limit, or a limit
  of at least `max_concurrent_tasks`);
- every unfinished dependency. A task with unfinished dependencies is startable only when **all** of them are
  sealed (any number, any depth), each carries no delivered check of the `script` kind, and each one's delivered
  checks pass when evaluated at its branch tip. The task must be an ordinary code task with no milestone.

It is built on all of them even where the ordinary count would have let it in beside a sealed holder (a two-holder
key with room): one definition, and the task then sees that holder's changes.

**Never built on:** a sealed attempt whose own edges, followed through the attempts it is built on, name the
requester's task. (Otherwise a task that dropped out and starts again could be built on a task that still carries
the commits of its earlier attempt, and lose them.) If that holder depends on the requester it does not count
(5.1); otherwise it refuses the key.

An edge is created only at a start, and only to attempts that are sealed at that moment. A sealed attempt was
claimed before the task that builds on it. A re-stack adds no edge. So every edge points from a later attempt to
an earlier one, and **the graph of edges has no cycle**. Every wait in this plan is a wait on an edge to a live
attempt, so no set of tasks can wait on each other (ruling 6).

Where the edges live. The lock table holds the edges of live attempts. The durable copy `(task, tip, kind)` is
written by the base builder when it makes a base, keyed by that base commit, in the ledger's own namespace. Which
base a branch stands on stays the ledger's existing record, written by the existing code: when the worktree is
made, and after a re-stack's replay. So a branch's edges are read as "the edges of its recorded base". The launch
(5.5) fails if what it reads back differs from what the claim decided. After a restart the ledger is the only
copy. The mark on the task says only that a record exists.

### 5.4 Selection and the claim

The ordinary pass chooses, in today's order: pins first, then the ranked list. There is no separate selection and no
side condition on tier: a higher-ranked task that needs the same files is tried first and can itself be built on the
same sealed work.

The claim is one uninterrupted step with no git in it
(`orchestrator/src/orchestrator/scheduler.py::Scheduler._claim`, used by the pin phase and the ranked phase):
compute what the task would be built on from the lock table and the register; apply the count rule; take the keys;
record the edges; create the attempt. If nothing it takes is held by a sealed attempt and it has no unfinished
dependency, this is an ordinary start, unchanged.

- The harness has a slot in hand before the pass runs (task 8480), so a start on queued work takes an ordinary slot
  and waits for one like any start.
- The checks that run again after the claim's wait (`Scheduler._confirm_claim`, the dispatch gates) and the list of
  candidates treat a sealed dependency as satisfied for this purpose. The clean-up of reservations and of pins
  keeps today's dependency answer.
- A sealed dependency's delivered checks need git. They are evaluated in a read step of the pass, before any
  claim, and kept by (task, tip) for the life of the process.
- A pin blocked only by sealed holders starts. A pin blocked by a writer reserves as today.
- **Widening.** When a running task's plan adds a file that only sealed attempts hold, today's refusal sends it
  back to `pending`. That stays, as a requeue that does not count; the next pass starts it on queued work and the
  existing reuse routes re-stack its commits. A widening during implementation takes free keys only and never
  requeues, as today; a key with a sealed holder is not free. Nothing is re-stacked inside a running workflow
  outside the settle.
- **Storm escape.** A task that goes back to `pending` without a count (an abandoned start, a widening, a return)
  `early_start.requeue_streak_alert` times in a row is offered only ordinary starts until it next starts, and one
  escalation says so. If `early_start.refusal_streak_pause` starts on queued work in a row, across tasks, are
  abandoned for a fault (a failed git read, a failed ledger write or read-back), the feature pauses itself,
  emits `early_start_paused` and raises one escalation; it resumes when the operator switches it off and on, or at
  a restart. Refusals that are expected (tips that do not merge together, an attempt no longer sealed, a replay
  that would conflict) do not count toward the pause.

### 5.5 The base and the launch

After the claim, before the workflow's worktree is made, and never on the event loop. The steps live in a module of
their own; `harness.py` and `workflow.py` call it.

1. Read each built-on attempt's branch tip, with the check that its worktree is clean and its head is that tip, and
   that the attempt is still sealed.
2. Build the base in the object store: main merged with the tips, oldest first-enqueue time first and task id
   second, without touching any worktree (`git merge-tree --write-tree` and `git commit-tree`, which the landed
   re-stack trial already uses).
3. Write the edges, keyed by the base commit, and read them back (5.3).
4. For a task that already has a branch (a later start, section 5.8): try the replay of its own commits onto the
   base in the object store first, without moving anything (the existing trial,
   `orchestrator/src/orchestrator/branch_stack.py::restack_trial`). Its own commits are cut at the base the ledger
   records for the branch **now**, the old one.
5. Make the worktree at the base through the existing stack input of
   `orchestrator/src/orchestrator/git_ops.py::GitOps.create_worktree` (it accepts any commit, and records the
   branch's base itself), from the warm pool where the project has one. For a task that already has a branch the
   existing reuse routes re-stack its own commits and record the new base after the replay.
6. Read back the branch's recorded base and that base's edges, write the mark on the task and emit
   `early_start_dispatched`.

If a tip cannot be read, a worktree is dirty, an attempt is no longer sealed, the tips do not merge together, the
trial replay conflicts, or a ledger write or read-back fails, the start is **abandoned**: `pending` is written
before the keys are released, it is a requeue that does not count, and `early_start_base_refused` carries the
reason and the tips. A refusal about content (tips that do not merge, a replay that would conflict) is remembered
for those tips, the task's own included, and the scheduler does not offer that start again until one of the
attempts changes state. A refusal that can pass by itself (an unreadable tip, a dirty worktree) is retried after
`early_start.settle_poll_secs`. After a restart every remembered refusal is tried once more.

The agent's brief for such a task names the unmerged work its base contains and says: a failure in code you did not
change may belong to that work; report it, do not repair it.

### 5.6 The settle: from finished to submitted

A task whose ledger record names an edge does this in its merge phase
(`orchestrator/src/orchestrator/workflow.py::TaskWorkflow._run_merge_phase`). The logic lives in a module of its
own with thin call sites.

**At the very top of the merge phase:** stamp the first-enqueue time
(`TaskWorkflow._stamp_first_merge_enqueue`; it is written once and kept). While the record names an edge, every
step of the merge phase that can close the task or move its branch is skipped: "already on main", "nothing left to
merge", the recovery and unmergeable-branch steps, and the rebase onto main.

**After the gating escalations have been handled** (a task that still has one is not finished and is not sealed):

1. **Ask of each edge: where is that work?** Asked of the register and of git (the four-valued landed question of
   task 10474, asked per tip):
   - **landed as built on**: the tip is contained in main;
   - **landed, changed**: the work reached main by a later submission or a re-applied landing;
   - **live**: the attempt has not ended;
   - **dropped out**: the attempt has ended and its work is not on main;
   - **unknown**: git failed. Never an answer; ask again after `early_start.settle_poll_secs`.
   The answers are tried in that order: work that is on main has landed, even if its attempt has not ended yet.
2. **Act on the answers,** then ask again whenever the register reports a change, and at least every
   `settle_poll_secs`:
   - *a live edge whose attempt is working* (repairing after a failed answer, which makes it known bad; or
     settling, re-stacking, or debugging a red verify of its own): wait. The task is not sealed while any edge is
     in this state;
   - *a live edge whose attempt is sealed and has been submitted again since this task was built on it:* if its
     tip is the one recorded, nothing to do. Otherwise re-stack: build a fresh base from main and the current tips
     of every edge that is still live, replay the task's own commits onto it, run the task verify, and start again
     at 1. The task is working while it does this. An edge to a task that was itself waiting at merge entry always
     costs one such re-stack, because that task's own settle rewrites its branch before it submits;
   - *a dropped-out `lock` edge:* cut it. If other edges are still live, re-stack without it; otherwise go to 3;
   - *a dropped-out `dependency` edge:* the task returns to `pending` (a requeue that does not count), its work and
     its ledger record kept, with `early_start_returned`. A later start follows section 5.8;
   - *a live edge in order:* wait for it to land. With every edge in order the task is **sealed**, and others may
     be built on it. The first time, it emits `early_start_waiting` naming the attempts it waits on.
   The wait holds the slot and the files. Its owners are the live attempts it waits on, named in the runtime state.
   After `early_start.merge_entry_alert_secs` one escalation names them; it stays open while the wait lasts and is
   closed when the wait ends. After `early_start.unknown_streak_alert` unknown answers in a row, one escalation.
   Neither is a gating escalation.
3. **When no edge is live or unknown:** commit any uncommitted work; replay the task's own commits onto main
   (always: the base is a commit made for the purpose and is never on main). A conflict leaves the replay paused
   at the conflicting commit (the pausing replay of task 10474); the merge-conflict agent runs in the task's slot
   under its existing attempt limit, with the brief for this case (resolve the paused replay and continue it; never
   merge main in and never rebase the whole branch). Afterwards the workflow checks that the branch's own work
   starts at main and that no replay is in progress, and only then drops the ledger record. If the agent cannot
   resolve the conflict, or the check fails, the replay is aborted and the task is blocked with an escalation that
   names the conflict.
4. **Verify once more, unless** every edge landed as built on, none was cut, and no conflict was resolved. No
   second review.
5. **A red verify** (here, or after a re-stack in step 2). The task does not submit. Its workflow goes back from
   the merge phase to the loop every task runs when its verify is red before review: the same debug rounds, the
   same attempt budget, review of what the debugger changed, and the same block with an escalation when the budget
   is spent. Today the merge phase has no way back to that loop (a red re-verify after its rebase is submitted
   anyway); the task that builds the settle builds that way back, for tasks with a record or just settled only.
   Meanwhile the task is working, not sealed; its record stays as it is; its first-enqueue time is kept.
6. **Then the merge phase runs from its top as for any task.** The branch starts at main and has no record: to the
   merge queue it is any other request.

A task never submits a merge request while its ledger record names an edge. The merge queue's own un-stack of a
stacked branch stays as a backstop; its `blocked` answer for such a branch is recognised by the workflow and routed
to step 3.

**Liveness.** A task waits only on live attempts that were claimed before it. Each of those lands, is submitted
again, or ends, under its own retry limits, and each of the three moves the waiting task forward. An attempt with
no workflow (a recovered or hand-carried request) ends when its request is answered. So a task built on other work
can be stuck only while something it is built on is stuck (Leo, 2026-12-03), and the escalation names it.

### 5.7 The place in line

Leo ruled that a task built on other work keeps its place in the merge queue from the moment it finishes
(choice 3). Today the stored first-enqueue time orders a request only against requests that touch the same files;
a request joins its lane's buffer at the back
(`orchestrator/src/orchestrator/merge_lane/intake_buffers.py::MergeIntake.buffer_owned_request`). So one change in
the merge queue is needed: **a request submitted by a settle joins the buffer at the position of its first-enqueue
time**, the rule the queue already applies to a request moved between lanes
(`MergeIntake._rebucket_relaned_requests`). The request says so in a field of its own. Every other arrival joins at
the back as today: an ordinary submission, a resubmission, and every request the merge worker puts back. The
requests already picked for the running round are not reordered. A re-cut clears the stored first-enqueue time, so
a task whose branch was cut afresh does not carry an old place.

Without this change a settled request joins at the back, which is a different and worse arm of the replay: 42.0
landings a day against 45.3, 55 fewer starts in 13.5 days, and 46 more tasks of all priorities unstarted after 7
days. So the task that turns the default on waits for this one (section 9).

### 5.8 While it runs; a later start; a restart

While a task built on other work is planning, implementing, verifying or in review, nothing reacts to what it was
built on. It is never stopped. It learns of changes at merge entry. Anywhere in its workflow, a step that would
rebase the whole branch onto main replays only the task's own commits while the ledger has a record for the
branch.

When a sealed attempt's merge fails and its workflow goes back to repair it, it is a writer again beside the tasks
built on it. Two tasks then edit the same file from bases that differ. The task built on it lands after it, on its
repaired content (5.6).

**A later start of a task that already has a branch with a ledger record.** The claim computes what it is built on
afresh, as for any start, and the launch re-stacks its own commits onto the new base (or onto main when the set is
empty). Before that, for each `dependency` edge in the old record:

- its work is on main, or its task is sealed: nothing more; the new base covers it;
- its task is unfinished and not sealed: the task is not startable (5.3) and waits;
- its work will never land (the dependency was cancelled, or marked done without a landing): the automatic re-cut
  of the early-start plan. The branch, the plan and the agent session are parked, the record and the mark are
  dropped, and a fresh branch is cut from main;
- unknown: back to `pending` at once as a requeue that does not count.

A `lock` edge in the old record needs no question: if that work is still sealed the new base contains it, and if
not, the re-stack leaves it out.

If the trial replay of 5.5 conflicts, that start is abandoned and remembered. The task can still take an ordinary
start when its files are free of writers and of sealed holders; if its replay onto main conflicts there, the
workflow continues on the old base with the record in place, as today, and the settle resolves the conflict
(5.6, step 3).

**A restart.** A task that was working, or waiting at merge entry, goes back to `pending` with its branch, record
and mark, and takes the path above; a request that was queued when it stopped is recovered and is sealed, so the
common case is that the task is built on it again. The restore of holds for recovered requests
(`orchestrator/src/orchestrator/recovered_merge_holds.py`) goes through the count rule, so two recovered requests
that hold the same one-holder key both get it back (today the second is refused, and the key is then free to an
ordinary start on main).

Restart dispositions (the invariant "scheduling state survives a restart", INV-15). Each "dropped" row is declared
by the task named, in the way that invariant requires, and noted on the scheduler restart-state gate (task 11063):

| State | Disposition |
|---|---|
| Edges | restored from the stack-base ledger |
| First-enqueue time | restored from the task's retry ledger (as today) |
| Attempts | rebuilt: one per restored hold of a recovered request; every other attempt has ended |
| "Waiting at merge entry" and its escalation | dropped (task T6): the task starts again and the escalation is closed at start-up |
| Delivered checks at a tip | dropped (task T4): evaluated again |
| Remembered base refusals; streak counts | dropped (tasks T4 and T5): the set is tried once more, the streak starts again |

## 6. Design choices (ruled by Leo)

1. **The new plan replaces the unbuilt half of the early-start plan** (2026-12-03).
2. **Ordinary slot** (2026-12-03). Every start on queued work takes one of the 36 slots, and the slot count stays
   the ceiling on work in flight. This changes the ruling of 2026-11-16 that a dependent runs in its predecessor's
   idle slot; the borrowed-slot code is removed.
3. **The merge queue: keep the place in line now; landing in the same batch later** (2026-12-03: "Now: keep place.
   After merge-queue batching: Same batch landing"). Keeping the place needs the one merge-queue change of section
   5.7; the earlier statement that it needs none was wrong. A gate authors the same-batch form once the
   merge-queue batching work has landed (section 9).
4. **Reopened work** (Leo's rule, 2026-12-03): "Whenever a base task fails verify any pending merges for successor
   tasks are held back from merge verify until they've rebased on a not-known-bad base, selected as follows:
   Whenever the base task re-submits to the merge queue (eg: because it failed merge verify and went back to fix)
   the successor task rebases on the new submission (and submits that as soon as it's ready). Whenever the base
   task is cancelled or otherwise drops out then the successor rebases on main (and submits that as soon as it's
   ready). The successor task cannot be stuck so long as the task base is not stuck." Section 5.6 is that rule,
   read as follows; each point is a place where the text had to choose:
   - "submits as soon as it's ready" means: is ready, keeps its place, and submits when the work it is built on
     has landed (choice 3);
   - "re-submits" is the register's "left sealed and became sealed again". A queue-side rewrite of an unchanged
     submission triggers nothing;
   - a base that drops out and later starts again is a new attempt. The successor has rebased on main by then and
     does not wait for it;
   - the rule was given for a task that only shares a file. A task that **depends** on work that drops out cannot
     rebase on main without it; it goes back to `pending` with its work kept (section 5.6).
5. **The overdue-task valve is deferred** (2026-12-03). A task past a wait threshold starting beside a writer was
   the only arm that shortened the longest waits in replay; it is not built here. The 14-day gate reports what it
   would need.
6. **Roll-out** follows the early-start plan's choice 7 (Leo, 2026-11-16: enabled by default). `early_start.enabled`
   stays off in the code until the task that turns it on. A merged change is in use only once the fleet runs it,
   so a deployment task follows and the gates count from the deployment.

Changed rulings of 2026-11-16, for the record: the idle slot; the narrowed tier condition (the ordinary order now
decides); one dependent per predecessor (now any number); stopping a running dependent when its predecessor does
not land (it now returns to `pending` at merge entry, and never blocks its dependency, by 5.1); the self-pause
after a streak of stops (replaced by the storm escape of 5.4). Kept: the dependent submits only after its
predecessor has landed; delivered checks evaluated at the tip; a later start re-stacks; one more verify unless
landed as built on; a restart is an ordinary wait.

## 7. Contract

Names are for the architect; the rules are fixed. New logic goes in modules of its own (the register, the base
builder, the launch, the settle); `harness.py` (19,698 lines) and `workflow.py` (20,487 lines) get call sites, not
bodies (`docs/code-quality.md`: files make internal sense in isolation; no file too large).

**Attempt register** (new module): `create(task, origin) -> attempt`; `state(attempt) -> working | sealed |
ended`; `current(task) -> attempt | none`; `resubmitted_since(attempt, moment) -> bool`; transitions driven by the
claim, the registry of merge requests, the settle and the end of a slot; a change notification the settle awaits.

**Lock table** (`orchestrator/src/orchestrator/lock_table.py`): edges `(attempt, built_on_attempt, kind)` replace
the one-to-one `SuccessorRelation` and `_check_declarable`; the count helper of 5.1 replaces
`_holders_counted_against` and is the only counter, used also by `_iter_blocking_park_owners`,
`Scheduler.restore_hold` and the blockers view; an acquire names what the requester is built on, all or nothing;
release drops the attempt's edges. Injected: the attempt state, `depends_on(a, b)`, the switch.

**Ledger** (`branch_stack.py::StackBaseLedger`): the branch-to-base record is unchanged and is written only by the
code that writes it today. New beside it: the edges `(task, tip, kind)` of a base, keyed by the base commit,
written once when the base is made and pruned when no branch records that base; a read tells "no record" from
"cannot read". No task of this plan edits `git_ops.py`.

**Base builder** (new module): `build_base(main, tips) -> commit | refusal(reason, tips)`, object store only,
asynchronous; it writes the edges of the base it makes.

**Scheduler** (`scheduler.py`): the claim; the dependency answer of
`orchestrator/src/orchestrator/dependency_verdict.py` widened from exactly one waiting predecessor to "every
unfinished dependency is sealed"; remembered refusals keyed by the set of attempts; streak counts; the state
snapshot keeps `successor_of` and gains `built_on` (task to list) and, per key, writers and sealed holders; the
blockers in `pin_blocked` and `starvation_detected` say writer or sealed.

**Merge queue** (`merge_lane/types.py`, `merge_lane/intake_buffers.py`): one field on the request saying it was
submitted by a settle, and the insertion rule of 5.7 for such a request. Nothing else in the merge queue changes.

**Workflow** (`workflow.py`): the way back from the merge phase to the verify-and-debug loop (5.6, step 5); the
replay of own commits in place of any whole-branch rebase while a record exists (5.8).

**Events** (`orchestrator/src/orchestrator/event_store.py`): `early_start_dispatched` (edges, base, main tip),
`early_start_base_refused` (reason, tips), `early_start_waiting` (the attempts waited on), `early_start_settled`
(per edge: outcome; `restacks`; `waited_secs`; `conflict_resolved`; `verify_rerun`), `early_start_returned` (the
dependency), `early_start_paused` (the streak); `lock_acquired` carries `built_on`.

**Configuration** (the existing `early_start` group): `enabled` (off until the task that turns it on),
`merge_entry_alert_secs`, `settle_poll_secs`, `unknown_streak_alert`, `requeue_streak_alert`,
`refusal_streak_pause`. Keys that served only the removed selection and stop are removed with them.

Invariants:

1. A key never has more writers than its limit, except writers linked by an edge or by a dependency (5.1).
2. On a key that can refuse, a task holds it beside sealed holders only if it is built on all of them, or is
   itself sealed.
3. Every edge points from a later-claimed attempt to an earlier-claimed one.
4. A base's edges are written once, by the base builder, and never edited; the lock table's edges for a live
   attempt equal the edges of its branch's recorded base.
5. A task never submits a merge request while its ledger record names an edge.
6. A task built on other work is never served by the merge queue before that work has landed or dropped out.
7. A wait at merge entry ends when each attempt it waits on has landed or ended; time alone never ends it, and
   neither does a failed read.
8. A task is never refused a key because of a task that depends on it.
9. An abandoned start leaves the task `pending`, holding nothing, with no retry counted.
10. A start on queued work passes every dispatch check an ordinary start passes.
11. Nothing is released before its holder's merge lands.
12. With the switch off, no edge is created, and every start, widening, restore and reservation decision about a
    task without an edge is today's. A task that already has edges finishes under the settle.
13. An attempt is sealed at merge entry only while every edge is in order.
14. No task is built on an attempt whose edges lead back to its own task.

## 8. Boundary tests (through the scheduler, the harness loop, a real git repository and a real merge worker)

| # | Scenario | Before | After |
|---|---|---|---|
| 1 | Start on one sealed holder | S holds file F and has a live merge request; N is pending and declares F | N starts in an ordinary slot; its base contains S's tip; both hold F; the event names the edge; N passed every dispatch gate |
| 2 | A writer still refuses | W is implementing and holds F | N is not started; the blockers view names W as a writer |
| 3 | Several sealed holders | S1 holds F, S2 holds G, both queued; N declares F and G | N's base contains both tips; two `lock` edges, each to an attempt claimed before N |
| 4 | Two-holder file with room | S sealed on `harness.py`; nobody else | N is built on S, not merely beside it |
| 5 | Third task | S sealed and N writing on one-holder F | M is refused F until N is sealed; then M is built on N |
| 6 | Sealed dependency | D's only unfinished dependency is P, queued | D starts built on P with a `dependency` edge |
| 7 | Mixed edges | D depends on queued P and shares F with queued S | D's base contains both; one edge of each kind |
| 8 | One dependency still working | one sealed, one implementing | D is not started |
| 9 | Dependency has a `script` delivered check | P queued | D is not started; the reason is recorded |
| 10 | Rank order | high-priority N and low-priority L both need F, held by sealed S; one slot | N starts built on S; L is refused F by N |
| 11 | Pin blocked only by sealed holders | pinned task, its files held by queued work | it starts; no reservation is installed |
| 12 | Reservation and a sealed holder | sealed S holds key K; pinned P has the reservation on K because a writer holds another of its files; T, without precedence, declares K | one-holder K: T is refused by the reservation, as today. Two-holder K: the reservation counts writers, so it does not refuse T; T starts built on S and P keeps its place (an acquire not built on S is refused by S as sealed, not by the reservation). In both, the reservation's owner starts built on S when its other files free |
| 13 | Tips do not merge together | S1 and S2 queued with edits that conflict with each other | the start is abandoned; N is `pending`, holds nothing, no retry counted; `early_start_base_refused`; no second attempt on the same set |
| 14 | A sealed holder is answered between claim and base | S's request comes back red before the base is built | abandoned as in 13 |
| 15 | Storm escape | a task's start is abandoned the alert number of times in a row | it is offered only ordinary starts; one escalation |
| 16 | Built on a recovered request | S has a live request and no workflow | N starts built on S; when S's request is answered, S's attempt has ended |
| 17 | Settle, landed as built on | N finishes; S lands as a merge commit of its tip | N's own commits are replayed onto main; no extra verify; record dropped; N submits |
| 18 | Settle, landed changed | S lands re-applied onto a moved main | replay; one verify; N submits |
| 19 | Place in line | N finishes before S lands; R, touching other files, queues after N finished | when S has landed and N has submitted, the queue serves N before R |
| 20 | Known bad base | S's request comes back red while N waits at merge entry | N does not submit; N is not sealed, so nothing new is built on it; S is a writer again and is not refused by N |
| 21 | Base submitted again | S repairs and submits a new tip | N re-stacks onto main plus S's new tip, verifies, is sealed again; `early_start_settled` later reports one re-stack |
| 22 | Base drops out, `lock` edge | S is cancelled | N replays its own commits onto main, verifies, submits; S's commits are not on N's branch |
| 23 | Base drops out, `dependency` edge | P is cancelled while D waits at merge entry | D returns to `pending` with its work; `early_start_returned`; D holds nothing |
| 24 | Dependent never blocks its dependency | P is sent back to `pending` while D is implementing on P's files | P starts again on those files beside D, and is not built on D |
| 25 | Never built on its own successor | S drops out; N (built on S, `lock`) waits at merge entry; S is ready to start again | while N's edges name S, S is not built on N and is refused the shared key; N cuts the edge and replays without S's commits; from then on S may be built on N; S's commits are still on S's branch |
| 26 | Replay conflict | N's commits conflict with what S landed | the replay pauses; the merge-conflict agent resolves and continues it; verify; submit |
| 27 | Replay conflict not resolved | as 26, agent fails | replay aborted; N blocked with an escalation naming the conflict; branch and record unchanged |
| 28 | Red verify after a re-stack | as 21, the verify is red | N takes the ordinary red-verify path as a writer with its record; its first-enqueue time is unchanged when it returns |
| 29 | Gating escalation | N reaches the merge phase with an open gating escalation | N is not sealed until it is handled; no step that closes the task or moves its branch runs meanwhile |
| 30 | Chain | M built on N built on S | S lands, N settles and lands, M settles and lands; no task waits on a later one |
| 31 | Long wait | N waits past the alert time | one escalation naming what it waits on, open until the wait ends; N stays |
| 32 | Backstop | a branch with a record reaches the merge queue | the queue's `blocked` answer is routed to the replay of the settle |
| 33 | Widening onto a sealed holder | N's plan adds file G held by queued S | N goes back to `pending` without a retry counted; the next pass starts it built on S |
| 34 | Restart while working | N built on queued S; orchestrator restarts | S's request and hold are recovered; N is `pending` with branch and record; its next start is built on S again and re-stacks |
| 35 | Restart with two recovered holders of one key | S and N both queued | both recover their holds; a pending task declaring the key is not started on main |
| 36 | Dependency will never land | D built on P; P cancelled; D starts again | automatic re-cut; record and mark dropped; fresh branch from main |
| 37 | Unknown answer | git fails during the settle | N neither replays nor submits; asks again; one escalation after the streak |
| 38 | Switch off | S queued, N blocked on F; a reopened dependency beside its dependent; two recovered holders of one key | every decision is today's: N not started, the dependency refused, the second restore refused |
| 39 | Nothing released early | rows 1, 17, 22 | no `lock_released` for any task before its own `merge_finalized` or the end of its attempt |
| 40 | A key that cannot refuse | a documentation file with a sealed holder | any task takes it without being built on that holder, as today |
| 41 | Later start, replay would conflict | N is `pending` with a branch and a record; its commits conflict with a new sealed holder's tip | the trial refuses; the start is abandoned and remembered; nothing was moved; N's own commits were cut at its old recorded base |
| 42 | Cut with other edges live | N built on S1 and S2; S1 drops out; S2 still queued | N re-stacks onto main plus S2's tip without S1's commits, verifies, waits for S2 |
| 43 | Delivered check fails at the tip | P queued; its delivered check fails at its tip | D is not started; the reason is recorded |
| 44 | Fleet pause | the pause number of starts in a row are abandoned for a failed ledger write | the feature pauses; `early_start_paused`; one escalation; ordinary starts continue; refusals for tips that do not merge do not count |
| 45 | Switch turned off with tasks in flight | N built on S is implementing; the switch goes off | no new edge is created; N finishes under the settle; S and N keep the key together |
| 46 | Only a settle keeps its place | an ordinary resubmission, and a request the merge worker puts back, each with an old first-enqueue time | both join at the back, as today |
| 47 | Re-cut clears the place | D is re-cut (row 36), later finishes and submits | its first-enqueue time is the new submission's |

## 9. Decomposition plan

Ten build tasks, one deployment task, three gates. Order is forced by shared files; every "after" is a dependency
edge. `scheduler.py`: T1, T2, T4. `lock_table.py`: T2. `harness.py`: T1, T5, T6, T7, T9. `workflow.py`: T5, T6.
`branch_stack.py`: T3. `merge_lane/types.py` and `intake_buffers.py`: T8. `config.py`: T1, T5, T10. T3 and T8
touch files nothing else here touches.

- **T1. Remove what has no caller.** The borrowed slot (`slot_lease.py`, `Harness._launch_borrowing_slot`), the
  task picture (`Scheduler.build_task_picture`), the selection entry and its coroutine-facing parts
  (`early_start_selection.py`, `Scheduler._early_start_*`, `Scheduler.acquire_as_successor`), the config keys and
  tests that served only them. The split of the pass's steps into read and write parts and the claim-time started
  check stay. First, so that T2 does not rewrite dead code. Unlocks T2. Signal: none of those symbols is referenced
  from production code; the ordinary pass's decisions are unchanged on a recorded pass.
- **T2. The attempt register and the writers-only count.** The register (new module), `lock_table.py`,
  `scheduler.py` (release, snapshot, blockers, lock event), `dependency_verdict.py`, the shared snapshot schema,
  tests at the scheduler boundary. After T1. Unlocks T4. Signal: rows 2, 5, 8, 12, 24 and the acquire halves of
  1, 3, 4, 6, 7; row 38's start and reservation halves; the state snapshot lists writers and sealed holders per
  key.
- **T3. A base of several tips, and the ledger's edges.** The base builder (new module), `branch_stack.py`, tests
  on a real repository. Unlocks T5. Signal: a base of four tips is built without touching a worktree; row 13's
  refusal names the tips; a base's edges are read back by its commit, and pruned when no branch records it.
- **T4. The claim.** `scheduler.py`: what a task is built on; the read step for delivered checks at a tip;
  remembered refusals; the storm escape; the widening requeue; tests at the scheduler boundary. After T2. Unlocks
  T5. Signal: rows 9 to 12, 15, 33, 40, 43 and the claim half of 25, each refusal with its reason.
- **T5. The launch.** A new module with call sites in `harness.py` and `workflow.py`: the register driven from the
  registry of merge requests; the steps of 5.5; the abandon path; the self-pause; the agent's brief; the events
  `early_start_dispatched`, `early_start_base_refused` and `early_start_paused`; the config keys. After T3 and T4.
  Unlocks T6. Signal: rows 1, 3, 4, 6, 7, 13, 14, 16, 41, 44 with the switch on in a harness test on a real
  repository.
- **T6. The settle.** A new module with call sites in `workflow.py` and `harness.py` (the end-of-slot signal into
  the register); the way back from the merge phase to the verify-and-debug loop; the replay of own commits in
  place of a whole-branch rebase; the merge-conflict agent's brief; the events `early_start_waiting`,
  `early_start_settled` and `early_start_returned`; the field on the merge request that says a settle submitted
  it; tests with a real merge worker. After T5 and after task 10474 (the four-valued landed question and the
  pausing replay), which this plan keeps. Unlocks T7. Signal: rows 17, 18, 20 to 23, the settle half of 25, 26 to
  32, 37, 39, 42, 45.
- **T7. A later start, and restart.** `harness.py` (the questions of 5.8 before a later start; the automatic re-cut
  through `recut_ruling.py`, which now also clears the stored first-enqueue time), `recovered_merge_holds.py`, the
  restart declarations, tests through a fresh scheduler. After T6. Unlocks T9. Signal: rows 34 to 36 and 47; row
  38's restore half.
- **T8. A settled request joins the merge queue at its age.** `merge_lane/intake_buffers.py` (5.7), tests with a
  real merge worker. After T6 (the field). At decompose it is ordered by real dependency edges against the pinned
  merge-queue batching tasks that edit the same file. Unlocks T10. Signal: rows 19 and 46.
- **T9. Operator views and the wait report.** The runtime state and dashboard show edges, sealed holders and waits
  at merge entry; `OPERATIONS.md`; a committed script that reports wait from ready to first start by priority and
  declared-file count for any window of the event store. After T7. Unlocks T10. Signal: with one start on queued
  work live in a harness test the runtime state names its edges; the script prints the table for the fortnight
  before T10.
- **T10. The default turned on.** `early_start.enabled` defaults to on in its one home, and every test that then
  behaves differently is adjusted in the same change. After T9 and T8 (section 5.7). Signal: row 1 passes with no
  config override.
- **T11. Deploy.** A deterministic task that runs `scripts/restart-all-orchestrators.sh`. After T10. Signal: every
  orchestrator unit reports a start time after T10's landing.
- **Gate 1: the first real cases** (a pure gate, delayed 2 days after T11). **Signal (the end-to-end proof):** for
  one real task in the event store, in order: `early_start_dispatched` naming an edge; `lock_acquired` with
  `built_on`; between that and the task's `early_start_waiting`, no `lock_acquired` on a one-holder key it holds
  by any task but one it is built on; `early_start_settled`; the task's `merge_queued` after the `merge_finalized`
  of everything it was built on; its own `merge_finalized` with state done. If none has completed, it reports the refusal counts and leaves
  the proof to gate 2.
- **Gate 2: fourteen days** (a pure gate, delayed 14 days after T11). It shows gate 1's proof if gate 1 could not.
  It runs T9's report for the 14 days after T11 and for the 14 days before T10, and reports, each from the events
  named: starts on queued work per day and their share of starts, and edges per start (`early_start_dispatched`);
  base refusals by reason (`early_start_base_refused`); settles by outcome, re-stacks, extra verifies, resolved
  conflicts and hours waited at merge entry (`early_start_settled`); returns (`early_start_returned`); pauses
  (`early_start_paused`); tasks that were waiting at merge entry when a restart sent them back (`early_start_waiting`
  with no `early_start_settled` before the next run start); how often a task was served one round or more after
  the last work it was built on (`merge_finalized` times); tasks working at once and working task-hours
  (lock and phase events), tokens per landing (invocation costs) and landings per day, before and after; watchdog
  pins that started. For the deferred valve: how often a high or critical task waiting over 72 hours was refused
  by a writer (`starvation_detected` blockers, which T2 marks writer or sealed), and the share of starts on queued
  work whose task verify was red and whose built-on work was later answered failed (an association, from verify
  and merge events). Leo rules: keep or switch off; the valve; the priority of gate 3.
- **Gate 3: author same-batch landing** (a decision gate that fires when the merge-queue batching tasks 11049 to
  11057 of `plans/merge-pool-batches-prd.md` are done and T10 has landed). It runs `/prd` on letting a task built
  on queued work join the batch of that work, against the batch code as built.

## 10. Pre-conditions

- **Task 10474** (the landed question and the pausing replay; pending) before T6. At decompose, by Leo's ruling of
  2026-12-03: its dependency on task 11411 is removed; its text is amended to ask the question per tip; its only
  dependent today (task 10479) is cancelled, so T6 depends on it; it is pinned with this plan's chain.
- The built early-start pieces are on main: the relation, the dependency answer and the `early_start` config group
  (task 10472); the stacked worktree, ledger and re-stack (task 10473); the claim-time started check (task 10476).
- A new config key goes into a project's yaml only after its orchestrator runs the code that knows it. This plan
  writes no yaml key. Whether a private yaml names a key T1 removes is checked at decompose.

## 11. Cross-plan seams

| Other work | Seam | Owner | Status |
|---|---|---|---|
| `plans/early-start-on-predecessor-branch-prd.md` | Its unbuilt tasks: five build tasks 10478 to 10482 and two gates 10483, 10484 | This plan re-cuts them; that plan gets a status note in the same commit | Cancelled at decompose with their manifest entries and copied delivered checks; the delivered checks of built tasks that T1 falsifies are re-pointed at decompose |
| `plans/merge-pool-batches-prd.md` (tasks 11049 to 11056 pinned, 11057 pending) | T8 edits `intake_buffers.py`, which those tasks rewrite. Their culprit scan and batch planning assume a branch cut from main, which holds for every request this plan submits | T8 is ordered against them at decompose; gate 3 authors the same-batch form afterwards | Note at decompose |
| Task 9935 (pool order in the queue's pick; pending, high) | The same pick order T8 changes | Whichever lands second | Note at decompose |
| Task 6124 (the queue's mechanical rebase of a queued branch) | Rewrites a sealed tip (5.2) | No change needed: met at the settle as "landed, changed" | Told at decompose |
| `plans/resume-interrupted-tasks-prd.md` (decompose gate, task 10301) | It restores a mid-work task's files at start-up; a restored task built on other work is restored through the count rule with its edges read from the ledger; its record of held files hooks the claim here | Whichever lands second | Note on task 10301 at decompose |
| Tasks 11062 and 11063 (the restart-state register for the merge queue and the scheduler) | The dispositions of section 5.8 | This plan declares its own; task 11063 lists them | Note at decompose |
| Task 10216 (a recovered request that fails goes back to its workflow; pinned at the end of the pin queue) | It keeps the hold of a task that is `pending` with no request, which belongs to no attempt | Whichever lands second: such a hold gets an attempt in the working state | Note at decompose |
| Task 10214 (a merge submitted for a task holding no files takes the free ones) | A key with only sealed holders is not free | That task uses the count helper | Note at decompose |
| Task 5144 (guard against a branch carrying another task's commits; high) | A branch built on other work carries them by design until it settles | Whichever lands second: the guard exempts commits below a recorded base | Note at decompose |
| Tasks 9267 and 9269 (one owner for every write to a task branch; worktree primitives leave `git_ops.py`) | The settle's replay and the re-stack are branch writes | Whichever lands second routes them through the other | Note at decompose |
| Tasks 11199, 11203, 10099, 7540 (ledger follow-ups: records after a rename; the abort outcome of a replay) | T3 widens the ledger they touch | Whichever lands second | Note at decompose |
| Task 9674 (dependency readiness as one predicate; high) | The widened dependency answer of T2 | Whichever lands second | Note at decompose |
| Task 9216 (slot registry) | Its note about the borrowed lease is moot after T1 | T1 | Note at decompose |
| Task 5153 (an idle registered workflow holds its slot for ever; high) | A task waiting at merge entry is deliberately idle | Task 5153 reads the register T6 drives | Note at decompose |
| Task 12326 (retire the automatic reservation) | Same region of `scheduler.py` as the claim | Whichever lands second | No dependency |
| Task 7202 (verdict on two-holder files) | Limits now count writers | That gate | Told at decompose |

## 12. Out of scope

- Landing in the same batch as the work a task was built on (gate 3).
- A bound on the longest wait, and the overdue-task valve (choice 5).
- Any reservation; any change to pins.
- Raising the merge queue's rate.
- Any release of a file before its holder's merge lands.
- A cap on how many attempts a task may be built on. The replay saw a median of 4 and at most 15 through what
  those were built on; gate 2 reports it.
- Building on a writer.
- Re-stacking inside a running workflow, outside the settle.
- Trains.

## 13. What happens to the early-start plan

Reused as built: the relation in the lock table and the dependency answer (widened by T2); the stacked worktree,
the ledger and the re-stack (widened by T3); the claim-time started check. Reused as designed: task 10474. Re-cut
here: the launch (T5), the settle (T6), the later-start question (T7), operator views (T9), the default (T10), the
gates. Dropped: the selection coroutine in the harness, the stop of a running dependent, the borrowed slot, the
task picture, the narrowed tier condition.

## 14. Open questions (tactical)

1. `merge_entry_alert_secs`. Suggested 36 hours: queue-to-land has a 90th percentile near 19 to 34 hours. Decide in
   T6.
2. `requeue_streak_alert` and `refusal_streak_pause`. Suggested 3 and 5 (the early-start plan's self-pause was 5).
   Decide in T4 and T5.
3. Whether review runs again after a replay at a later start. Suggested: no, as for the settle. Decide in T7.
4. Whether a task that waits in its slot on an escalation for a person counts as dropped out for the tasks built
   on it. Suggested: no in this plan (the escalation of 5.6 names it); gate 2 reports how often it happened.
5. Whether the remote verify hosts and the verify-result cache need anything for a branch whose base is not on
   main. Suggested: check in T5's harness test; the base commit is an ordinary commit in the object store.

## 15. What changed from the first draft (critic, 2026-12-03)

- The place in line needs a merge-queue change (5.7, T8); the first draft said it needed none.
- Attempts and their states have one home (5.2); "live" is a property of an attempt, not of a task or a slot.
- A task waiting at merge entry is sealed only while every edge is in order, and no task is built on an attempt
  whose edges lead back to its own task (5.2, 5.3).
- The count rule is one table (5.1), the reservation gate included, and it is today's rule with the switch off.
- The settle has a fixed place in the merge phase, a rule for a red verify, and always replays (5.6).
- The departures from Leo's rule for reopened work are listed (choice 4).
- A later start is an ordinary start with a re-stack, which covers work that is still queued after a restart (5.8).
- Storm escapes for the requeues that do not count (5.4); the gates read only events this plan produces (9).
- Removal of the unused code comes first; the launch and the settle are modules of their own; task 10474 follows
  Leo's ruling of 2026-12-03.

A second critic pass on that rewrite found five more faults, folded in here: a base's edges are keyed by the base
and a later start cuts at its old base (5.3, 5.5); a later start whose replay would conflict is tried in the
object store and abandoned (5.5, 5.8); only a settle's request keeps its place, and the default waits for that
change because the replay's gain depends on it (5.7); keys that cannot refuse are outside the built-on rule (5.1);
a red verify at the settle goes back to the verify-and-debug loop, which the merge phase cannot reach today (5.6).
