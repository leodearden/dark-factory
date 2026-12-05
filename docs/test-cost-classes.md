# Test cost classes

Every test in this repo belongs to one of four ordered cost classes:
`small < medium < large < host`. The class says what a test may do, how long
it may take, and where it runs. A test that does something its class does not
allow fails. This page is the one prose home for the taxonomy. The vocabulary,
classifiers and enforcement live in `df_pytest_cost_class.py` at the repo root.

The taxonomy is Google's test sizes, adapted. Task 8398 built it on Leo's
ruling of 2026-11-04, which adopted the taxonomy and its runtime raiser (the
test-selection follow-up of the 2026-11-01 portfolio review, §7.2 and §9
option 4).

## The four classes

| Class | May | May not | Budget | Where it runs |
|---|---|---|---|---|
| `small` (no mark) | import its module; use `tmp_path`, fakes, an in-memory store | spawn a process, sleep ≥ 50 ms, open a socket, walk the tree, read git, read outside the worktree | 1 s | every verify: task, merge and the offline lane |
| `medium` | use one shared parsed tree (a session fixture), localhost sockets, sqlite on tmp, one subprocess of a first-party script, git | spawn a toolchain, touch the deployed host | 10 s | every verify: task, merge and the offline lane |
| `large` | spawn any hermetic toolchain (`uv run`, pyright, npx/node, a nested pytest, bwrap); use real services on localhost | touch the deployed host | 120 s | its module's `cost-class-off-gate-<leg>` offline-lane entry, never a gate (see "Not built yet") |
| `host` | touch the deployed machine: `/etc`, systemctl, `~/.config`, cron, a non-loopback address | nothing more | n/a | its module's `cost-class-off-gate-<leg>` offline-lane entry, never a gate |

A test's class is the MAX over its cost marks and the classes its off-gate
bucket marks imply:

| Bucket mark | Implied class |
|---|---|
| `integration` | host |
| `smoke` | host |
| `warm_lane_bash` | large |

`slow` and `reads_git_history` imply nothing. Neither does `timing(reason)`, the
timing-dependence lint's marker (`fused-memory/scripts/_timing_dependence.py`).
`timing` is a correctness rule: it says WHY a real sleep is legitimate, not what
the sleep costs. So a `timing` test that really sleeps 50 ms or more is also
`medium`.

## Declaring a class

`small` is the absence of a mark, so every cost is opt-in and visible.

- A whole file: a module-level `pytestmark = pytest.mark.medium`, or add the
  mark to an existing `pytestmark` list.
- One test: `@pytest.mark.large` on the function.

Mark `medium` at module level: a medium test stays on the gate, so file-level
coarseness costs no coverage. Mark `large` and `host` per function, because
either mark takes a test off the gate, and a file-level mark would take that
file's small tests with it. The exception is a file whose every test needs the
class: mark it at module level, so `orchestrator/src/orchestrator/pytest_markers.py`
can prove the file deselected and a task-role run widens instead of collecting
nothing.

## What the raiser intercepts

`arm_cost_class_enforcement(config)` is called from every test root's
`pytest_configure`, beside `arm_test_root_isolation`. From then on, every call
below made on the test's own thread is classified and charged to the running
test:

| Call | Intercepted at | Class it requires |
|---|---|---|
| spawn | `subprocess.Popen._execute_child`, `os.system`, `os.posix_spawn[p]`, `os.fork` | `large` for a toolchain (`LARGE_EXECUTABLES`, `python -m pytest`/`pyright`, also inside a `<shell> [options] -c` script unless `-n`/`-o noexec` makes the shell only parse it); `host` for a host tool resolving outside the repo and temp root; `medium` otherwise |
| connect | `socket.socket.connect`, `connect_ex` | `medium` for AF_UNIX and loopback; `host` for any other address |
| sleep | `time.sleep`, `asyncio.sleep` | `medium` at 50 ms or more; nothing below |
| walk | `os.walk`, `Path.walk`, `Path.rglob`, `Path.glob('**…')`, recursive `glob.glob`/`iglob` | nothing under the temp root or an interpreter prefix; `medium` in the repo; `host` anywhere else |

A program that cannot run, a path that names no executable file, costs a
spawn: `medium`. A toolchain or host name that resolves, through the spawn's
`PATH` or as given, to a file under the temp root is a fake, and is `medium`
too. A bare toolchain name that resolves nowhere is `large` only while its
`PATH` reaches a directory outside the temp root, because another host may have
it there; searched only under the temp root, it is `medium`.

`DF_COST_CLASS_MODE` selects what a violation does: `raise` (the default) raises
`CostClassViolation` at the call, `warn` emits a `CostClassWarning`, `off` only
records. Under `raise`, a test that catches its own violation still fails
afterwards: code under test often wraps spawns in `except Exception`.

Stated residuals, which the raiser does not see:

- calls made on threads other than the test's own, so a session poller is never
  billed to whichever test happens to run;
- calls that an asyncio task other than the test's own makes on the test's
  thread, unless the event loop happens to run them inside the test's setup or
  call. A background task the test never awaits is charged by scheduling, not
  deterministically, so stub its side effect in the test. The census names the
  coroutine of the task behind each call (`task`), which makes such a charge
  visible;
- names bound before arming, such as `from time import sleep` or
  `from asyncio import sleep`;
- multiprocessing's spawn and forkserver contexts;
- traversals built on `os.scandir`, such as `shutil.copytree`, `shutil.rmtree`,
  `os.fwalk` and hand-written `iterdir` recursion;
- `open()` and reads outside the worktree, which the verify-result cache's
  per-test observer ζ1 (`df_verify_cache_plugin.py`, the `repo_state` mark)
  owns. That observer installs its own per-item patches over the same entry
  points rather than sharing this module's layer; merging the two is follow-up
  work. Meanwhile this module resolves a spawned program's PATH through
  `os.stat` and `os.access` bound at import, so the observer never charges
  that lookup to the test.

## Fixtures

The cost of a class-, module- or session-scoped fixture is recorded during its
setup, per definition and per param. It is charged to EVERY test that resolves
that definition, at that test's param. Resolution follows pytest's rule: a
definition's baseid must be one of the test's parent node ids, and the nearest
wins. A definition that requests the same-named fixture it overrides is
charged that one's cost too. A fixture got with `request.getfixturevalue` is
charged the same way, whether its setup runs then or its value is cached.
Charging only the test that happened to trigger the setup would make the
verdict depend on test order and xdist scheduling. Not charging it at all would
let a `uv run` hide in a module fixture.

Work done outside every fixture and test is charged with
`charge_to_fixture(config, argname)`. `tests/repo_guards/session_prebuild.py`
builds the `first_party_tree` parse at collection time this way, so every test
requesting `first_party_tree` reads as `medium`: "one shared parsed tree".

## Observing what a test is charged

`add_item_observer(config, factory)`, called from `pytest_configure` after
`arm_cost_class_enforcement`, feeds every costful call charged to a test to the
observer `factory(item)` made for that test, with the phase or fixture the call
came through, before enforcement sees it. The census is the first such
observer, and so far the only one: the verify-result cache's observer ζ1 does
not use this seam.

## Keeping large and host off the gate

Two mechanisms, the second a check on the first:

1. Every gate's `-m` deselects them: `not large and not host` in each member
   pyproject's `addopts`, in the root pyproject's mirror, and in every clause of
   `merge_gate_history_test_command`.
2. Under `DF_VERIFY_ROLE=task` or `merge`, a collected `large` or `host` test
   fails at setup, naming its class and the lane it belongs on. This catches any
   path past the `-m`: a CLI `-m`, blanked `addopts`, a new member without one.

They run on `git.offline_lane_commands` instead: one `cost-class-off-gate-<leg>`
entry per module leg holding marked tests, running `-m 'large or host'`.
`orchestrator/tests/test_cost_class_lane_placement.py` pins both directions: a
marked file with no entry "runs nowhere", an entry with no marked file is
removed. The same file pins every gate expression.

## Re-running the census

The census records, per test, every costful call and the class it required,
without enforcing anything. Run a leg's `test_command` from its
`<module>/orchestrator.yaml` verbatim from the checkout root, with:

```bash
DF_COST_CLASS_MODE=off DF_COST_CLASS_CENSUS=/tmp/census/<leg>/ <test_command>
```

Then:

```bash
uv run --project shared python scripts/cost_class_census.py summarize /tmp/census
uv run --project shared python scripts/cost_class_census.py apply /tmp/census --dry-run
```

`summarize` prints the per-package item and file counts by class (`--json` for
JSON). `apply` marks each test with the class it needs, never lowering a
declared class, and reports any test it could not locate.

Each row names its test by structured fields (`path`, `classes`, `function`,
`callspec`) and records how it ended (`outcome`, `outcome_phase`). Each call
carries the phase or fixture it came through (`via`) and the asyncio task
behind it (`task`). A test that skipped measured nothing. `summarize` counts it
as `unmeasured`, never as small, and `apply` lists it. Read what each one spawns
before leaving it unmarked: an environment skip, such as a sandbox with no
writable `/var/tmp`, hides a cost the gate host will see.

## Measuring what each class costs

`scripts/cost_class_baseline.py` prices every verify module's tests by class
from the archived verify junit. It writes
`orchestrator/tests/cost_class_baseline.json` and a dated one-page summary,
`plans/quality-metrics/cost-class-baseline-<date>.md`. The archive lives only
in the main checkout's `data/verify-logs`, so point `--root` there from any
checkout:

```bash
uv run --project shared python scripts/cost_class_baseline.py --root <main checkout> --tree <checkout> [--date YYYY-MM-DD]
```

`--tree` names the checkout whose marks class the tests. Both outputs land
under it unless `--json` and `--summary` say otherwise. The report records that
checkout's HEAD commit, so give it a checkout whose HEAD is a main commit, such
as a detached worktree of `main`. A rebase replaces a task branch's commits, so
a sha taken there names a commit main never contains.

The baseline is a report: nothing enforces it. How it is measured, the shape a
future ratchet would freeze and the questions that ratchet needs ruled are in
the JSON's `_README`.

## Not built yet

- Task-role re-selection of touched large files. The taxonomy runs a `large`
  test at task role when the diff touches its file. That needs `verify_plan` to
  add a file-scoped run whose `-m` re-includes `large`, so for now a large test
  runs only on its module's offline-lane entry.
- The once-per-tree-hash path for `large` at merge, through the verify-result
  cache's per-test tier.
