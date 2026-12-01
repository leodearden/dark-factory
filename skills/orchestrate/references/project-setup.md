# Project Setup for Orchestrator Targeting

Read this when:
- Setting up a new project for orchestrator runs
- The orchestrator errors with "`--config` is required (or set `ORCH_CONFIG_PATH`)"
- A user asks how to configure direnv / `.envrc` for orchestrator ergonomics
- You need the schema for an `orchestrator.yaml` config file

## Why `--config` is required

On 2026-04-06 night, `/orchestrate` invoked from `~/src/reify` silently ran on dark-factory tasks: the skill `cd`'d to dark-factory, the orchestrator's auto-discovery walked cwd and found dark-factory's own `orchestrator/config.yaml`, and the orchestrator spent 12 hours executing dark-factory tasks instead of reify tasks. A full session of uncommitted dark-factory WIP was also lost via the merge-queue stash/sync path.

To prevent any recurrence, the orchestrator binary now refuses to start without an explicit target. There is no auto-discovery from cwd. There is no fallback to package defaults. Every invocation must name its target project — so a model, script, or human cannot accidentally run the wrong project's tasks.

The skill prompting also enforces this (see SKILL.md "Critical: identify the target project FIRST"), but skill prompting is a soft guard. The binary check is the hard guard.

## The contract

Every orchestrator invocation **must** specify a target project via one of:
1. `--config <path>` — explicit flag, takes precedence
2. `ORCH_CONFIG_PATH=<path>` — environment variable

Both forms behave identically. When both are set, `--config` wins. If neither is set, the orchestrator exits with an educational error.

## The three current projects

| Project | Config file | `project_id` | `project_root` |
|---------|------------|--------------|----------------|
| dark-factory | `/home/leo/src/dark-factory/dark-factory-orchestrator.yaml` | `dark_factory` | `/home/leo/src/dark-factory` |
| reify | `/home/leo/src/reify/dark-factory-orchestrator.yaml` | `reify` | `/home/leo/src/reify` |
| autopilot-video | `/home/leo/src/autopilot-video/dark-factory-orchestrator.yaml` | `autopilot_video` | `/home/leo/src/autopilot-video` |

`dark-factory-orchestrator.yaml` (used above by all three) is the canonical, required top-level config filename for any orchestrator-targeted project — it's the only name the dashboard's escalation-URL discovery reads, and any new project should use it (see "Setting up a new project" below). The orchestrator *binary* would run from any filename, since the `--config` flag (or `ORCH_CONFIG_PATH`) always names the file explicitly — but a non-canonical name is not picked up by dashboard discovery at all: there is no legacy fallback and no nudge warning (task 7138 retired both).

## Setting up a new project

1. **Name the config file `dark-factory-orchestrator.yaml`, at the repo root.** This is the canonical, required filename — it's what the dashboard's escalation-URL discovery keys on. The orchestrator binary itself never auto-discovers the file (`--config`/`ORCH_CONFIG_PATH` always name it explicitly), but dashboard discovery reads only the canonical name. A project under any other name still shows its tasks, but its escalation-backed views (escalations, merge queue and halt status, task runtime state) go dark and its burndown run-slot capacity reads as unknown.

2. **Write the minimum required keys**:
   ```yaml
   project_root: "/absolute/path/to/your/project"

   fused_memory:
     project_id: "your_project_id"  # used for memory namespace and reconciliation
     url: "http://127.0.0.1:8002"   # shared fused-memory HTTP server

   # Verification commands appropriate to the project's tech stack
   test_command: "pytest"               # or "cargo test", "npm test", etc.
   lint_command: "ruff check"           # or "cargo clippy", "eslint", etc.
   type_check_command: "pyright"        # or "cargo check", "tsc --noEmit", etc.
   ```

3. **Add concurrency / model overrides if needed.** The package defaults at `orchestrator/src/orchestrator/defaults.yaml` cover most cases. Override anything project-specific (e.g. `max_concurrent_tasks`, `lock_depth`, per-role models). See the three existing configs as worked examples. Before you write or plan around a key, confirm that it is one, and find its reload tier, with `uv run --project /home/leo/src/dark-factory/orchestrator orchestrator describe-config-key <path>` (exit 1 means no such key).

4. **Task state lives in fused-memory's SQLite** at `<project_root>/.taskmaster/tasks/tasks.db`, created on first write. There is no on-disk `tasks.json` to seed — submit the first task via the MCP `submit_task` tool.

5. **Create an `.envrc` in the project root** for direnv ergonomics (see next section).

6. **Test the setup**:
   ```bash
   cd /home/leo/src/dark-factory
   uv run --project orchestrator orchestrator status \
       --config /absolute/path/to/your/project/dark-factory-orchestrator.yaml
   ```
   Expect to see the project's task tree (or "No tasks found." for a freshly-seeded project).

## Per-project `.envrc` for ergonomics

Each of the three projects has a `.envrc` file at its repo root that exports `ORCH_CONFIG_PATH` to the absolute path of that project's config. When direnv is hooked into the shell, entering the directory automatically sets the env var, so subsequent orchestrator invocations from that shell don't need `--config`.

Example contents:

```bash
# /home/leo/src/reify/.envrc
export ORCH_CONFIG_PATH="/home/leo/src/reify/dark-factory-orchestrator.yaml"
```

To create one for a new project, copy this pattern and adjust the path. Always use the absolute path — direnv runs the file from the directory, but other tools that re-source it may have a different cwd.

## Installing direnv

direnv is **not currently installed** on this machine. Without it, `.envrc` files are inert (just plain bash text that nothing reads). To activate them:

```bash
# 1. Install direnv (Ubuntu/Debian)
sudo apt install direnv

# 2. Hook direnv into your shell — add to ~/.bashrc:
eval "$(direnv hook bash)"
# (or for zsh: eval "$(direnv hook zsh)" in ~/.zshrc)

# 3. Reload your shell
source ~/.bashrc

# 4. Allow direnv in each project root, once per .envrc edit:
cd /home/leo/src/dark-factory && direnv allow
cd /home/leo/src/reify && direnv allow
cd /home/leo/src/autopilot-video && direnv allow
```

After this, `cd /home/leo/src/reify` automatically exports `ORCH_CONFIG_PATH=/home/leo/src/reify/dark-factory-orchestrator.yaml`, and the orchestrator started from any cwd in that shell will target reify without needing `--config`.

The install is a one-time, sudo action. **Do not install direnv automatically** — confirm with the user first.

## Running without direnv

Two options:

1. **Pass `--config` explicitly every time**:
   ```bash
   cd /home/leo/src/dark-factory
   uv run --project orchestrator orchestrator run \
       --config /home/leo/src/reify/dark-factory-orchestrator.yaml
   ```

2. **Set `ORCH_CONFIG_PATH` for the duration of one shell session**:
   ```bash
   export ORCH_CONFIG_PATH=/home/leo/src/reify/dark-factory-orchestrator.yaml
   # all subsequent orchestrator invocations in this shell target reify
   ```

There is **no global default**. Setting `ORCH_CONFIG_PATH` permanently in `~/.bashrc` would re-introduce the silent-cross-project bug — when you `cd` into a different project, the env var would still point at the old one. Use direnv (per-directory) or pass `--config` explicitly per invocation.

## Verifying setup

After creating an `.envrc` and reloading direnv (or sourcing it manually):

```bash
cd /home/leo/src/<project>
echo "$ORCH_CONFIG_PATH"
# Expect: /home/leo/src/<project>/<config-file>

# Run a status check from inside dark-factory's orchestrator package
cd /home/leo/src/dark-factory
uv run --project orchestrator orchestrator status
# Expect: tasks belonging to <project>, NOT to dark-factory
# (because ORCH_CONFIG_PATH was inherited from your previous shell state)
```

If the tasks shown belong to the wrong project, your `ORCH_CONFIG_PATH` is wrong — `cd` back into the right project directory and try again.

## Per-subproject module overrides

The orchestrator discovers per-subproject overrides by scanning `<project_root>/*/orchestrator.yaml` for any file that declares one of the overridable fields. These pin verification commands, lock depth, concurrency ceilings, and module-specific concurrency to the subproject they describe — without having to duplicate the knobs in the top-level config.

Overridable fields (see `_OVERRIDABLE_FIELDS` in `orchestrator/src/orchestrator/config.py`):

- `test_command`, `lint_command`, `type_check_command`
- `lock_depth`, `max_per_module`, `module_overrides`
- `verify_command_timeout_secs` — per-command timeout for warm (cached) verify runs
- `verify_cold_command_timeout_secs` — timeout for the *first* verify in a freshly created worktree (before `.task/verify_warmed` exists); falls back to `verify_command_timeout_secs` when unset
- `concurrent_verify`, `verify_env`, `scope_cargo`

Example — a Rust subproject with hot crates that should serialize:

```yaml
# /home/leo/src/reify/crates/orchestrator.yaml
max_per_module: 1
module_overrides:
  crates/reify-core: 1           # always serialize — conflicts everywhere
  crates/reify-util: 2           # medium activity
```

When the scheduler acquires a lock for a task touching `crates/reify-core/src/foo.rs`, it first normalizes the path to `lock_depth` components (`normalize_lock`; a `lock_depth` of 2 gives `crates/reify-core`, *not* the first path component `crates`), then resolves the `ModuleConfig` whose registered prefix is the deepest match for that normalized path (`OrchestratorConfig.for_module`, which walks candidate prefixes inward from the full path and returns the most specific one — e.g. it would prefer a config registered at `crates/reify-core` over one at `crates`). It then looks up that same normalized, depth-`lock_depth` path (`crates/reify-core`) in a five-level fallback ladder, using the first hit:

1. the resolved module's own `module_overrides[module]`
2. the top-level config's `module_overrides[module]`
3. the top-level config's `unlimited_holder_locks` rule — no holder limit at all
4. the resolved module's `max_per_module`
5. the top-level config's `max_per_module`

The shipped `lock_depth` is 4 (`orchestrator/src/orchestrator/defaults.yaml`); 2 is only the pydantic field default in `config.py`, which `defaults.yaml` overrides. Projects set their own (dark-factory 12, reify 10), and the examples here use 2 for brevity.

`unlimited_holder_locks` (`prefixes: ["docs/"]`, `root_markdown: true`) matches the key after `normalize_lock`: a key under a listed prefix or equal to that directory itself, and, with `root_markdown`, any key at the repository root ending in `.md` (case-sensitive). The keys stay in every task's lock list; any number of tasks may hold them at once. It is top-level only and restart tier, like `module_overrides`, and it is off unless set. An exact `module_overrides` entry pins one key back to exclusive. The entry must be the key as cut at the project's `lock_depth`: `docs/legibility/census-state.json: 1` works at Dark Factory's depth of 12, while at a depth of 2 that file's key is `docs/legibility`.

The same limit governs fairness and pin parks. A park counts as a hold by its owner on the parked module, so a request conflicting with it is refused once the requested module is at its limit counting that park; the park also keeps its owner one slot on the parked module itself. So a limit-1 module's park admits no new holder, while a limit-N module still admits N-1 other holders past it (`orchestrator/src/orchestrator/lock_table.py::ModuleLockTable._iter_blocking_park_owners`).

Two depth traps follow from the path being normalized *before* either lookup runs:

- A `module_overrides` key with *more* than `lock_depth` components (e.g. a hypothetical `crates/reify-core/tests` entry under a `lock_depth` of 2) can never match: the lookup key is always truncated to `lock_depth` components first, so a task touching `crates/reify-core/tests/foo.rs` normalizes to `crates/reify-core` and never probes the longer key. This is silent — nothing warns you, so an override pasted in with the wrong number of path components just does nothing (see `analyze_modules.py`'s `# a clipped lock key is not a key` comment).
- A module *config* (an `orchestrator.yaml`) registered at a prefix deeper than `lock_depth` is likewise unreachable through this scheduler path, but here `load_config` *does* warn when it detects the mismatch. Keep module config prefixes at a depth no greater than `lock_depth`.

### Picking values: the `analyze_modules` helper

Guessing the right `max_per_module` for each hot crate is hard and the best way to ground the numbers is measured conflict rates from `runs.db`. The helper reads recent `lock_acquired` / `lock_released` / `task_skipped` / `service_restart` events and prints a table suggesting per-module overrides:

```bash
uv run --project orchestrator python -m orchestrator.analyze_modules \
    --since 7d /home/leo/src/reify/data/orchestrator/runs.db
```

Output columns:

- `module` — the lock module, exactly as the event payload carries it: the depth-`lock_depth` path that `module_overrides` is keyed by, so a row's label is directly pasteable into the override file
- `dispatches` — number of `lock_acquired` events
- `skipped` — number of `task_skipped` events where this module appeared in the modules field
- `conflict` — `skipped / dispatches` ratio (0 = idle, >1 = hot), or `n/a` for a module that was skipped but never dispatched at all in the window — the ratio is undefined there, not zero, and those rows sort first
- `avg_hold_s` — mean lock-held duration
- `samples` — how many hold spans that mean is over — the denominator `trunc` is a share of
- `trunc` — how many of those hold samples are right-censored **lower bounds** rather than clean releases
- `suggest` — heuristic suggested `max_per_module` (1 for a skipped-but-never-dispatched module, then 1 for `conflict >= 2.0`, 2 for `>= 0.5`, 3 for `>= 0.1`, 4 otherwise)

Hold statistics include spans an *era boundary* ended — a `service_restart` row, or a run change — because a lock really did block others up to that point. Those are the `trunc` count: real lower bounds, so `avg_hold_s` is an under-estimate by however much of it they make up — read `trunc` against `samples` to see how much that is (`--json` publishes the ratio directly as `truncated_fraction`, alongside `hold_samples`). Holds still open at the end of the window are excluded entirely, since nothing observed their end.

Pass `--json` for machine-readable output, `--min-dispatches N` to drop quiet modules.

The suggestions are a starting point for a hand-curated override file — they are deliberately coarse and should be reviewed before applying. The helper does not know the `unlimited_holder_locks` rule: pasting a suggested `1` for a documentation key makes an exact override, which beats the rule and serialises that file again. After editing the subproject `orchestrator.yaml` and restarting, watch the `task_skipped` rate on the affected prefixes to confirm the change helped.
