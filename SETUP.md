# Setup

A fresh-machine walkthrough for dark-factory: prerequisites, host bootstrap,
secrets, backing stores, the shared services, and onboarding your first
project. For day-2 operation (config reload, fleet redeploy, troubleshooting)
see `OPERATIONS.md` once you're up and running.

## 1. Prerequisites

| Requirement | Why |
|---|---|
| Linux with a user `systemd` instance | Production runs the orchestrator, fused-memory, and the dashboard as `systemctl --user` units, supervised by a watchdog. |
| Python 3.13 (pinned in `.python-version`) | The workspace targets `>=3.11,<4`; 3.13 is the pin every subproject is developed/tested against. |
| [`uv`](https://astral.sh/uv/) | Manages the `uv` workspace (`cockpit`, `dashboard`, `escalation`, `fused-memory`, `orchestrator`, `sampler`, `shared`) and per-project virtualenvs. Install: `curl -LsSf https://astral.sh/uv/install.sh \| sh`. |
| Docker + Compose v2 | Runs FalkorDB and Qdrant, the two backing stores. |
| Node 22+ | Needed for the Playwright MCP server and for `npx pyright` (the type-check command dark-factory itself uses). That pyright is version-pinned by the repo-root `package.json` / `package-lock.json`; run `npm ci` once at the repo root so the bare `npx pyright` resolves the pin instead of fetching whatever is current. Every cold verify worktree does that itself, via `verify_cold_preprovision_command`. |
| [Claude Code CLI](https://www.npmjs.com/package/@anthropic-ai/claude-code) | `npm install -g @anthropic-ai/claude-code`, then `claude` once interactively to complete OAuth login. |
| `bubblewrap` | Optional per-agent sandboxing primitive. Degrades gracefully if absent — see "Status & known limitations" in `README.md`. |
| [rustup](https://rustup.rs) (`cargo`) and [`tokei`](https://github.com/XAMPPRocky/tokei) | Needed only for the nightly quality snapshot of a Cargo project (`OPERATIONS.md` §"Nightly quality snapshot (03:45)"): the Rust instrument runs `cargo metadata` and tokei from `~/.cargo/bin`. Install rustup, then `cargo install --locked tokei`. Its lizard comes from `uv sync --all-packages`. |

**Accounts and keys:**
- **`ANTHROPIC_API_KEY` is NOT needed.** Agents authenticate as the Claude Code
  CLI, via your OAuth login (`claude` interactively, once) — not an API key.
- **`OPENAI_API_KEY` IS required.** fused-memory uses it for Graphiti/Mem0
  embeddings (`gpt-4o-mini` + `text-embedding-3-small`) — nothing else in the
  stack needs it.
- **Multi-account OAuth pool is the default.** The pool
  (`config/usage-accounts.yaml` + `CLAUDE_OAUTH_TOKEN_*` env vars) spreads
  load across several Claude Max accounts and fails over on rate-limit. A
  single-user setup without it must opt out explicitly. Detail in §4 below
  and in `OPERATIONS.md`.

## 2. Clone with submodules

```bash
git clone --recurse-submodules <this-repo-url> dark-factory
cd dark-factory
```

The repo vendors two submodules — `graphiti` (getzep/graphiti) and `mem0`
(mem0ai/mem0) — which fused-memory imports directly. If you already cloned
without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

## 3. Host bootstrap — `scripts/setup-host.sh`

```bash
bash scripts/setup-host.sh
```

The script is idempotent (safe to re-run) and self-reports each step with
`✓`/`!`/`✗`. It works through, in order:

1. **Prerequisite check** — docker, uv, Node ≥22, Claude Code, `curl`/`jq`/`bubblewrap`; installs what it can, warns about what needs a manual step (e.g. Node version management, `docker` group membership requiring re-login).
2. **Backing stores** — brings up `falkordb` and `qdrant` through `scripts/falkordb_aof_gate.py` (a compose-up that refuses to recreate FalkorDB onto a stale AOF; see §5), then polls both for health.
3. **`uv sync --all-packages`** from the repo root, syncing every workspace member (`client-feed` included) into the one root `.venv`. A member-scoped `uv sync` is exact and would prune the others (measurement: `scripts/sync-orchestrator-env.sh`).
4. **fused-memory systemd unit** — renders `scripts/fused-memory.service.template` into `~/.config/systemd/user/fused-memory.service` (substituting your real repo path and `uv` binary path), enables it, and starts it only if `fused-memory/.env` already exists (see §4 — you'll usually run this once before secrets exist, then `systemctl --user restart fused-memory` after writing them).
5. **Orchestrator systemd units + watchdog** — see the **Known gap** callout immediately below; this step is the one you must edit for your own project set.
7. **Dashboard systemd units** — renders and enables `dark-factory-dashboard` + its watchdog timer (installed, not started — see §7).
   - **7a. Client-feed publisher unit template** — renders `scripts/client-feed.service.template` into `~/.config/systemd/user/client-feed@.service` and enables nothing. An instance is per client project and is enabled by hand; see `OPERATIONS.md` §"Client feed". To install or refresh only this unit later, use the targeted `scripts/render_systemd_unit.py` command given there rather than re-running the whole script, which restarts fused-memory whenever `fused-memory/.env` exists.
   - **7b. Expected user timers** — runs `scripts/user_timers.py arm`, which runs the installer of each nightly-ladder timer, of the load sampler and of the ten-minute declared-files remap that is not already armed (some installers kick one immediate run) and leaves masked ones alone. The timers and why each is expected: `OPERATIONS.md` §12 "The nightly ladder".
8. **Claude Code skill symlinks** — wires the in-repo `skills/` into your Claude Code install. Covered in full in §8 below.
9. **Git hooks** — runs `hooks/setup.sh`, which points `core.hooksPath` at `hooks/` (pre-commit, pre-merge-commit), then `python3 scripts/merge_lane_ratchet_merge.py install`, which writes dark-factory's own merge driver for the ratchet baseline (`merge.ratchet-baseline.driver`, named by `.gitattributes`) into the repo's `.git/config`. Without the driver a merge of two branches that both moved the baseline conflicts instead of composing.
10. **Manual steps reminder** — printed only, for migrating data from another host (`export-data.sh`/`import-data.sh`); irrelevant on a genuinely fresh install.
12. **Health checks** — re-probes FalkorDB, Qdrant, fused-memory, plus a parity check between your installed fused-memory unit and its template.

### Known gap: step 5 hardcodes the maintainer's other projects

`scripts/setup-host.sh`'s orchestrator-units step unconditionally installs
and enables systemd units for **seven projects that are not part of this
repo and won't exist on your machine**: `orchestrator-reify.service`,
`orchestrator-autopilot-video.service`,
`orchestrator-my-solar-challenge.service`,
`orchestrator-solar-challenge-platform.service`,
`orchestrator-know-live.service`,
`orchestrator-pump-web-ui.service`, and
`orchestrator-stream-touch.service`. Each `ExecStart` points at
a `dark-factory-orchestrator.yaml` in a sibling repo that doesn't exist for
you, so once `default.target` restarts them (next login/boot), they'll
crash-loop until `StartLimitBurst` is exhausted. `orchestrator-dark-factory.service`
itself is genuinely yours and is fine to run — but its `After=` line also
lists `reify-jobserver.service pytest-jobserver.service`, two more units it
doesn't actually need that will show up as (harmless) "not found" ordering
warnings in the journal.

**After running `setup-host.sh`, disable the units that aren't yours:**

```bash
systemctl --user disable --now \
  orchestrator-reify.service \
  orchestrator-autopilot-video.service \
  orchestrator-my-solar-challenge.service \
  orchestrator-solar-challenge-platform.service \
  orchestrator-know-live.service \
  orchestrator-pump-web-ui.service \
  orchestrator-stream-touch.service
```

Keep `orchestrator-watchdog.timer` enabled — it skips disabled units, so
this is safe. You'll add your own project's orchestrator unit later, via
`/factory-init`'s Stage 8 (§9 below).

**A second, unrelated hardcode in the same step:** the `wait-for-port.py`
helper is installed to `$HOME/bin/wait-for-port.py` for *whichever user runs
the script* — but the committed unit files (`orchestrator-dark-factory.service`,
and `scripts/fused-memory.service.template`'s `ExecStartPre`) reference the
literal path `/home/leo/bin/wait-for-port.py`, not `$HOME`. If your username
isn't `leo`, both units will fail their `ExecStartPre` port-wait. Fix the
installed copies after rendering:

```bash
sed -i "s#/home/leo/bin/wait-for-port.py#$HOME/bin/wait-for-port.py#" \
  ~/.config/systemd/user/fused-memory.service \
  ~/.config/systemd/user/orchestrator-dark-factory.service
systemctl --user daemon-reload
```

Same caveat applies to `Environment=PATH=...` and `ORCH_UNIT=` lines in
`orchestrator-dark-factory.service` that reference `/home/leo/.local/bin`,
`/home/leo/.cargo/bin` — adjust to wherever `uv`/`cargo`/`node` actually
live on your `$PATH` if verify commands fail with "command not found" once
you're running real tasks.

## 4. Secrets

Copy the two example files and fill them in — both are gitignored, so real
secrets never land in git:

```bash
cp .env.example .env
cp fused-memory/.env.example fused-memory/.env
```

| File | Loaded by | Key vars |
|---|---|---|
| `.env` (repo root) | The orchestrator process (`load_dotenv()` at its `WorkingDirectory`, the repo root — every `orchestrator run` and every `orchestrator-*.service` unit) | `OPENAI_API_KEY`; `CLAUDE_OAUTH_TOKEN_*` (optional pool — see below); `DARK_FACTORY_ROOT` if you did not clone to `/home/leo/src/dark-factory` |
| `fused-memory/.env` | The fused-memory systemd unit (`dotenv` from its own `WorkingDirectory`) | `OPENAI_API_KEY` (**required**); `FALKORDB_URI` / `QDRANT_URL` (optional — sensible defaults below); `DARK_FACTORY_ROOT` if applicable |

The two files mirror each other (`.env.example` and
`fused-memory/.env.example` both carry the same core keys, since
fused-memory reads its own copy independently of the repo root one) — keep
them in sync, or symlink one to the other.

- **`OPENAI_API_KEY`** — required. No default; fused-memory refuses useful
  work without it (embeddings + extraction LLM for both Graphiti and Mem0).
- **`MEM0_TELEMETRY=false`** — recommended in both files; disables Mem0's
  telemetry phone-home.
- **`FALKORDB_URI`** — defaults to `redis://localhost:6379`; only set this if
  you're running FalkorDB somewhere other than the bundled `docker-compose`.
- **`QDRANT_URL`** — defaults to `http://localhost:6333`; same caveat.
- **`RECON_ESCALATION_PORT`** — defaults to `8103`; fused-memory's own
  reconciliation-integrity escalation queue port. Leave it alone unless it
  collides with something else on your host.
- **`DARK_FACTORY_ROOT`** — **set this if you cloned dark-factory to
  anywhere other than `/home/leo/src/dark-factory`.** Both
  `fused-memory/config/config.yaml`'s `usage_cap.accounts_file` and
  `orchestrator/src/orchestrator/defaults.yaml`'s equivalent hardcode
  `${DARK_FACTORY_ROOT:/home/leo/src/dark-factory}/config/usage-accounts.yaml`
  as their fallback — without the env var on a different path, they'll try
  to read a file that isn't there, which leaves the pool empty (see "Optional:
  multi-account OAuth pool" below for the single-user routes).
- **Side-tooling keys** (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`,
  `PERPLEXITY_API_KEY`, `HF_DOWNLOAD_TOKEN`, `RUNPOD_API_KEY`) appear
  commented out in `.env.example` for optional eval harnesses and auxiliary
  scripts only — **not** needed for the core factory (agents authenticate
  via the Claude Code CLI's own OAuth, never `ANTHROPIC_API_KEY`).

### Multi-account OAuth pool

`usage_cap` is enabled in the shipped configs, so the factory expects a pool
(or an explicit single-user opt-out, below). `config/usage-accounts.yaml` lists
accounts by name and the **env var name** holding each one's OAuth token
(never the token itself):

```yaml
accounts:
  - name: max-a
    oauth_token_env: CLAUDE_OAUTH_TOKEN_A
  - name: max-b
    oauth_token_env: CLAUDE_OAUTH_TOKEN_B
```

For each account, generate a long-lived OAuth token (`claude setup-token`)
and put it in `.env` as `CLAUDE_OAUTH_TOKEN_A=...`, `CLAUDE_OAUTH_TOKEN_B=...`,
etc. Absent this file (or an absent env var for every listed account), the
pool is empty and every invocation raises. For a single-user setup, use one of
the two supported routes described in `OPERATIONS.md` ("Multi-account failover
(`usage_cap.*`)"); see it too for the failover/capacity model.

## 5. Start backing stores

Already done once by `setup-host.sh` (§3.2 above), but the direct form:

```bash
cd fused-memory/docker
docker compose up -d falkordb qdrant
```

- **FalkorDB** (Redis-protocol graph database — not Neo4j; it's the only
  backend Graphiti is configured for here) on `6379`.
  - It persists to `fused-memory/data/falkordb` with both RDB snapshots and
    an append-only file (`appendfsync everysec`), enabled by `REDIS_ARGS` in
    the compose file. The query `TIMEOUT 30000` is set by `FALKORDB_ARGS`
    there too, and the image is pinned by digest. The compose file is the
    only durable home for these settings: a runtime `CONFIG SET` is lost on
    the next container restart, so never treat one as the fix.
  - After setup, the fused-memory unit brings FalkorDB up through
    `scripts/falkordb_aof_gate.py`, which recreates the container only onto a
    current AOF (`OPERATIONS.md` "FalkorDB settings and the recreate gate").
  - Integration tests, the offline lane and evals write to a second,
    disposable FalkorDB, `falkordb-scratch` on `127.0.0.1:6380`, which
    `setup-host.sh` starts, Docker keeps running, and nothing else starts
    (`OPERATIONS.md` "The scratch FalkorDB").
- **Qdrant** (vector store for Mem0) on `6333` (HTTP) / `6334` (gRPC).

A third compose service, `fused-mcp`, builds and runs fused-memory itself
inside Docker — it exists but is **not** the normal path; fused-memory runs
as a systemd user service instead (§6). Ignore `fused-mcp` unless you have a
specific reason to containerize the server.

Verify:

```bash
docker compose exec falkordb redis-cli ping   # → PONG
docker compose exec falkordb redis-cli CONFIG GET appendonly   # → appendonly / yes
docker compose exec falkordb redis-cli GRAPH.CONFIG GET TIMEOUT   # → TIMEOUT / 30000
curl -sf http://localhost:6333/readyz && echo ok
```

## 6. fused-memory service

fused-memory is the single shared MCP server behind Graphiti + Mem0 + task
management — one instance serves every project on the machine.

```bash
systemctl --user daemon-reload
systemctl --user enable --now fused-memory
```

(`setup-host.sh` already did this if `fused-memory/.env` existed at the time
it ran; otherwise re-run the two commands above now that you've written it.)

- Config: `fused-memory/config/config.yaml` (`${VAR}` / `${VAR:default}`
  expansion from `fused-memory/.env`).
- `DASHBOARD_KNOWN_PROJECT_ROOTS` — an `Environment=` line on the
  **installed** unit (`~/.config/systemd/user/fused-memory.service`), a
  comma-separated list of every project root fused-memory's reconciliation
  loop is allowed to touch. The committed template defaults to this repo
  only; every additional project you onboard gets appended here (`/factory-init`
  does this for you — see §9).
- Health check:

```bash
curl -sf http://127.0.0.1:8002/health && echo healthy
journalctl --user -u fused-memory -f   # tail logs
```

The MCP endpoint itself is `http://127.0.0.1:8002/mcp` (wired into Claude
Code sessions via each project's `.mcp.json`). fused-memory listens on
loopback only by design, so a connect on the machine's LAN or tailnet
address is refused; see `OPERATIONS.md` §"Network exposure check".

## 7. Dashboard + watchdog units

```bash
systemctl --user daemon-reload
systemctl --user enable --now dark-factory-dashboard
systemctl --user enable --now dark-factory-dashboard-watchdog.timer
systemctl --user enable --now orchestrator-watchdog.timer
```

`setup-host.sh` enables these but does not start the dashboard by default —
start it explicitly the first time. Once running:

- Dashboard UI: `http://127.0.0.1:8080` (task/escalation/memory state, polled
  live from fused-memory + each registered orchestrator).
- `DASHBOARD_SAMPLERS` — an optional `Environment=` line on the dashboard
  unit, `on` or `off` (case-insensitive, surrounding whitespace ignored).
  Unset means `on`; any other value fails dashboard startup with a
  `ValueError` naming the variable. `off` stops the three background samplers
  (`dashboard/src/dashboard/loops.py::_burndown_loop`, `::_metrics_loop` and
  `::_quality_loop`), the only writers of the history the charts read
  (`data/burndown/burndown.db`, `metrics.db`, `quality.db`): every page still
  serves, but that history stops accruing while the switch is off. Leave it
  unset in production; the test suite is what runs with it off. The committed
  unit does not set it, so an installed `Environment=DASHBOARD_SAMPLERS=` line
  is reported as drift by the unit-parity check (`OPERATIONS.md`
  §"Dashboard unit-parity check") and a drop-in carrying it as an override.
  A `scripts/setup-host.sh` re-render drops the line, because the renderer
  keeps only the dashboard's host-local names
  (`scripts/systemd_unit_parity.py::ENV_POLICY`), and `DASHBOARD_SAMPLERS` is
  not one.
- `dark-factory-dashboard-watchdog.timer` curls `/healthz` every 30s and
  restarts the dashboard if it wedges.
- `orchestrator-watchdog.timer` TCP-probes every *enabled* orchestrator's
  escalation port every 60s and revives a wedged or dead-but-enabled unit;
  it also runs a fleet-wide staleness pass (at most one redeploy per 8h) —
  see `OPERATIONS.md` for the full fleet-redeploy model. It silently skips
  disabled units, which is why disabling the not-yours units in §3 is safe.

## 8. Skill wiring

Dark Factory's operator workflows are Claude Code **skills**, and there are
two independent wiring mechanisms — know both, because `setup-host.sh` only
completes one of them fully:

1. **`~/.claude/commands/*.md` symlinks** — the classic slash-command
   mechanism, one symlink per `SKILL.md` (plus a `*-references` directory
   symlink for skills that have one). `setup-host.sh` §9 wires: `orchestrate`,
   `reflect`, `unblock`, `unblock-low-risk`, `review`, `review-briefing`,
   `escalation-watcher`, `recon-escalation-watcher`, `merge-queue`, `spawn`,
   `study`, `do`, `census`, `warm`. This step is idempotent — safe to re-run
   after pulling skill changes.
2. **`~/.claude/skills/<name>/` symlinks** — the newer, self-contained Skill
   directory mechanism (a `SKILL.md` plus `references/`/`scripts/` living
   together in one folder, matched as a directory rather than a single
   file). `setup-host.sh` wires exactly four this way: `factory-init`,
   `prd`, `hotspot-survey`, `review-all`.

Both are idempotent `ln -sfn` symlinks back into this repo's `skills/`
directory, so a `git pull` here is picked up immediately — no re-run needed
unless a *new* skill is added (then re-run `setup-host.sh`, or symlink it
yourself: `ln -sfn <dark-factory>/skills/<name> ~/.claude/skills/<name>`).
Two roles are deliberately **not** operator-invocable and have no symlink at
all — `escalation-watcher-auto` and `unblock-auto` are sub-agent-only,
launched internally by the orchestrator and by `/escalation-watcher`
respectively.

Confirm the wiring landed:

```bash
ls -la ~/.claude/commands/ | grep -E 'orchestrate|review|unblock|reflect|merge-queue'
ls -la ~/.claude/skills/ | grep -E 'factory-init|prd|hotspot-survey|review-all'
```

## 9. Onboard your first project — `/factory-init`

In a Claude Code session (anywhere; it'll confirm the target path with you),
run:

```
/factory-init /path/to/your-project
```

This is the skill that turns an arbitrary git repo into an orchestrator
target. It works through 8 stages:

0. **Preflight** — confirms dark-factory itself is installed and its backing
   services + fused-memory are healthy (it does **not** install dark-factory
   — that's everything above).
1. **Identify the target** — the path you gave, or your cwd; must not be
   dark-factory itself.
2. **Ensure a git repo** — at least one commit on `main` (the orchestrator
   branches task worktrees from `main`).
3. **Choose a `project_id`** — the directory basename, lowercased, hyphens →
   underscores (e.g. `my-solar-challenge` → `my_solar_challenge`), collision-checked
   against existing projects.
4. **Choose an escalation port** — every project shares fused-memory's
   `8002`, but each needs its **own, unique escalation port**. The skill
   runs `skills/factory-init/scripts/find_escalation_port.py`, which reserves
   `8002`/`8103`, scans known project configs for ports already in use, and
   proposes the lowest free port **≥ 8100**.
5. **Write the per-project config** *into the target repo*:
   `dark-factory-orchestrator.yaml`, `.mcp.json`, `.envrc`, `.gitignore`
   additions, a `.claude/settings.json` with `BASH_MAX_TIMEOUT_MS`, and (if
   the directory name has a hyphen) a `CLAUDE.md` project_id pin.
6. **Register with fused-memory** — see the hard warning immediately below.
7. **Route by code presence** — existing code → `/review-briefing` then
   `/review`, then *offers* `/prd`; greenfield → a goals discussion, then
   1–5 `/prd` runs to queue the first task batch.
8. **Optional supervised systemd unit** — only after tasks are pending (see
   §10 below and "First run").

### ⚠️ Hard warning: register before you queue

**Stage 6 (fused-memory registration) must complete — and fused-memory must
be restarted onto it — before Stage 7 files a single task.** fused-memory's
write path accepts any `project_id`, but its reconciliation loop hard-rejects
any id it doesn't recognize (`UnknownProjectError`) and does **not**
quarantine the bad event — an unregistered or mistyped id filed against a
task status-change can **poison the recon event buffer permanently**. Never
queue a task "just to test it" against a project that hasn't been through
Stage 6.

Registration means appending the target's absolute path to
`DASHBOARD_KNOWN_PROJECT_ROOTS=` on the **installed** `fused-memory.service`
(and, for parity, `dark-factory-dashboard.service`), `daemon-reload`, and
`systemctl --user restart fused-memory` — which **severs your current
session's fused-memory MCP connection** (expected; new sessions reconnect
fine).

### The generated `dark-factory-orchestrator.yaml`

Minimal shape (see `skills/factory-init/references/config-templates.md` for
the full annotated version and a verify-command cookbook per stack):

```yaml
project_root: "<TARGET>"

fused_memory:
  url: "http://127.0.0.1:8002"
  project_id: "<PROJECT_ID>"
  server_command: []

escalation:
  queue_dir: "data/escalations"
  port: <PORT>          # >= 8100, unique, must match .mcp.json

test_command: "<TEST_CMD>"
lint_command: "<LINT_CMD>"
type_check_command: "<TYPECHECK_CMD>"

git:
  main_branch: "main"
  branch_prefix: "task/"
  remote: "origin"
  worktree_dir: ".worktrees"
```

Must-set keys: `project_root`, `fused_memory.project_id`, `escalation.port`,
and the three verify commands. Everything else falls back to
`orchestrator/src/orchestrator/defaults.yaml`.

**pip/venv worktree caveat:** the three verify commands run **inside a
fresh git worktree** of the target project — so a project that's
editable-installed into a local `venv/` (gitignored) has no importable
package inside that worktree, and bare `pytest`/`mypy` will fail there with
import errors. Either add a `scripts/verify.sh` that provisions a
per-worktree env before running the tool (point the verify commands at it),
or switch the project to `uv run pytest` / `uv run mypy`, which resolves and
installs into an ephemeral env per invocation. Don't ship verify commands
that silently can't run under the orchestrator.

## 10. First run

**Recommended (production posture): a supervised systemd unit.** This is
`/factory-init`'s Stage 8, detailed in
`skills/factory-init/references/supervised-unit.md`. Only do this **after**
your project has at least one `pending` task — an orchestrator started
against an empty/all-done tree exits immediately with "No pending tasks
found," and under watchdog supervision that becomes a 60-second crash-loop.

```bash
# confirm there's something to do first:
cd dark-factory
uv run --project orchestrator orchestrator status --config /path/to/your-project/dark-factory-orchestrator.yaml
# → should show >= 1 `pending` task

cp scripts/orchestrator-reify.service ~/.config/systemd/user/orchestrator-<name>.service
# edit WorkingDirectory / ExecStart / ExecStartPre paths for your project + host
systemctl --user daemon-reload
systemctl --user enable --now orchestrator-<name>.service
```

**Ad-hoc / debug path:** run it directly in the foreground, useful for a
first smoke-test or when actively debugging:

```bash
cd dark-factory
uv run --project orchestrator orchestrator run --config /path/to/your-project/dark-factory-orchestrator.yaml
```

**There is no auto-discovery, by design.** `orchestrator run` refuses to
start without an explicit `--config` (or `ORCH_CONFIG_PATH` env var) —
a past incident ran an orchestrator against the wrong project for 12
hours and lost work; the hard guard is deliberate. Never set
`ORCH_CONFIG_PATH` globally in your shell profile — that reintroduces the
exact same hazard for whichever project you happen to `cd` into next.

**`direnv` note:** `/factory-init` writes an `.envrc` in the target repo
that exports the right `ORCH_CONFIG_PATH` for that directory. It's inert
until you install [`direnv`](https://direnv.net/) (`sudo apt install
direnv` + the shell hook) and run `direnv allow` once inside the target —
without it, pass `--config` explicitly every time, which is perfectly fine.

## 11. Verify it's alive

```bash
# Task tree + status for a specific project
cd dark-factory
uv run --project orchestrator orchestrator status --config /path/to/your-project/dark-factory-orchestrator.yaml

# Or via the MCP tools inside a Claude Code session:
#   get_statuses(project_root="/path/to/your-project", page_size=50)

# Dashboard — visual view of tasks/escalations/memory across all projects
xdg-open http://127.0.0.1:8080   # or just open it in a browser

# Live logs
journalctl --user -u orchestrator-<name>.service -f
journalctl --user -u fused-memory -f

# Fleet-wide health, read-only (no mutation)
python3 scripts/orchestrator-watchdog.py --report
```

`--report` prints per-unit start time, newest watched commit, verdict, time
since the last verified fleet deploy, and whether a merge is currently
in-flight (which would defer the next drain-aware redeploy) — reach for it
before manually restarting anything.

## 12. Optional: a remote merge-verify host

By default every merge verify runs locally, on the same host as the
orchestrator. A project under enough load to want a second machine's CPU can
instead dispatch merge verification to a second host over ssh. This is an
optional throughput lever, not a requirement for a working install — skip
this section unless you need it.

What a verify host must provide is written down once, as a table of
requirements in `scripts/deploy/verify_host_contract.py`
(`verify_host_contract.py requirements --titles` lists it; this section does
not restate it). Two scripts read that table: `provision_verify_host.sh`
converges a host onto it and `check_verify_host.py` checks a host against
it. Neither names a machine. Everything specific to one host comes from a
private roster file.

### The roster file

The roster names this workstation's verify hosts, their users and their
paths, so it is never tracked. It lives at
`$XDG_CONFIG_HOME/orchestrator/verify-hosts.yaml`
(`~/.config/orchestrator/verify-hosts.yaml` when `XDG_CONFIG_HOME` is unset),
or wherever `ORCH_VERIFY_HOSTS_FILE` points. Its shape is
`config/verify-hosts.example.yaml`, with placeholder names: one entry per host
(ssh alias, Dark-Factory checkout, gate root, wrapper defaults) and under it
one entry per project (git remote, `config_path`, and `host_config`, the
per-host YAML below). The parser,
`orchestrator/src/orchestrator/verify_host_roster_file.py`, refuses an
unknown key, a duplicated key or an empty document rather than reading fewer
hosts. Anchors and merge keys (`<<: *anchor`) work as in plain YAML, so hosts
can share a project block and override single keys.

**A host may waive a requirement it is ruled exempt from.** Its optional
`waived` map takes a requirement id to a one-line reason citing the ruling
(who ruled, when, and where it is recorded). The parser refuses a blank or
multi-line reason at every load, an orchestrator start included.
`check_verify_host.py` and the provisioning script's render refuse an id that
names no contract requirement. The checker then reports that row's `fail` as
`waived`, with the reason and what it observed. A waiver never turns an `ok`
or a `warn` into `waived`, never hides another row's `fail`, and never covers
a row whose host went unobserved: that row still fails.

Add `waived` to the roster only once every orchestrator on this workstation
runs a commit whose parser knows the key. An older one refuses the whole
roster, so its next start or reload fails.
`scripts/orchestrator-watchdog.py --report` shows which commit each runs.

**The orchestrator reads it at start.** Each orchestrator takes its own
project's hosts, keyed on `fused_memory.project_id`, as its runner list
(`orchestrator/src/orchestrator/config.py::load_config`):

- An absent file means no roster hosts.
- A roster that cannot be located, because none of `ORCH_VERIFY_HOSTS_FILE`,
  `XDG_CONFIG_HOME` and `HOME` is set, fails the load.
- A file that fails to parse fails the start. At a reload, it fails the reload
  and the live config is kept.
- A roster edit is restart-tier until task γ: a reload reports it as
  `verify_runners` under `restart_required`.
- A project's hosts have one home. If the project also has an inline
  `verify_runners` block or a non-empty `ORCH_VERIFY_RUNNERS`, the load fails
  and names both. `ORCH_VERIFY_RUNNERS='[]'` declares no inline runners, and it
  shadows a yaml block. An `ORCH_VERIFY_RUNNERS` stopgap for a project the
  roster already names must be removed before an orchestrator that reads the
  roster (task 11734) is deployed, or its next start fails.
- Runner names must be unique, and none may be `local`, the local slot's name.
- `task_slots` and `trust` are read but have no effect until tasks γ and δ.

### What lives on the remote host

- **The project checkout**, at the `project_root` its `host_config` names,
  kept in sync with the dispatching workstation's `main` (see "Provisioning
  the remote host" below for how it gets refreshed). It is an independent full
  clone, not a linked worktree of the dispatcher. Verify itself does not run
  directly in this clone — each `verify-merge` materialises a worktree under
  it (`GitOps.acquire_host_verify_worktree`), a fresh `_merge-<uuid>` per
  invocation or a reused warm one; see "Warm vs. ephemeral verify
  worktrees" below.
- **`receive.denyCurrentBranch = updateInstead`**, set on that checkout
  (`git config receive.denyCurrentBranch updateInstead`; the provisioning
  script's `checkouts` step sets it, and creates a missing checkout on the
  branch its `host_config` names as `git.main_branch`, `main` by default).
  This is required
  because the dispatcher's best-effort keep-alive push targets
  `<main-branch>:refs/heads/<main-branch>` — the configured `git.main_branch`
  (`str`, default `main` — it has no unset state) — which is the branch the
  remote checkout has checked out, and git refuses to accept a push to a
  checked-out branch by default. The `RemoteRunner(main_branch=...)`
  argument is always populated from `git.main_branch` in production —
  `verify_hosts.py::remote_runner_for` is the sole production site that
  constructs a `RemoteRunner` (merge verifies reach it through
  `build_remote_runners`, task verifies through `remote_runner_factory`, and
  `orchestrator verify-host-preflight` through
  `verify_host_preflight.py::production_runner_builder`), and
  it always passes `main_branch=config.git.main_branch` — so this push, and therefore the
  `updateInstead` requirement, is not optional. `RemoteRunner`'s
  `if self._main_branch:` skip exists only for direct construction with
  `main_branch=None` (tests), which a config-driven dispatch never does.
  `updateInstead` tells git to update the
  working tree in place instead of rejecting the push. When that push is
  rejected (typically a non-fast-forward — the remote's own `main` moved),
  the dispatcher retries **once** with a **force** refspec
  (`+<main-branch>:refs/heads/<main-branch>`) to restore mirror semantics;
  worth knowing before treating `updateInstead` as a passive convenience,
  since a force push can overwrite whatever is currently on that checked-out
  branch. The **load-bearing** push — the actual commit under verification —
  goes to a separate, namespaced ref instead, `refs/merge-verify/<request-id>`,
  which is never checked out and so needs no such configuration.
  Before that push, every remote verify (merge and task alike) also mirrors
  the project checkout's local tags (`refs/tags/*:refs/tags/*`) to the
  runner's `git_remote` (`verify_runner.py::RemoteRunner._mirror_tags`), so a
  test that gates on a release tag sees the same tag set on both hosts. A
  remote tag pointing elsewhere is force-mirrored and announced with a
  `runner_synced` event of kind `project_tag_mirror`; a host that refuses the
  tags is benched rather than verifying with a lagging tag set. Tags that
  exist only on the remote are left in place, not pruned.
- **The orchestrator wrapper**, at `/usr/local/bin/orchestrator`
  (`VERIFY_HOST_WRAPPER_PATH` moves it), needed because a non-interactive
  `ssh host cmd` does not source `~/.bashrc`/`~/.profile`, so a bare
  `orchestrator` would not otherwise resolve on PATH. It is rendered from the
  tracked template `scripts/deploy/verify-host-wrapper.template.sh`, never
  hand-written: it exports the dispatcher's own tool PATH
  (`verify_runner.py::REMOTE_TOOL_PATH_PRELUDE`) and the host's
  `wrapper_env` defaults, logs a START and an EXIT line (to
  `~/.local/state/orchestrator/wrapper.log`, rolled to `wrapper.log.1` once it
  passes 4 MiB, so it stays bounded), and runs the
  Dark-Factory checkout's venv entry point.
  **The shim contract (task 6565).** The run line is
  `"${ORCH_GATE_BIN:-<df_checkout_path>/.venv/bin/orchestrator}" "$@"`.
  The dispatcher prefixes every remote `orchestrator` call with
  `env ORCH_GATE_BIN=<gate checkout>/.venv/bin/orchestrator`, which is how a
  verify runs in the dispatcher's own immutable gate checkout rather than in
  whatever the shared tree holds; with `ORCH_GATE_BIN` unset the wrapper runs
  the shared tree exactly as before. A wrapper that ignores the variable is
  caught by the handshake (below) and benches the host. The provisioning
  script's `wrapper` step installs the render atomically and probes it with
  `ORCH_GATE_BIN=/bin/echo`; a hand-written wrapper from before the template
  is brought onto the contract in place by
  `scripts/deploy/install_laptop_gate_shim.sh` (`--check` is read-only). The
  dispatcher's `ensure-gate` call resolves `orchestrator` through this same
  wrapper.

**The shared Dark-Factory checkout on a verify host is no longer the code a
verify runs.** It is the *source* the per-sha gate checkouts are cloned from
(`verify_runners[].df_checkout_path`) and the fallback the shim runs when
`ORCH_GATE_BIN` is unset. Refreshing it (the next subsection) no longer
upgrades the verify code of any project, and a stale shared tree no longer
produces a stale gate. Each dispatcher pushes its own deployed commit to
`refs/gate/<sha>` in that repository and verifies in an immutable checkout of
that commit under `gate_checkouts_path`; DF and reify at different commits
use different directories, at the same commit they share one.

### Provisioning the remote host

```bash
scripts/deploy/provision_verify_host.sh <host>                # every step, then the checker
scripts/deploy/provision_verify_host.sh <host> --dry-run      # print each step and its parameters; no ssh
scripts/deploy/provision_verify_host.sh <host> --sync-config  # reinstall only the per-host YAML files
```

`--roster FILE` reads another roster. The steps are the contract's
requirement ids in table order (`--list-steps` prints them), and the script
refuses to run when any id lacks a step or any step lacks an id. Every step
is idempotent, so a re-run is safe. Privilege
goes through `sudo -n` only: a refusal stops the step and prints the command
to run by hand. What no script can change (Landlock, free disk, an existing
credential file) is left to the closing `check_verify_host.py` run, whose
exit code a full run returns.

The gate checkouts need no manual refresh, and the `checkouts` step pushes
this checkout's `main` into the Dark-Factory tree and syncs it. To refresh a
project checkout (or the Dark-Factory tree) by hand, fast-forward it to the
workstation's `main` with a plain `git fetch && git reset --hard origin/main`
— never `git clean`; leave whatever untracked paths are already on that host
alone — then re-provision the environment at the new commit:

```bash
<uv path> sync --all-packages
npm ci
```

- **Always `--all-packages`, never a bare `uv sync`.** A Dark-Factory
  checkout is a **uv workspace** (the gate builder does this itself for each
  gate checkout), and a bare `uv sync` exits `0` while
  *pruning the other members' console scripts* — including the
  `orchestrator` entry point this host exists to expose (task 4539). Losing
  it turns every subsequent dispatch into a silent `rc=127`.
- **`npm ci`** installs the pinned `npx pyright` (and anything else the
  repo-root `package-lock.json` carries) — needed the same way it is on the
  workstation (§1).
- **Non-login-ssh PATH trap:** a plain `ssh <host> '<uv path> sync ...'` can
  fail `rc=127` for a reason that has nothing to do with the command itself
  — a non-interactive, non-login ssh session does not source
  `~/.bashrc`/`~/.profile`, so a tool installed under, e.g., `~/.local/bin`
  is simply not on `PATH` yet. The scripts and the wrapper avoid it by
  exporting `REMOTE_TOOL_PATH_PRELUDE` first. By hand, invoke the tool by
  absolute path (as above) or export `PATH` first; don't mistake the
  resulting `127` for a broken install.

### Checking the host answers

```bash
scripts/deploy/check_verify_host.py <host> [--roster FILE] [--json]
```

It observes this workstation (the reference a host is held to: time zone,
locale, uv and node versions) and then the host, over the dispatcher's own
ssh options, and prints one row per contract requirement: `requirement`,
`verdict` (`ok`, `fail`, `warn` or `waived`), `observed` and `needed`. A
`waived` row failed a requirement the host's roster entry waives, and does not
fail the check. It exits 0 iff no row fails, 1 when one does, and 2 on a usage
or roster error. Its
`network` row is `RemoteRunner.health()`'s `ssh <host> true` under the same
options, so it fails fast on an unreachable host where a hand-run ssh
without `ConnectTimeout`/`ServerAlive*` would hang. Its `wrapper` row runs
the shim probe: with `ORCH_GATE_BIN=/bin/echo` the wrapper must print its
own argument back, which is what `/bin/echo` answers when the wrapper really
ran `$ORCH_GATE_BIN`.

The real handshake needs no hand-run: the dispatcher's `ensure-gate`
publishes its commit, builds or reuses the gate checkout, and compares the
gate's `gate-identity` (`code_sha` and a fingerprint of the verify wire
shapes) with its own before any verify is spent. `RemoteRunner.health()`
swallows every exception and returns `False`, so on the dispatcher's side a
transport error and a live-but-failing host look identical; the checker's
rows tell them apart.

**A passing check proves the host is ready, not that it runs your code.**
Code currency is no longer a property of the remote checkout: every verify
runs in a gate checkout of the dispatcher's deployed commit, and the
handshake above refuses a gate whose identity differs from the dispatcher's.
That closes the old failure where the remote ran its own tree's timeouts,
admission logic and breadth handling. A host that cannot produce a matching
gate is benched in the `skew` class rather than silently verifying with other
code; see `OPERATIONS.md` §"Reading a verify-host bench". (The module set was
already authoritative from the wire spec since task 4536:
`verify_runner.py::run_merge_verify_on_worktree` installs the dispatcher's
set over the remote's own discovery walk.)

### The per-host YAML

The remote-side config is rendered from the roster, never hand-edited on the
host. The provisioning script's `per_host_yaml` step writes each project's
`host_config` mapping verbatim, under a header saying edits are overwritten,
to that project's `config_path`. To change it, edit `host_config` in the
roster and run `provision_verify_host.sh <host> --sync-config`; the
checker's `per_host_yaml` row fails for a file that differs from a fresh
render. `host_config` must carry an absolute `project_root`, and the verify
scope's memory cap is its `verify_cgroup_memory.max_gib`.

`config_path` conventionally names `~/.config/orchestrator/<project>-<host>.yaml`,
but that path is **pure operator convention — nothing in the code discovers
it.** It is threaded through explicitly: the workstation's
`verify_runners[].config_path` names it, passes it as
`orchestrator verify-merge --config <path>`, and the ordinary `load_config`
resolution on the remote takes it from there (`--config` wins over
`ORCH_CONFIG_PATH`). The roster requires it, because the render is installed
there.

**Load-bearing vs. inert.** The dispatcher's spec is applied onto this
file by `orchestrator/src/orchestrator/verify_spec_shared.py::apply_spec_to_host_config`,
the one apply path since task 6667. It sets only
`merge_verify_workspace`, `merge_verify_breadth`, the three verify
commands (when the spec carries a `global_verify_command` — see below),
the module set (the task-4536 `_module_configs` overwrite), and
`verify_cold_preprovision_command`: a non-empty dispatcher value replaces
this file's, an empty one leaves this file's in force. It also merges
`verify_env` (see below). Every other verify-behaviour key comes from
**this file** and is genuinely load-bearing: `project_root`, the `git.*`
block, `verify_env`, and the full timeout/concurrency/admission/cgroup
surface — `verify_command_timeout_secs`, `verify_cold_command_timeout_secs`,
`merge_verify_cold_command_timeout_secs`, `verify_timeout_retries`,
`concurrent_verify`, `max_concurrent_module_verifies`, the
`verify_admission_*` and `verify_clock_stop_*` families, `cpu_governance`,
and `scope_cargo`. A `verify_cold_preprovision_command` here is a fallback
only, honoured when the dispatcher ships `''` (an unconfigured or
pre-6127 dispatcher). Scheduler, routing, budget, and escalation sections are the
genuinely inert ones for this subcommand and can be left at whatever
value (or omitted) without effect; don't spend effort keeping those
sections in sync with the workstation.

**Never restate `test_command`/`lint_command`/`type_check_command` in
this file — in both branches, a wire copy overrides whatever is set
here.**

- A project with **registered module configs** has its per-module
  commands travel inside the `MergeVerifySpec` the workstation sends with
  every dispatch, reconstructed remotely by `run_merge_verify_on_worktree`.
- A project with **zero** registered module configs is *not* a fallback
  case: whenever the dispatcher has a global `test_command`/
  `lint_command`/`type_check_command` set, `build_merge_verify_spec`
  ships it as the spec's `global_verify_command` — the fix for the
  fidelity hole behind incident 966f23a6 (INV-1, task 2883) — and
  `run_merge_verify_on_worktree` applies it *over* the reconstructed
  remote config.

Either way, whatever is written here is a **second copy, free to drift**
from what the wire actually carries — and restating it doesn't error or
even drift loudly, it just silently does nothing: an operator who edits
this file to change the remote gate observes no change, because the
dispatch always wins.

The one honest edge case: `global_verify_command` is sourced only when
the dispatcher *has* a global command set. A project with neither module
configs nor globals ships no commands in the spec at all — but such a
project has no gate of its own on the workstation either, so commands set
here would make the remote run a gate the workstation itself never runs.
That's divergence from the workstation, not a legitimate fallback;
"don't restate" holds regardless.

**`verify_env` behaves differently from the three commands above: the
spec merges into it rather than replacing it, on either branch.** Since
task 5496, `apply_spec_to_host_config` sets `verify_env` to this file's
effective `verify_env` with the spec's `verify_env` laid over it. The spec
wins on a conflicting key, because these keys select tests, and a key only
this file sets survives. `_resolve_verify_env` starts from that merged map
(plus the authoritative `DF_VERIFY_ROLE` stamp). On a project **with**
registered module configs, a module's own `verify_env` (threaded in by
`_module_config_from_command`) is merged on top as well. Either way, a key
set only here has real, non-silent effect — unlike restating a command, it
is never overridden into a no-op.

### Warm vs. ephemeral verify worktrees

`git.persistent_merge_worktree` controls what a `verify-merge` invocation
materialises its detached checkout into. **Off** (the default): every
invocation gets its own fresh `<worktree_dir>/_merge-<uuid>`, used once and
discarded. **On:** invocations on that host instead reuse one fixed-path
warm worktree, `<worktree_dir>/_merge-verify`, resetting it in place each
time — trading the cost of materialising a worktree from scratch for
reuse of whatever build caches already live inside it.

Two things to settle before turning it on for a project — one about how
the serial-lane constraint is actually enforced, one about whether the
reuse is worth having at all:

1. **Set the knob on both sides together — but do not expect startup to
   catch you if you don't.** The knob belongs on **both** the dispatching
   workstation and the remote host, because each side reads its own copy
   and they describe one shared physical constraint. What actually
   enforces that constraint, though, is the remote's *runtime* lane lock:
   contention there turns into an aborted verify rather than a race (see
   the failure mode below).

   It is worth being precise about what does **not** back you up here,
   because the name suggests otherwise. There is a fail-closed config-time
   guard, `merge_lane/liveness.py::enforce_persistent_worktree_serial_lane`,
   which raises `PersistentWorktreeConfigError` when the per-host worst
   case `ceil(merge_ahead_bound / num_hosts)` exceeds `1` (PRD §A
   invariant 4) — but at its only production call site
   (`harness.py`, `_start_merge_worker`) it is invoked as
   `enforce_persistent_worktree_serial_lane(config, merge_ahead_bound=_k,
   num_hosts=_k)`. Because `num_hosts` equals `merge_ahead_bound`, the
   per-host bound is `ceil(K/K) = 1` for every `K`, and the refusal branch
   is structurally unreachable as wired today; the harness comment says so
   outright ("each of the K hosts gets its own serial lane so per-host lane
   bound = ceil(K/num_hosts) = 1"). Treat that guard as protecting the
   invariant *by construction*, not as a net that will refuse a bad
   concurrency budget at startup — it will not fire. The runtime lock
   below is the enforcement that actually runs.
2. **The project's cold-preprovision cost must be high enough to make
   reuse worth wanting.** If a project pays a full dependency
   install/build on every cold verify (a `verify_cold_preprovision_command`
   with no in-process memoisation across invocations — which is exactly
   what a stateless `ssh host orchestrator verify-merge ...` dispatch is),
   warm reuse is what makes that cost bearable. A project with a cheap cold
   path gets little from the knob and takes on the concurrency constraint
   for nothing.

**Failure mode if you set it on the remote alone:** not a race. The
remote's own `verify-merge` serialises the span itself, under a
bounded-wait `fcntl.flock` on the shared `_merge-verify.lock` lane lock
(plus a compat co-lock held across the span), whenever *its own* copy of
the knob is on (task 2306 α, converged in task 2830). On contention it
returns a distinguished `flock_contention` result rather than ever
touching the tree — no second worktree gets materialised, no build runs
concurrently. The cost is throughput and pages, not corruption: the
dispatcher's `is_flock_contention_failure` check classifies that result,
files a born-at-L2 escalation, and blocks the merge (task 2307 β). A
remote-only flip trades a data race you don't get for repeated blocked
merges and pages you do — which is why "set the knob on both sides
together, or not at all" is still the right call, on a
throughput-and-paging basis rather than a corruption one.

**Dark Factory's answer, as a worked example (decided 2026-09-07, task
5051):** `false`. Two verified legs:

1. **Paging, the decisive leg — but read the premise carefully.** As
   configured *today*, `dark-factory-orchestrator.yaml` registers no
   `verify_runners` at all, so `enabled_verify_runners` is empty and
   `K = 1 + len(enabled_verify_runners) = 1` (`harness.py`). There is no
   remote verify host for two dark_factory verifies to contend on, and no
   `K=2`. So the immediate reason the knob is `false` is simply that the
   feature it tunes is not yet in use.

   The forward-looking reason is what makes `false` the right setting to
   *keep* — but not the mechanism this leg used to name. Once task D1
   registers the laptop runner, `K` becomes `2` — yet `HostAllocator` is
   documented and implemented as **one slot per host**
   (`self._slots[name] = _SLOT_FREE`; `acquire_remote` requires
   `_SLOT_FREE`), and both the merge worker and the drift detective
   (`merge_lane/drift.py`'s `acquire_local`/`acquire_remote`) dispatch through
   that same worker-lifetime allocator instance. So at `K=2`, ordinary
   allocator-mediated concurrency cannot by itself put two dark_factory
   verifies on the laptop together — a runtime "by construction"
   guarantee, parallel to the config-time one point 1 above establishes
   for the startup guard. `plans/merge-lane-throughput-prd.md`
   §"RULED 2026-09-03" retracts the arithmetic this leg used to lean on
   ("the decompose session's estimate of '1–3 blocked merges and L2 pages
   per day' without arbitration... was arithmetic on the false premise")
   and names `FLOCK_CONTENTION_CATEGORY` a **within-project orphan
   detector**, never a co-tenancy one — the
   realistic trigger is an orphaned lane lock (a stuck or crashed holder;
   `plans/laptop-warm-verify-flock-orphan-prd.md`, tasks 2306/2307) or a
   dispatch that bypasses the allocator (a manual `ssh host orchestrator
   verify-merge ...`), not two allocator-granted verifies sharing a host.
   That same ruling is why task C (5052), the proposed host-level
   arbitration, is **cancelled** — but a `flock_contention` event's actual
   cost, a born-at-L2 escalation and a blocked merge (below), still has no
   landed remedy, which is why `false` stays the setting to keep, on this
   narrower and verified basis.
2. **With the knob off**, `cli.py` is explicit — "Knob OFF -> lane_fd/
   compat_fd stay None -> byte-identical back-compat (no lock)" —
   concurrent verifies simply get disjoint ephemeral worktrees, no
   contention outcome at all.

The recorded **cost** of "no", which lands *once a runner is registered*
and not before: dark_factory sets a `verify_cold_preprovision_command`
(`uv sync --all-packages && npm ci …`), and `verify.py`'s
`_PREPROVISION_DONE` memo is in-process with a 5-minute TTL, so every
stateless `ssh host orchestrator verify-merge …` dispatch pays that
install cold. **Revisit path:**
after measuring that cost over its own 14-day window, and only by
flipping both sides together in the same change — never the remote
alone.

### What stays on the workstation

The runner list the orchestrator dispatches to lives on the **dispatching**
workstation, never on the remote host. The remote's per-host yaml (above) has
no knowledge of the pool it belongs to; the workstation is what decides which
hosts participate. That list is the project's entries in the roster file
(above). A project with no roster entry can declare it inline instead: either
the `verify_runners:` block in the dispatching project's own
`dark-factory-orchestrator.yaml`, or `ORCH_VERIFY_RUNNERS` in the
orchestrator's environment (the same entries as JSON). It cannot use both a
roster entry and an inline list. The environment ranks above the yaml
(`config.py::OrchestratorConfig.settings_customise_sources`), and keeps a
private host name out of a tracked file. Each inline entry carries the values
of one host's project entry in the roster.

Entry shape (`VerifyRunnerConfig`):

```yaml
verify_runners:
  - name: <short-id>              # the roster's host name
    ssh_host: <ssh-alias>         # used for git push and ssh invocations
    git_remote: <git-remote-name> # git remote pointing at the remote's PROJECT checkout
    config_path: <remote-path>    # passed as --config; omit (null) to let the
                                   # remote fall back to its own ORCH_CONFIG_PATH
    df_checkout_path: <remote-path>  # REQUIRED when enabled. Remote path of the
                                      # Dark-Factory repository the gate checkouts
                                      # are cloned from -- distinct from git_remote's
                                      # project checkout. The dispatcher pushes its
                                      # deployed commit there as refs/gate/<sha>.
    gate_checkouts_path: <remote-path>  # optional; absolute directory holding one
                                      # immutable checkout per deployed commit.
                                      # Default: the sibling `dark-factory-gate` of
                                      # df_checkout_path. Restart-tier.
    enabled: true
verify_drift_check_every_n_lands: 20   # companion setting: periodic remote/local
                                        # verdict cross-check cadence
```

Worked example, the `dark_factory` project of the example roster's
`example-verify-host`:

```yaml
verify_runners:
  - name: example-verify-host
    ssh_host: example-verify-host
    git_remote: example-verify-host
    config_path: /home/<user>/.config/orchestrator/dark_factory-example-verify-host.yaml
    df_checkout_path: /home/<user>/src/dark-factory
    gate_checkouts_path: /home/<user>/src/dark-factory-gate
    enabled: true
verify_drift_check_every_n_lands: 20
```

Four operator-facing facts:

- **`enabled: false` is the kill switch — no need to delete the block.**
  Every consumer reads runners through the `enabled_verify_runners`
  property (never `verify_runners` directly), which already filters to
  `enabled=True`. Disabling a runner is a one-line edit, and the config
  keeps its history of what's been tried.
- **`verify_runners` is restart-only, not hot-reloadable.** A config
  reload accepts the edit into the file but reports it under
  `restart_required` — see `OPERATIONS.md`'s config-reload tiers. Don't
  expect a live pool change from a reload alone.
- **`df_checkout_path` is required for an enabled runner, and an absolute
  path.** A runner that cannot be gated is a configuration error at load,
  not a dispatch through a shared tree. A process that has an enabled runner
  but cannot resolve its own deployed commit refuses to start, for the same
  reason.
- **The gate builder runs `uv sync --all-packages`; it does not run
  `npm ci`.** A commit that bumps `package-lock.json` still needs the Node-installed tools provisioned on the host ("Provisioning
  the remote host" above). Gate directories are built on first use of a
  commit (about a second warm, a minute cold), are marked ready only once
  their own binary answers the handshake for their commit, are never written
  after that, and are reaped when idle for 7 days (leftover trash after 1 day)
  by a detached sweep launched at most hourly per orchestrator process (never against a benched host: unreachable, skew or divergence) that touches only a root carrying the
  `.dark-factory-gate-root` marker. The dispatcher emits `runner_stale` then
  `runner_synced` (kind `gate_checkout`) when it had to build one.

For the environment-parity checklist between a workstation and a laptop
verify host, and day-2 operational notes for a live laptop runner, see
`docs/verdict-parity-report.md` (§1, §6) — this section covers the
generic wiring and precedence, not environment fingerprints or ongoing
operational notes, which already live there. For the full config
hot-reload tier reference, see `OPERATIONS.md`.

### Remote task verifies on the same host

A `verify_runners` host can also run implement-phase task verifies, once the
dispatching project moves `verify_task_host_policy` off its default `local`
(task 6670; keys and rollback in `OPERATIONS.md` §"Remote task verifies").
It is the same host in the same pool: one bench covers both lanes, and the
merge snapshot's host row names a task holding the host as `task_held_by`.
Before a project flips its policy:

- **The host's orchestrator must provide `orchestrator verify-task`**, the
  task-role sibling of `verify-merge` (it verifies on a fresh ephemeral
  worktree). Under the shim contract above it runs from the gate checkout of
  the dispatcher's own deployed commit, so it is present whenever the
  dispatcher has it; a wrapper that ignores `ORCH_GATE_BIN` runs the shared
  laptop checkout instead, which must then carry the subcommand too.
- **It needs the dispatching orchestrator's deployed sha, as merge verifies
  do.** A process that cannot resolve its deployed commit offers no remote
  host to task verifies, and every one runs locally.
- **Task-verify scopes share the project's systemd drop-in.** The scope name
  is `df-verify-<tag>-<uuid>.scope`, and
  `shared/src/shared/verify_scope_tag.py::scope_tag_for` derives `<tag>` from
  the project root, not the verify role. So a
  `df-verify-<tag>-.scope.d/` memory drop-in written for the project's merge
  verifies caps its task-verify scopes as well. Size it for both lanes
  running at once.

---

For hot-reloading config without a restart, understanding the fleet-redeploy
mechanisms, model routing, and troubleshooting a stuck or misbehaving
orchestrator, see `OPERATIONS.md`.
