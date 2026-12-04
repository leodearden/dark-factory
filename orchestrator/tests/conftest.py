"""pytest configuration — ensure local src takes precedence over installed package.

Non-fixture helpers (build_usage_gate) live in `_orch_helpers.py` — a
uniquely-named sibling module — so they can be imported from test files
without conflicting with sibling subprojects' conftests under
`sys.modules['conftest']`.
"""
import asyncio
import itertools
import json
import os
import shutil
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import _async_mock_orphans
import pytest
import pytest_asyncio
from _agent_cli_guard import assert_no_agent_cli_spawns, install_agent_cli_guard
from _harness_store_paths import point_harness_stores_at
from _live_mcp_guard import (
    REAL_MCP_SESSION_MARKER,
    assert_no_live_attempts,
    install_live_mcp_guard,
)
from _tree_pass_workers import TreePass, pass_requested_by

# Repo root of this worktree.  Also used by the autouse ``_isolate_orch_config``
# fixture to pin ``ORCH_CONFIG_PATH`` at the canonical top-level
# ``dark-factory-orchestrator.yaml`` (task 2719: the transitional
# ``orchestrator/config.yaml`` symlink was retired, so the old CWD-relative
# ``Path('config.yaml')`` fallback no longer resolves to the operational config).
#
# Suite-wide git isolation (task 3355, incident esc-3072-3).  The verify lane
# runs `cd orchestrator && uv run pytest tests/`, which makes rootdir the
# SUBPROJECT — the repo-root conftest.py is never loaded, so this suite wires
# the defence itself.  APPEND the repo root, never insert(0, ...): at sys.path[0]
# it would make orchestrator/, shared/ etc. resolve as namespace packages
# pointing at the project folder instead of src/<pkg>/, and the src dirs
# inserted below would lose.
if str(REPO_ROOT := Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from df_pytest_cost_class import arm_cost_class_enforcement
from df_pytest_isolation import (
    arm_fleet_dir_isolation,
    arm_leaked_drain_process_guard,
    arm_test_root_isolation,
    arm_usage_gate_sweep_confinement,
    reject_unsafe_basetemp,
)
from df_verify_cache_plugin import arm_verify_cache_plugin

# Insert this worktree's src directories at the front of sys.path so that
# `import orchestrator` and `import shared` load the local (possibly modified)
# code rather than whatever editable install the uv workspace has pinned to
# the main tree.
_SRC = Path(__file__).parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_SHARED_SRC = Path(__file__).parent.parent.parent / "shared" / "src"
if str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))
_ESCALATION_SRC = Path(__file__).parent.parent.parent / "escalation" / "src"
if str(_ESCALATION_SRC) not in sys.path:
    sys.path.insert(0, str(_ESCALATION_SRC))
_TESTS_DIR = Path(__file__).parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
_CROSS_SUITE_HELPERS_DIR = _TESTS_DIR / "cross_suite_helpers"
if str(_CROSS_SUITE_HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(_CROSS_SUITE_HELPERS_DIR))


# Suite-wide single-writer debug asserts (task 1999 / MQ-invariants ξ, I7).
# Must be set BEFORE any `orchestrator.merge_lane.worker` import so the module-level
# `_DEBUG_ASSERTS = os.environ.get(...)` seed picks it up.
os.environ.setdefault('ORCH_DEBUG_ASSERTS', '1')

# Why: test_suite_loads_no_dotenv.py.
os.environ['PYTHON_DOTENV_DISABLED'] = '1'

from _git_fixtures import RepoTemplates, session_templates  # noqa: E402
from _orch_helpers import (  # noqa: E402
    CLAIMANT_TTL_SECS,
    ExitContractViolationCollector,
    ample_disk_usage,
    idle_psi_sample,
    pydantic_spec,
    reap_leaked_aiosqlite_connections,
    reap_leaked_claimant_heartbeats,
    stamp_stock_routing_config,
    unchanged_dispatch_row,
)
from shared.config_models import UsageCapConfig  # noqa: E402
from shared.pytest_fake_clock import (  # noqa: E402  # debt: ticket tkt_0RX7VH710F56TR7A4GHW9M6WNK
    fake_clock as fake_clock,
)
from shared.pytest_secret_env import (  # noqa: E402  # debt: ticket tkt_0RX7VH710F56TR7A4GHW9M6WNK
    scrub_secret_env as scrub_secret_env,
)

from orchestrator.agents.briefing import BriefingAssembler  # noqa: E402
from orchestrator.config import (  # noqa: E402
    EscalationConfig,
    FusedMemoryConfig,
    GitConfig,
    OrchestratorConfig,
    ReviewConfig,
    SandboxConfig,
    TaskMetaGcConfig,
)
from orchestrator.merge_lane import worker  # noqa: E402

# Belt-and-braces direct assignment: defeats any import-order race where
# orchestrator.merge_lane.worker was imported (by another conftest/plugin) before
# the os.environ.setdefault above took effect, which would have frozen its
# module-level _DEBUG_ASSERTS seed at False.
worker._DEBUG_ASSERTS = True

_async_mock_orphans.track_async_mock_coroutines()


@pytest_asyncio.fixture(autouse=True)
async def _drain_leaked_tasks(_no_unexpected_exit_contract_violation):
    """Cancel every task a test left pending, then wait, before its loop closes.

    A task cancelled between spawning a subprocess and connecting its pipes
    survives ONE cancel: asyncio then awaits a transport exit that an
    unconnected pipe can never signal. pytest-asyncio's ``Runner.close``
    delivers exactly one, and hung on it. This cancel is the first of the two
    such a task needs, and the bounded wait lets it land before ``Runner.close``
    throws the second. Pinned end to end by test_leaked_task_drain.py.
    Requesting ``_no_unexpected_exit_contract_violation`` keeps that guard
    tearing down AFTER this drain, so a leaked run() that exits while being
    cancelled is judged against the test that leaked it.
    """
    yield
    own = asyncio.current_task()
    pending = [t for t in asyncio.all_tasks() if t is not own and not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.wait(pending, timeout=5.0)


@pytest_asyncio.fixture(autouse=True)
async def _reap_leaked_merge_workers(_drain_leaked_tasks):
    """Gracefully stop any merge worker orphaned onto the test event loop (task 1907).

    A merge-queue test that raises before its own ``await worker.stop()`` leaks
    the worker's ``run()`` task and its background loops, which do real ``git``
    subprocess work. The graceful ``worker.stop()`` (sets ``_running=False`` +
    sends sentinels + bounded drain) lets each loop FINISH its in-flight
    subprocess and exit cleanly; the abrupt cancel that loop teardown would
    apply instead can wedge. Requesting ``_drain_leaked_tasks`` keeps that net
    tearing down AFTER this one even if fixture names change. There are 100+
    ``create_task(worker.run())`` sites with inline-only cleanup, so per-test
    ``try/finally`` is not tractable. Best-effort and bounded: it never fails a
    test and is a cheap no-op for tests that leak nothing.

    Works for sync and async tests alike: pytest-asyncio (strict mode) provides a
    loop for this async fixture even under a sync test, where ``all_tasks()`` is
    simply empty.
    """
    yield
    import contextlib

    for task in list(asyncio.all_tasks()):
        if task.done():
            continue
        coro = task.get_coro()
        if not getattr(coro, "__qualname__", "").endswith("MergeWorker.run"):
            continue
        frame = getattr(coro, "cr_frame", None)
        worker = frame.f_locals.get("self") if frame is not None else None
        if worker is None or not hasattr(worker, "stop"):
            continue
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(worker.stop(), timeout=15.0)
        if not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(
                    asyncio.gather(task, return_exceptions=True), timeout=15.0
                )


@pytest_asyncio.fixture(autouse=True)
async def _reap_leaked_aiosqlite_connections():
    """Close any leaked aiosqlite connection before the per-test event loop closes.

    Task 2413 — fix for the scheduler-test xdist flake. ``aiosqlite.Connection``
    runs one background worker ``Thread`` per connection. If a test leaks a
    live connection (never calls ``await conn.close()``), that thread outlives
    the test: pytest-asyncio then closes the per-test event loop while the
    thread is still alive, and the next time the thread tries to resolve a
    future via ``future.get_loop().call_soon_threadsafe(...)`` it raises
    ``RuntimeError: Event loop is closed`` from inside the thread. pytest's
    threadexception plugin surfaces this as a
    ``PytestUnhandledThreadExceptionWarning`` and attributes it to whatever
    unrelated test happens to be running when the thread fires — under
    ``-n auto`` on an oversubscribed host that is reliably a *different*,
    innocent test. That warning is promoted to a hard error by the
    ``error::pytest.PytestUnhandledThreadExceptionWarning`` entry in
    orchestrator/pyproject.toml's ``[tool.pytest.ini_options] filterwarnings``
    (task 4075), which governs the ORCHESTRATOR-BOUND invocation the
    merge-verify harness uses (``cd orchestrator && uv run pytest tests/``,
    dark-factory-orchestrator.yaml:142); a root-bound run resolves the
    repo-root inifile instead — pytest reads exactly one, never merging across
    workspace members — and does NOT promote. Pinned by
    tests/test_aiosqlite_leak_isolation.py's
    "PytestUnhandledThreadExceptionWarning promotion" section.

    Reaping here — in the test's own loop, before it is closed — closes and
    joins any live aiosqlite connection so its worker thread is guaranteed
    dead before this fixture (and therefore the test) returns; it can then
    never touch a closed loop. Best-effort and bounded (see
    ``reap_leaked_aiosqlite_connections`` in ``_orch_helpers.py``): it never
    fails a test and is a cheap no-op for the (vast majority of) tests that
    leak no connection.

    ASSUMPTION: every aiosqlite connection in this suite is function-scoped
    (verified at task-2413 authorship time — no test uses a
    module/session/package/class-scoped aiosqlite or ``CostStore`` fixture).
    This autouse reaper runs after *every* test, so a future higher-scoped
    shared aiosqlite connection meant to persist across tests would be
    force-closed the first time this fixture tears down within that scope,
    producing a confusing "Connection closed" failure in a later test rather
    than in the one that actually introduced the shared fixture. If such a
    fixture is ever added, it will need an explicit opt-out here (or its own
    teardown ordered ahead of this one).
    """
    yield
    await reap_leaked_aiosqlite_connections()


@pytest_asyncio.fixture(autouse=True)
async def _reap_leaked_claimant_heartbeats():
    """Cancel any leaked TaskWorkflow._claimant_heartbeat_loop before the loop closes.

    Task 2780 — fix for the orchestrator merge-queue/workflow xdist load-flake.
    ``TaskWorkflow._setup_worktree_and_artifacts`` starts a background
    ``_claimant_heartbeat_loop`` task; production ``run()``'s finally stops it
    via ``_stop_claimant_heartbeat``. A co-scheduled TaskWorkflow test that
    raises before its own inline ``_stop_claimant_heartbeat`` (or never starts
    one) orphans that loop onto the shared per-worker event loop, where it is
    destroyed-while-pending at teardown — or, under a fully-mocked config with
    a ``MagicMock`` ``claimant_heartbeat_interval_secs``, raises an
    un-retrieved ``TypeError`` from ``asyncio.sleep(<MagicMock>)`` — and
    pytest attributes the fallout to a later, innocent test (observed victim:
    ``TestB7SingleHostNewPath``'s serial-order assertion).

    Reaping here — in the test's own loop, before it is closed — cancels and
    bounded-drains any live heartbeat loop so it can never later touch a
    closed loop or pollute the shared worker. Best-effort and bounded (see
    ``reap_leaked_claimant_heartbeats`` in ``_orch_helpers.py``): it never
    fails a test and is a cheap no-op for the (vast majority of) tests that
    leak no loop. Mirrors the sibling autouse reapers ``_reap_leaked_merge_workers``
    (task 1907) and ``_reap_leaked_aiosqlite_connections`` (task 2413), and the
    fused-memory ``_reap_leaked_ticket_workers`` (task 2737).
    """
    yield
    await reap_leaked_claimant_heartbeats()


@pytest.fixture(scope="session")
def repo_root() -> Path | None:
    """Walk up from this conftest to find the repo root anchored by a .git entry.

    Scoped to orchestrator/tests.  If this fixture is ever needed by other test
    packages (reify, fused-memory, shared, …) it should be hoisted to a
    top-level conftest.py or a shared test-helpers module rather than duplicated.

    Returns the repo-root Path if found, or None when not running inside a git
    checkout (e.g. a packaged wheel, partial mirror, or isolated test run).

    Works for both normal checkouts (.git directory) and git worktrees (.git
    file) because ``Path.exists()`` matches either.

    Consumers should call ``pytest.skip(...)`` when None is returned rather than
    failing — the absence of a git sentinel means the repo-root-dependent tests
    are not applicable to this environment (e.g. CI running from a sdist).
    Consumers may also ``pytest.fail(...)`` when the sentinel is found but a
    required file within the repo is absent, so a genuinely missing file cannot
    silently hide behind a skip.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / '.git').exists():
            return parent
    return None


@pytest.fixture(scope='session', autouse=True)
def pristine_repo_templates(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[RepoTemplates]:
    """Install the process-wide ``_git_fixtures`` templates that ``seed_repo`` copies from.

    AUTOUSE because the shared ``_workflow_helpers`` seeders are awaited as
    ``helper(repo)`` by ~20 modules and cannot request a fixture.  SESSION scope
    under basetemp, so pytest owns the templates' lifetime and each xdist worker
    gets its own, mirroring the set-and-restore shape of
    ``df_pytest_isolation.py::_df_git_ceiling_at_basetemp``.  Templates build
    lazily: an unused worker pays one mkdir.
    """
    with session_templates(tmp_path_factory.mktemp('git-templates')) as templates:
        yield templates


@pytest.fixture(scope='session')
def tree_pass(request: pytest.FixtureRequest) -> TreePass:
    """The one streaming whole-tree pass every ``TREE_ANALYSES`` consumer shares.

    LAZY: only a worker that runs a consumer pays for it, and that cost is
    billed to the first consumer item it runs, which is why every consumer
    carries the whole-tree family mark.  NOT prebuilt at collection time
    (unlike shared/tests/session_prebuild.py): every xdist worker collects
    every item, so a prebuild would make every worker parse.  ``_tree_scan``
    holds the mechanism; ``_tree_pass_workers`` runs it in worker processes.
    """
    return pass_requested_by(request.session.items)


@pytest.fixture
def briefing(tmp_path: Path) -> BriefingAssembler:
    """Minimal BriefingAssembler over a stub OrchestratorConfig (no I/O).

    The suite's one shared ``briefing``, so no test module imports one.
    """
    config = OrchestratorConfig(
        project_root=tmp_path,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )
    return BriefingAssembler(config)


#: Guaranteed-absent ORCH_VERIFY_HOSTS_FILE (orchestrator/src/orchestrator/verify_host_roster_file.py::ROSTER_FILE_ENV); fixed like _ABSENT_WARM_LANE_SCRIPT_DIR below.
_ABSENT_VERIFY_HOSTS_FILE = "/nonexistent/df-verify-hosts.yaml"

#: The roster-locating inputs as the session inherited them, before any test pins them.
_SESSION_ROSTER_LOCATING_ENV = {
    name: value for name in ("HOME", "XDG_CONFIG_HOME") if (value := os.environ.get(name)) is not None
}


def _refuse_the_operators_roster_file(monkeypatch) -> None:
    """Make any config load that would resolve the session's default roster path fail the test.

    The ORCH_VERIFY_HOSTS_FILE pin alone cannot see a test that rebuilds the
    environment (stripping every ORCH_ variable) before calling load_config.
    """
    from orchestrator.verify_host_roster_file import RosterFileError, roster_file_path

    try:
        operators_roster = roster_file_path(_SESSION_ROSTER_LOCATING_ENV)
    except RosterFileError:
        return

    def guarded_roster_file_path(env):
        resolved = roster_file_path(env)
        if resolved == operators_roster:
            raise AssertionError(
                f"a config load under test resolved the operator's roster file {resolved}; "
                "keep ORCH_VERIFY_HOSTS_FILE pinned (conftest.py::_isolate_orch_config)"
            )
        return resolved

    monkeypatch.setattr("orchestrator.config.roster_file_path", guarded_roster_file_path)


@pytest.fixture(autouse=True)
def _isolate_orch_config(monkeypatch, tmp_path):
    """Isolate OrchestratorConfig from the real project tree for every test.

    ORCH_CONFIG_PATH is pinned to the canonical top-level
    ``dark-factory-orchestrator.yaml`` (absolute path) so tests load the
    operational config deterministically, independent of the process CWD.

    Config source (task 2719): the absolute path (not the retired relative
    ``config.yaml`` symlink) keeps the operational values every test relies on
    (e.g. ``lock_depth``, ``merge_verify_breadth='full'``) CWD-independent.

    project_root isolation (the other load-bearing part): any test that builds a
    bare ``OrchestratorConfig()`` and drives ``acquire_next`` writes
    ``<repo>/data/orchestrator/scheduler_state.json`` (and the overrides SQLite
    DB) into the live tree — which the dashboard reads back as real scheduler
    state.  Pin ``project_root`` (via the ``ORCH_`` env prefix) to this test's
    ``tmp_path`` so those writes land in tmp instead.

    Precedence keeps this safe: explicit kwargs still win over the env, which overrides
    only ``project_root`` and the host-reaching knobs: laptop runner, ``prefer_remote``
    (task 5053), ``verify_use_cgroup_scope`` (task 5206),
    ``verify_cold_preprovision_command`` (task 6917) and the verify-host roster file
    (task 11734), so a bare config never ssh's the laptop, spawns a real systemd scope,
    runs a real ``uv sync`` or reads the operator's roster; all else loads from
    yaml/defaults.
    Config-loading tests already use ``tmp_path`` as their project_root, so the
    env value agrees with the YAML they write.  The opt-in
    ``code_default_config`` fixture runs after this autouse fixture and still
    wins (re-pointing ORCH_CONFIG_PATH at a guaranteed-absent file) for the
    default-asserting tests.

    The audit lane runs this suite with DF_VERIFY_CACHE=off, which forces every cache mode off
    (verify_cache/modes.py::forced_off), so a test that wants the flag sets it explicitly.
    """
    monkeypatch.setenv("ORCH_CONFIG_PATH", str(REPO_ROOT / "dark-factory-orchestrator.yaml"))
    monkeypatch.setenv("ORCH_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("ORCH_VERIFY_RUNNERS", "[]")
    monkeypatch.setenv("ORCH_VERIFY_HOSTS_FILE", _ABSENT_VERIFY_HOSTS_FILE)
    _refuse_the_operators_roster_file(monkeypatch)
    monkeypatch.setenv("ORCH_VERIFY_HOST_POLICY", "prefer_local")
    monkeypatch.setenv("ORCH_VERIFY_USE_CGROUP_SCOPE", "false")
    monkeypatch.setenv("ORCH_VERIFY_COLD_PREPROVISION_COMMAND", "")
    from orchestrator.verify_cache.modes import VERIFY_CACHE_ENV

    monkeypatch.delenv(VERIFY_CACHE_ENV, raising=False)


@pytest.fixture
def code_default_config(monkeypatch, tmp_path):
    """Isolate ``OrchestratorConfig()`` from the ambient operational config.yaml.

    Opt-in counterpart to the autouse ``_isolate_orch_config`` above.  That
    fixture DELIBERATELY leaves ``config.yaml`` loading intact (only pinning
    ``project_root``) so the majority of tests keep the tracked
    ``orchestrator/config.yaml``'s operational values (``lock_depth`` etc.).
    But the merge-verify harness runs pytest from the ``orchestrator/`` cwd, so
    ``settings_customise_sources`` (config.py) falls back to the *relative*
    ``Path('config.yaml')`` -> the tracked ``orchestrator/config.yaml``, whose
    live operational overrides (commit b012af0e0e:
    ``merge_verify_breadth='full'``, ``merge_train_former_enabled=true``,
    ``merge_train_coalesce_enabled=true``) then bleed into any bare
    ``OrchestratorConfig()``.  Since task 7008 the code defaults carry
    ``merge_verify_breadth='full'`` too, so breadth no longer differs between
    them.

    Tests that assert the CODE DEFAULTS (``defaults.yaml``: trains OFF) must be
    isolated from those live overrides; scoped-merge tests pin breadth to
    ``'scoped'`` explicitly rather than rely on this hatch.  Pointing
    ``ORCH_CONFIG_PATH`` at a guaranteed-absent file makes
    ``YamlSettingsSource.__call__`` skip the layer-2 project file (its
    ``.exists()`` is False) and load ONLY the package-bundled ``defaults.yaml``
    -> pure code defaults.  ``project_root`` still resolves to ``tmp_path`` via
    ``ORCH_PROJECT_ROOT`` (set by the autouse fixture, which runs first), so
    bare-config tests still never write into the live tree.

    Opt-in via ``@pytest.mark.usefixtures("code_default_config")`` (or a direct
    request) on exactly the default-asserting tests — NEVER autouse, which
    would strip config.yaml from the ~10k tests that legitimately rely on it.
    """
    monkeypatch.setenv("ORCH_CONFIG_PATH", str(tmp_path / "no-such-config.yaml"))
    monkeypatch.delenv("ORCH_VERIFY_RUNNERS", raising=False)
    monkeypatch.delenv("ORCH_VERIFY_HOST_POLICY", raising=False)
    monkeypatch.delenv("ORCH_VERIFY_USE_CGROUP_SCOPE", raising=False)
    monkeypatch.delenv("ORCH_VERIFY_COLD_PREPROVISION_COMMAND", raising=False)


#: Guaranteed-absent path for the autouse warm-lane script-dir pin below.
#: A fixed literal rather than a ``tmp_path`` child ON PURPOSE: the directory is
#: only ever required NOT to exist and is never written to, so requesting
#: ``tmp_path`` would make pytest allocate a numbered temp dir for every test in
#: the orchestrator suite (thousands, times every xdist worker) purely to have a
#: name to point at.  The only consumer is
#: :meth:`GitOps._resolve_warm_lane_script`, which just calls ``.exists()``.
_ABSENT_WARM_LANE_SCRIPT_DIR = "/nonexistent/df-warm-lane-scripts"


@pytest.fixture(autouse=True)
def _isolate_warm_lane_script_dir(monkeypatch):
    """Pin dark-factory's warm-lane script directory ABSENT for every test.

    Task 3072 (PRD ``warm-lane-infra-repatriation-prd.md`` leaf α) gives
    ``GitOps`` a two-step resolution order for warm-lane scripts:
    ``<project_root>/scripts/<name>`` first, then dark-factory's own copies
    under ``orchestrator/scripts/warm-lane/``.

    That second step is a hazard for the existing suite.  About 200 tests
    across ``test_git_ops.py``, ``test_warm_lane_pool.py``,
    ``test_pool_storage_guard.py``, ``test_warm_lane_disk_guard.py``,
    ``test_warm_lane_soft_floor.py``, ``test_warm_lane_integration_gate.py``,
    ``test_prune_registrations_chokepoint.py`` and ``test_reconcile_stranded.py``
    build a synthetic ``tmp_path`` repo with no ``scripts/`` directory and
    assert the resulting "script absent → fail-soft sentinel" behaviour.  With
    an unconditional repo-relative fallback, every one of those tests would
    begin executing dark-factory's REAL warm-lane scripts (``rm -rf`` on lane
    target dirs, ``flock`` acquisition, ``df`` probes) against ``tmp_path`` —
    non-hermetic and destructive.

    Pinning the fallback root at a guaranteed-absent directory keeps all of
    them byte-identical.  Same shape and same reasoning as the autouse
    ``_isolate_orch_config`` above.

    **Test hermeticity only.**  Production never sets
    ``ORCH_WARM_LANE_SCRIPT_DIR``; the repo-relative default is what actually
    ships, and it is pinned by
    ``test_warm_lane_script_resolution.py::TestResolveWarmLaneScript::
    test_unset_env_falls_back_to_the_repo_relative_directory``.  Tests that
    genuinely exercise resolution opt in via ``df_warm_lane_script_dir`` below.
    """
    monkeypatch.setenv(
        "ORCH_WARM_LANE_SCRIPT_DIR", _ABSENT_WARM_LANE_SCRIPT_DIR,
    )


#: Guaranteed-absent T3 home for the autouse pin below; fixed like _ABSENT_WARM_LANE_SCRIPT_DIR above.
_ABSENT_T3_HOME = "/nonexistent/df-t3-home"


@pytest.fixture(autouse=True)
def _isolate_t3_home(monkeypatch):
    """Pin T3CODE_HOME ABSENT so no test reaches the workstation's real T3 server.

    The orchestrator-startup T3 session sweep
    (``orchestrator/src/orchestrator/harness.py::Harness._sweep_t3_sessions``)
    would otherwise read the real ``~/.t3/userdata/server-runtime.json``, call
    the live T3 server and mark records in the real ``~/.claude/fleet``.  With
    the home absent, ``spawn_t3_lane.py::read_server_runtime`` finds nothing and
    the sweep answers ``no-launcher reason=server-runtime-missing`` before any
    network or fleet access.  ``tests/scripts/test_spawn_claude.py`` pins
    T3CODE_HOME to a /nonexistent path the same way; a test needing a T3 home
    sets its own with ``monkeypatch.setenv``, which wins.
    """
    monkeypatch.setenv("T3CODE_HOME", _ABSENT_T3_HOME)


#: The repr of every unittest.mock class, plus its sqlite -wal/-shm/-journal sidecars.
_MOCK_REPR_ENTRY_GLOB = '<*Mock *'


def _mock_repr_entries(directory: Path) -> frozenset[Path]:
    return frozenset(directory.glob(_MOCK_REPR_ENTRY_GLOB))


@pytest.fixture(autouse=True)
def _no_mock_repr_stray_entries(request):
    """Fail any test that leaves a NEW ``<...Mock ...>`` repr-named entry in the CWD.

    ``str()`` of a mock is its repr, so a mock-derived path reaching
    ``sqlite3.connect(str(...))`` or ``open()`` creates a real file named after
    it.  Only entries absent from the setup snapshot are blamed and removed, so
    strays that predate the test can neither turn it red nor cascade onto later
    tests.  Pinned by ``test_mock_repr_stray_guard.py``.
    """
    cwd = Path.cwd()
    before = _mock_repr_entries(cwd)
    yield
    new = sorted(_mock_repr_entries(cwd) - before)
    if not new:
        return
    for entry in new:
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
    pytest.fail(
        f"{request.node.nodeid} left mock-repr entries in {cwd}: "
        f"{[entry.name for entry in new]}. str() of a MagicMock is its repr, so "
        "a mock-derived path reaching sqlite3.connect(str(...)) or open() "
        "creates a real file in the CWD. Give the mock a genuine path (e.g. "
        "`req.config.project_root = tmp_path`); for a locally built Harness "
        "config, call `_harness_store_paths.point_harness_stores_at(config, "
        "tmp_path)` or use conftest's mock_orch_config. The entries have been "
        "removed. Under xdist every worker shares this CWD, so a test running "
        "concurrently on another worker may be the true source; rerun that "
        "module with `-n 0` to attribute exactly."
    )


@pytest.fixture(autouse=True)
def _no_unexpected_exit_contract_violation(request):
    """Fail any test whose ``TaskWorkflow.run()`` exit breaks the spec §5 exit
    contract (docs/task-escalation-state-spec.md).

    Until task 3542, SM-2 raised ``AssertionError`` out of ``run()`` on an
    inconsistent exit, which failed whichever test drove it. ``run()`` now
    RECORDS the verdict instead (a WARNING in the shipped log mode), so this
    guard restores that oracle: it collects the real recorder's VIOLATION
    records and fails at teardown.

    **Opt-out via ``exit_contract_violation_expected`` marker**, in the style
    of ``real_verify_admission`` above: only for a test that DELIBERATELY
    drives a violation.
    """
    with ExitContractViolationCollector.listening() as collector:
        yield
    if not collector.violations:
        return
    if request.node.get_closest_marker('exit_contract_violation_expected') is not None:
        return
    records = '\n'.join(f'  - {r.getMessage()}' for r in collector.violations)
    pytest.fail(
        f"{request.node.nodeid}: a TaskWorkflow.run() exit left a status the "
        "spec §5 exit contract forbids "
        "(shared/src/shared/task_transitions.py::outcome_allows_status):\n"
        f"{records}\n"
        "Fix the producer that wrote (or skipped) the row, or the test double "
        "that does not write it the way the real collaborator does. The "
        "`exit_contract_violation_expected` marker is only for a test that "
        "DELIBERATELY drives a violation, never a fix for this failure."
    )


@pytest.fixture
def df_warm_lane_script_dir(monkeypatch, tmp_path: Path):
    """Opt-in: re-point the dark-factory warm-lane script root at a stub dir.

    Counterpart to the autouse ``_isolate_warm_lane_script_dir`` above, which
    runs first and pins the root absent; this fixture runs after it and wins
    for the tests that DO exercise resolution (task 3072's B7/B8 cases).

    Returns a factory.  Called with no argument it creates and pins a fresh
    ``<tmp_path>/df-warm-lane-scripts`` directory and returns it; called with a
    path it pins that path instead (which need not exist — pinning a
    nonexistent directory is how the "neither location" case is set up)::

        def test_something(df_warm_lane_script_dir):
            df_dir = df_warm_lane_script_dir()
            (df_dir / 'warm-lane-gc.sh').write_text(...)

    **Test hermeticity only** — production resolution is repo-relative and
    reads no environment variable.
    """
    def _pin(path: Path | None = None) -> Path:
        if path is None:
            path = tmp_path / "df-warm-lane-scripts"
            path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("ORCH_WARM_LANE_SCRIPT_DIR", str(path))
        return path

    return _pin


def pytest_configure(config: pytest.Config) -> None:
    """Refuse an unsafe ``--basetemp``, arm the suite-wide defences, register plugins and markers.

    The ``reject_unsafe_basetemp`` call comes FIRST and is unrelated to the
    marker below: it aborts collection when ``--basetemp`` points inside a live
    task worktree, where every git command this suite runs would resolve against
    the enclosing worktree's repo (task 3355, incident esc-3072-3).

    It also arms the UsageGate probe-dir sweep confinement (task 6275) and
    registers the ``_orch_suite_fixtures`` fixture plugin, importing both here
    because a module-level import after this file's ``sys.path`` setup would
    need a new ``E402`` suppression. It registers the ``_spawn_seam_guard``
    hook plugin too, which fails a test that leaves a spawn seam stubbed
    (``_spawn_seam_guard.py``, ``test_spawn_seam_guard.py``; task 12094).

    ``orchestrator/pyproject.toml``'s ``[tool.pytest.ini_options] markers``
    list is outside this task's locked scope, so the marker used by the
    ``_hermetic_psi_reader`` fixture below is registered here instead, via
    the standard ``addinivalue_line`` hook. Without one of the two
    registration paths, applying ``@pytest.mark.real_psi_reader`` would
    raise ``PytestUnknownMarkWarning`` under a future ``--strict-markers``
    addopts change, silently defeating the escape hatch — today's
    ``addopts`` doesn't set that flag, so this is precautionary rather than
    load-bearing yet.
    """
    reject_unsafe_basetemp(config)
    arm_test_root_isolation(config)
    arm_cost_class_enforcement(config)
    arm_verify_cache_plugin(config)
    arm_fleet_dir_isolation(config)
    arm_leaked_drain_process_guard(config)
    from shared import usage_gate

    arm_usage_gate_sweep_confinement(config, usage_gate)
    config.pluginmanager.import_plugin('_orch_suite_fixtures')
    config.pluginmanager.import_plugin('_spawn_seam_guard')
    config.addinivalue_line(
        'markers',
        'real_psi_reader: opt a test OUT of the autouse `_hermetic_psi_reader` '
        'patch so it exercises the REAL `shared.psi.read_psi_sample` bound at '
        'Scheduler construction instead of the deterministic idle-sample stub. '
        'Default: autouse idle-PSI patch installed in conftest.py (task 2418).',
    )
    config.addinivalue_line(
        'markers',
        'real_dispatch_row_refresh: opt a test OUT of the autouse '
        '`_hermetic_dispatch_row` patch so the Scheduler re-reads its dispatch '
        'winner through its own read_task/get_statuses (task 11430).',
    )
    config.addinivalue_line(
        'markers',
        f'{REAL_MCP_SESSION_MARKER}: opt a test OUT of the autouse forbid_live_mcp '
        'guard so shared.mcp_session.McpSession runs for real (stub server / '
        'mocked transport only) — task 7802',
    )


def _patch_unless_marked(monkeypatch, request, marker: str, target: str, hermetic: object) -> None:
    """Install the *hermetic* default at *target* unless the test carries the opt-out *marker*."""
    if request.node.get_closest_marker(marker):
        return
    monkeypatch.setattr(target, hermetic)


@pytest.fixture(autouse=True)
def _hermetic_psi_reader(monkeypatch, request):
    """Default every Scheduler's PSI reader to a deterministic idle sample.

    Task 2418 — fix for the scheduler-test xdist flake where the dispatch-
    admission gate (``psi_admission.enabled`` defaults True,
    ``orchestrator.config.PsiAdmissionConfig``) reads REAL
    ``/proc/pressure/*`` via ``self._read_psi_sample()`` once per
    ``acquire_next()`` tick (scheduler.py).  Under host load (e.g. full
    parallel ``pytest -n auto --dist loadgroup``) ``mem_some_avg10`` can
    cross its configured threshold, non-deterministically deferring dispatch
    of non-deterministic candidates in any bare-config test that calls
    ``acquire_next()`` — flipping dispatch/skip/park/holder assertions.

    Monkeypatches the module-level ``orchestrator.scheduler.read_psi_sample``
    — the seam ``Scheduler.__init__`` binds to ``self._read_psi_sample`` by
    default — to ``idle_psi_sample`` (``_orch_helpers.py``), a non-saturating
    PsiSample (all metrics 0.0, ``read_ok=True``).  Every ``Scheduler``
    constructed during a test therefore defaults to a deterministic,
    non-saturating PSI reading regardless of host load. ``monkeypatch``
    auto-reverts at teardown, so production is never touched.

    Saturation tests (``test_scheduler_dispatch_admission.py``,
    ``test_scheduler_psi_saturation_transition.py``) reassign
    ``scheduler._read_psi_sample`` post-construction and are unaffected —
    that per-instance assignment overrides this constructor-time default.

    Mirrors ``_isolate_orch_config`` immediately above: both neutralize a
    host/global dependency (project_root / PSI) so the suite is hermetic
    under parallel execution.  Guard test:
    ``test_scheduler_hermetic_psi.py::TestAutouseFixtureDefaultsToIdlePsi``.

    **Suite-wide, not scheduler-scoped**: this fixture lives in the
    top-level orchestrator conftest (like its siblings above/below —
    ``_isolate_orch_config``, ``_no_dry_run_unblock``, etc.), so it patches
    every test, not just scheduler ones. Narrowing it to an allowlist would
    mean auditing every one of the ~28 files that call ``acquire_next()`` or
    construct a ``Scheduler`` — most of which this task does not hold locks
    for — so it stays broad-by-default with the escape hatches below; a full
    opt-in restructuring remains a follow-up outside this task's locked
    scope.

    **Opt-out via ``real_psi_reader`` marker**: tests that specifically need
    the real ``shared.psi.read_psi_sample`` bound at construction — e.g. to
    assert reader identity, or to exercise genuine ``/proc/pressure/*``
    reads — mark themselves with ``@pytest.mark.real_psi_reader`` to skip
    the monkeypatch, restoring the real binding. Mirrors the
    ``exercise_merge_verify`` opt-out pattern elsewhere in this file.
    Registered via this file's ``pytest_configure`` hook above (not in
    ``orchestrator/pyproject.toml``'s ``markers = [...]`` list, which
    remains outside this task's locked scope), so the marker survives a
    future ``--strict-markers`` addopts change instead of erroring at
    collection. Guard test for this opt-out branch:
    ``test_scheduler_hermetic_psi.py::test_real_psi_reader_marker_restores_real_reader``.
    A test may instead reassign ``scheduler._read_psi_sample``
    post-construction, as the saturation tests do.
    """
    _patch_unless_marked(
        monkeypatch, request, 'real_psi_reader',
        'orchestrator.scheduler.read_psi_sample', idle_psi_sample,
    )


@pytest.fixture(autouse=True)
def _hermetic_dispatch_row(monkeypatch, request):
    """Default every Scheduler's re-read of its dispatch winner to an echo of the snapshot row (task 11430).

    Patches the module-level ``orchestrator.scheduler.refresh_dispatch_row``,
    bound at ``Scheduler.__init__``, with ``_orch_helpers.py::unchanged_dispatch_row``:
    a per-dispatch fused-memory read in every bare-Scheduler test would trip
    ``forbid_live_mcp``.  Same seam pattern as ``_hermetic_psi_reader`` above.
    A test marked ``real_dispatch_row_refresh`` keeps the real re-read.
    """
    _patch_unless_marked(
        monkeypatch, request, 'real_dispatch_row_refresh',
        'orchestrator.scheduler.refresh_dispatch_row', unchanged_dispatch_row,
    )


@pytest.fixture(autouse=True)
def _hermetic_disk_usage(monkeypatch):
    """Every ``shutil.disk_usage`` reads ``_orch_helpers.py::ample_disk_usage`` (task 7032).

    The free-space guards read the host's disk, so a verify host under the 10 GiB
    floor of ``orchestrator/src/orchestrator/merge_lane/worker.py::_ensure_verify_disk_space``
    failed lane and workflow tests on every branch (esc-5509-2). A test of a guard
    patches ``shutil.disk_usage`` over this one with its own numbers.
    """
    monkeypatch.setattr(shutil, 'disk_usage', ample_disk_usage)


@pytest.fixture(autouse=True)
def forbid_live_mcp(monkeypatch, request):
    """Autouse guard: fail the test at once if it attempts a live fused-memory MCP round-trip.

    A test opts out with the ``real_mcp_session`` marker. Yields the attempt
    log, which a test provoking an attempt on purpose reads and clears.
    Teardown fails a test whose caller swallowed the refusal. Mechanism,
    rationale and when to opt out: ``_live_mcp_guard.py``.
    """
    recorder = install_live_mcp_guard(monkeypatch, request.node)

    yield recorder

    assert_no_live_attempts(recorder)


@pytest.fixture(autouse=True)
def _isolate_mcp_lifecycle_session(monkeypatch):
    """Every test starts with no McpLifecycle session, and one its own start() makes is undone at teardown.

    ``orchestrator/src/orchestrator/mcp_lifecycle.py::McpLifecycle.start`` assigns that
    global, only stop() clears it, and ``mcp_call`` prefers it over its url (task 9528).
    """
    monkeypatch.setattr('orchestrator.mcp_lifecycle._session', None)


@pytest.fixture(autouse=True)
def _no_dry_run_unblock(monkeypatch, request):
    """Replace ``orchestrator.workflow.run_dry_run_unblock`` with an async no-op.

    The real hook fires the Claude CLI fire-and-forget; in the test suite that
    causes pytest-timeout hangs (~60 s × ~8 tests) whenever ``_mark_blocked``
    runs.  Tests that genuinely need the real binding (e.g.
    ``test_workflow_dry_run_hook.py`` stacks its own ``patch(...)`` on top)
    can opt out with the ``exercise_dry_run_unblock`` marker.
    """
    if request.node.get_closest_marker('exercise_dry_run_unblock'):
        return

    async def _noop(**_):
        return None

    monkeypatch.setattr('orchestrator.workflow.run_dry_run_unblock', _noop)


@pytest.fixture(autouse=True)
def _forbid_agent_cli_spawn(monkeypatch, request):
    """Fail any test that starts an agent CLI (``_agent_cli_guard.AGENT_CLI_BINARIES``).

    Fails at the spawn seam, and again at teardown for a spawn whose raise a
    caller absorbed. Mechanism and the opt-out marker: ``_agent_cli_guard.py``;
    tests: ``test_agent_cli_guard.py``.
    """
    guard = install_agent_cli_guard(monkeypatch, request.node)

    yield guard

    assert_no_agent_cli_spawns(guard)


@pytest.fixture(autouse=True)
def _restore_sandbox_backend():
    """Snapshot and restore sandbox_dispatch._preferred around every test.

    Mirrors the worktree-root conftest's fixture so that running this
    subproject in isolation (e.g. ``cd orchestrator && uv run pytest tests/``,
    which is exactly how Fix 2's per-subproject test_command invokes us)
    still restores backend state between tests.
    """
    from orchestrator.agents import sandbox_dispatch
    saved = sandbox_dispatch.get_backend()
    yield
    sandbox_dispatch.set_backend(saved)


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    """Reset verify's main-probe caches (``verify.clear_main_probe_caches``)
    before and after every test.

    ``verify_failure_is_preexisting_on_main`` stores results in the
    process-global ``_PROBE_CACHE`` dict keyed by
    ``(main_sha, category, normalized_cause_hint)`` with a 300 s TTL.
    When two tests on the same xdist worker share an identical key (same
    MAIN_SHA + FAILING_RESULT), the earlier test's cached True entry
    short-circuits the probe path in the later test — causing it to skip
    worktree creation / cleanup and return the wrong result.

    The per-main-SHA failing- and skipped-test-id baselines (task μ,
    verify-scope-inversion-prd.md; task 3226) are keyed on ``main_sha`` alone
    — the same cross-test-pollution hazard applies (an earlier test's
    seeded/probed baseline for a reused MAIN_SHA would silently serve a later
    test's ``main_baseline_failing_ids`` call from cache instead of
    exercising its own probe/seed path).

    Clearing the caches before *and* after each test ensures:
    - every test starts with empty caches regardless of prior teardown;
    - this suite's pollution cannot escape to any later consumer.

    Production is unaffected: main_sha advances on every merge so real
    keys never collide across separate runs.

    **Maintainer note — adding new verify.py process-globals:**
    If ``orchestrator/src/orchestrator/verify.py`` gains additional
    module-level caches (e.g. a sibling result cache), clear them in
    ``verify.clear_main_probe_caches`` — the single reset this fixture calls
    — so they are also reset between tests.
    """
    from orchestrator import verify
    verify.clear_main_probe_caches()
    yield
    verify.clear_main_probe_caches()


@pytest.fixture(autouse=True)
def _isolated_merge_provenance(tmp_path_factory):
    """Start every test with MergeProvenance on a fresh, empty landed outbox.

    MergeProvenance is process-global, and every lane built over a real repo
    binds its own outbox there (SpeculativeMergeWorker.__init__) with nothing
    to unbind it, so a row one test's lane recorded would answer a later test's
    lookup in the same worker (task 5034). The file is never created unless
    something records through the facade.
    """
    from orchestrator.merge_lane.landed_outbox import LandedOutbox, MergeProvenance
    basetemp = tmp_path_factory.getbasetemp()
    MergeProvenance.bind(LandedOutbox(basetemp / f'landed-outbox-{uuid.uuid4().hex}.json'))


@pytest.fixture(autouse=True)
def _mock_merge_queue_verification(monkeypatch, request):
    """Patch merge_queue's run_scoped_verification to return passed=True by default.

    A lane on the production verifier (``ports.py::ProductionVerifier``) resolves
    orchestrator.merge_lane.worker.run_scoped_verification on every call; tests that run
    one need it patched or pytest/ruff/pyright cause BLOCKED outcomes.
    Tests that need specific merge-verification behaviour override this with their
    own monkeypatch.setattr call in the test body.

    **Opt-out via ``exercise_merge_verify`` marker** (task 1829):
    Tests whose purpose IS to assert that a compile-broken member is CAUGHT by the
    post-merge verify gate must run the REAL ``run_scoped_verification`` (e.g. real
    cargo), not the passed=True stub — otherwise the gate always returns 'done' and
    the correctness-invariant assertion ``outcome.status != 'done'`` fails
    immediately without cargo ever running.  Marking such a test with
    ``@pytest.mark.exercise_merge_verify`` causes this fixture to return early
    (skip the monkeypatch), restoring the real binding.

    An Explore audit (task 1829) confirmed that only two tests are in this at-risk
    category — tests whose correctness assertion requires the blocked outcome and
    which use the marker as the SOLE restore mechanism (no in-body patch):
      - test_train_integration.py::TestTrainIntegrationB2::test_lower_member_break_blocks_train
      - test_atomic_train_merge.py::TestScenario5GroupMergeVerify::test_group_merge_workspace_verify_red
    Do NOT add a redundant in-body ``patch('orchestrator.merge_lane.worker.run_scoped_verification',
    ...)`` to these tests — the marker is sufficient and is the authoritative mechanism
    (pinned by test_merge_verify_mock_autouse.py).
    Every other test that drives the real merge path either overrides
    run_scoped_verification itself, injects verify via a different seam
    (run_scoped= param / workflow-layer patch), tests a failure that occurs BEFORE
    verify (rebase conflict / incomplete-train), or expects the passed/happy path.

    Mirrors ``_no_dry_run_unblock`` (conftest.py:102-118) exactly.
    """
    if request.node.get_closest_marker('exercise_merge_verify'):
        return

    from orchestrator.verify import VerifyResult
    monkeypatch.setattr(
        'orchestrator.merge_lane.worker.run_scoped_verification',
        AsyncMock(return_value=VerifyResult(
            passed=True, test_output='', lint_output='',
            type_output='', summary='mocked merge verify',
        )),
    )


@pytest.fixture(autouse=True)
def _neutralize_verify_admission(monkeypatch, request):
    """Patch verify._verify_admission_active to False for every test except
    those marked ``real_verify_admission``.

    Task 2390 (T2) wires ``shared.verify_admission``'s flock semaphore + role
    nice prefix into every test-leg ``verify.py`` pytest spawn, DEFAULT ON
    (``verify_admission_enabled=True``). Left unneutralized, the entire
    existing verify suite would route through the ``nice ... /bin/bash -c
    <shlex.quote(cmd)>`` wrap (mangling substring cmd assertions, e.g.
    env-transient tests matching ``-o addopts=''``) and contend on the
    shared ``/tmp/df-verify-slots-<uid>`` directory across xdist workers.
    This fixture keeps every legacy test byte-identical by forcing the
    module seam ``orchestrator.verify._verify_admission_active`` to return
    False, so admission is inactive regardless of
    ``config.verify_admission_enabled``.

    **Opt-out via ``real_verify_admission`` marker**: tests that specifically
    exercise the admission wiring (nice-wrap, acquire, fail-open, ...) mark
    themselves with ``@pytest.mark.real_verify_admission`` to restore the
    real seam, causing this fixture to return early (skip the monkeypatch).

    Guarded on ``hasattr`` so this fixture is a safe no-op until task 2390's
    verify.py wiring (step-6) actually defines ``_verify_admission_active`` —
    every commit before that stays green without this fixture touching
    anything.

    Mirrors ``_mock_merge_queue_verification`` (conftest.py:231-275).
    """
    if request.node.get_closest_marker('real_verify_admission'):
        return
    from orchestrator import verify
    if not hasattr(verify, '_verify_admission_active'):
        return
    monkeypatch.setattr('orchestrator.verify._verify_admission_active', lambda config: False)


@pytest.fixture(autouse=True)
def _drain_async_mock_coroutines():
    """Fail this test if it called an AsyncMock without awaiting it, closing the orphan first.

    Tasks 1714 / 5669; rationale in ``_async_mock_orphans.py``.
    ``track_async_mock_coroutines()`` runs at conftest import, so collection-time mocks are covered.

    KNOWN LIMITATION: an orphan created in the teardown of a fixture set up
    BEFORE this one (module- or session-scoped) is created after this check has
    run, so the NEXT test fails instead; the message names where it was created.
    """
    yield
    _async_mock_orphans.fail_on_orphaned_async_mock_calls()


@pytest.fixture
def make_steward(tmp_path: Path):
    """Build a minimal ``TaskSteward`` on a fixture-OWNED, ``tmp_path``-rooted worktree.

    This is the suite's steward factory, and THE SINGLE OWNER of the rationale
    for every construction that sits outside it.  Task 3461 merged the two
    near-identical ``_make_steward`` copies from ``test_suggestion_triage.py``
    and ``test_workflow_state_machine_boundary.py``; task 3514 folded in the two
    that remained — ``test_out_of_band_routing.py``'s ``_steward_config`` /
    ``_build_steward``, and ``test_steward.py``'s five-fixture graph (whose
    ``worktree`` / ``mock_config`` / ``mock_queue`` / ``mock_mcp`` /
    ``mock_briefing`` names survive there as one-line views onto this factory's
    build).  If you are here to add another, EXTEND this one instead.

    THE SPLIT IS PERMANENT — a RULING, closed by task 3647, not a deferral.
    Say so plainly because 3461, 3514 and 3551 each recorded their findings in
    prose and each successor re-litigated them from scratch anyway.  Task 3647
    re-derived the census one final time and confirmed:

    * ``test_steward.py`` and ``test_out_of_band_routing.py`` have NOTHING left
      to fold — 3514 already did it.  ``test_steward.py``'s ``mock_config`` is
      literally ``return steward.config``, and what remains in
      ``test_out_of_band_routing.py`` (``_review_config`` / ``_unblock_config`` /
      ``_full_role_config``) are ReviewCheckpoint / unblock_auto /
      byte-equivalence configs, not steward factories;
    * ``test_workflow_escalated_steward_stall.py``'s ``_make_steward_config``
      structurally cannot fold, for three independent reasons:

      1. it feeds ``_CapFiringSteward``, a ``TaskSteward`` SUBCLASS that module
         declares inside ``_make_real_steward_factory``, whereas this fixture
         returns a constructed ``TaskSteward``;
      2. that construction passes ``config_dir=``, a parameter this fixture does
         not accept;
      3. ``_make_real_steward_factory`` returns a CALLBACK the workflow invokes
         later, with a worktree the *workflow* chooses — it is not a fixture and
         cannot request ``tmp_path`` at the moment of construction, whereas this
         one owns its worktree by design.

      Absorbing it would mean adding ``steward_cls=`` / ``config_dir=`` surface
      AND relaxing the strictly-below-``tmp_path`` worktree assertion below
      (which task 3514 promoted from convention to an enforced invariant) to
      serve exactly one consumer.  That factory instead adopted this one's
      ``project_root`` recipe directly (task 3551), so the sandbox invariant is
      shared even though the construction is not;
    * ``test_verdict_servers_integration_gate.py``'s ``_build_steward_for_triage``
      (task 2488, after 3514) was FOLDED onto this fixture by task 4452 with NO
      ``config=`` passthrough: its real config was only needed for
      ``config.routing.*``, which ``stamp_stock_routing_config`` supplies, and its
      meta-root pre-init is test-side seeding (``triage_steward``).  A passthrough
      is a second mode with no consumer; add one only when a caller needs a real
      config's VALUES, not just its routing containers.

    ENFORCEMENT, so the ruling is checkable rather than merely asserted in prose
    a fourth time: ``test_steward_scaffolding_guards.py`` censuses every steward
    construction in this tree against an allowlist that carries the reason for
    each.  Another idiom cannot appear silently — its author must either use
    this fixture or record why they cannot.  That module also owns the
    recurrence guard for the sandboxed-``project_root`` block; the assertion
    itself is ``_orch_helpers.assert_sandboxed_project_root``, which the
    ``project_root`` recipe below must keep satisfying.

    Lives in conftest.py — rather than ``_orch_helpers.py``, which is scoped to
    non-fixture helpers — because it must close over ``tmp_path`` to own the
    worktree directory; ``mock_orch_config`` below is the same shape and the
    precedent for it.

    Worktree ownership — an ENFORCED invariant, not a convention: with no
    ``worktree=`` argument the fixture picks a per-call directory (``tmp_path /
    'wt'``, then ``'wt-2'``, ``'wt-3'``, …) and creates it plus a ``.task`` subdir,
    so the common case is structurally safe, no caller needs to name a path, and
    two default builds in one test never share mutable state (``.task/`` and the
    ``.task-meta`` sibling that holds ``verdicts/triage.json``).  A
    caller-supplied path is asserted to resolve *strictly below* ``tmp_path``
    before anything is created, because the steward derives its artifacts root as
    a SIBLING of the worktree — ``<worktree.parent>/.task-meta/<worktree.name>``,
    see ``TASK_META_DIRNAME`` in ``orchestrator/config.py`` and
    ``TaskArtifacts.meta_root_for`` in ``orchestrator/artifacts.py`` — so
    ``worktree=tmp_path`` would put that sibling outside the directory pytest's
    retention policy reclaims.

    Optional keyword arguments, all defaulting to the common case:
      - ``worktree`` — a caller-owned path (must be strictly below ``tmp_path``;
        omit it and let the fixture own the directory)
      - ``config_overrides`` — a dict applied LAST, so it wins over every default
        below (``test_steward.py``'s ``steward_max_attempts=1`` rides this channel)
      - ``task`` — the task dict; ``task_id`` is derived from ``task['id']`` so
        the two can never disagree
      - ``event_store`` / ``cost_store`` — forwarded verbatim
      - ``escalation_queue`` — substitutes a caller-built queue (e.g. a real
        filesystem-backed ``EscalationQueue``) for the mock one; when supplied,
        no mock queue is built and the caller's own ``queue_dir`` is left alone

    Config defaults applied (union of what all four former factories set; a
    caller overrides any of them via ``config_overrides``, applied last):
      - ``project_root`` = ``tmp_path / 'project'`` (created)
      - ``steward_lifetime_budget`` = 12.0, ``steward_max_attempts`` = 3
      - ``steward_max_timeouts_per_escalation`` = 3,
        ``steward_max_empty_outputs_per_escalation`` = 2
      - ``suggestion_triage_threshold`` = 10
      - ``steward_session_mode`` = the Field's own production default, read off
        ``OrchestratorConfig.model_fields`` so mode-agnostic tests run the
        shipped arm (an unassigned knob would be a MagicMock that silently
        selects one)
      - triage + steward ``models`` / ``budgets`` / ``max_turns`` / ``effort`` / ``backends``
      - ``escalation.host`` / ``escalation.port``
      - ``timeouts.steward`` / ``steward_completion_timeout`` — the
        spawn/completion-timeout path
      - ``fused_memory.url`` / ``fused_memory.project_id``
      - ``stamp_stock_routing_config(config)`` — real ``routing.*`` containers, so
        anything NOT patching the invoke seam reaches the real ``resolve_route``
        (which does membership/dict ops a bare ``MagicMock`` cannot satisfy)

    Collaborator defaults: the mock queue's ``queue_dir`` is derived from the
    fixture-owned worktree (``<worktree.parent>/<worktree.name>-escalations``,
    created) so it is unique per build and inside the sandbox — ``steward.py``
    reads it into the escalation-watcher argv, making it real mutable state.
    ``mcp.url``, both briefing prompt builders (as ``AsyncMock``s), and a
    ``.task/`` seeded with ``metadata.json`` + ``plan.json`` round out the union.

    The config mock is ``spec_set``'d against ``OrchestratorConfig`` so a typo'd
    field name raises ``AttributeError`` on both read and write.
    """
    # Per-call counter so repeated default builds get isolated directories.
    default_worktree_count = itertools.count(1)

    def _make(
        *,
        worktree: Path | None = None,
        config_overrides: dict | None = None,
        task: dict | None = None,
        event_store=None,
        cost_store=None,
        escalation_queue=None,
    ):
        from orchestrator.steward import TaskSteward

        if task is None:
            task = {'id': '42', 'title': 'Test Task', 'description': 'desc'}

        if worktree is None:
            n = next(default_worktree_count)
            worktree = tmp_path / ('wt' if n == 1 else f'wt-{n}')
        else:
            # Checked BEFORE any mkdir, so a rejected path is never created.
            resolved, root = worktree.resolve(), tmp_path.resolve()
            if resolved == root or not resolved.is_relative_to(root):
                raise AssertionError(
                    f'make_steward(worktree={worktree!r}) must be strictly below this '
                    f"test's tmp_path ({tmp_path}). The steward derives its .task-meta "
                    'artifacts root as <worktree.parent>/.task-meta/<worktree.name> '
                    '(orchestrator/config.py:TASK_META_DIRNAME, artifacts.meta_root_for), '
                    'so a worktree AT tmp_path lands them in tmp_path.parent — outside '
                    'the directory pytest reclaims. Pass a sub-path, or omit the kwarg '
                    'and let the fixture own the dir.'
                )
        worktree.mkdir(parents=True, exist_ok=True)
        task_dir = worktree / '.task'
        task_dir.mkdir(exist_ok=True)
        (task_dir / 'metadata.json').write_text(json.dumps({'task_id': task['id']}))
        (task_dir / 'plan.json').write_text(json.dumps({'steps': []}))

        config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
        project_root = tmp_path / 'project'
        project_root.mkdir(parents=True, exist_ok=True)
        config.project_root = project_root
        config.steward_lifetime_budget = 12.0
        config.steward_max_attempts = 3
        config.steward_max_timeouts_per_escalation = 3
        config.steward_max_empty_outputs_per_escalation = 2
        config.suggestion_triage_threshold = 10
        config.steward_session_mode = OrchestratorConfig.model_fields['steward_session_mode'].default
        config.models.triage = 'sonnet'
        config.budgets.triage = 2.0
        config.max_turns.triage = 25
        config.effort.triage = 'medium'
        config.backends.triage = 'claude'
        config.models.steward = 'opus'
        config.budgets.steward = 5.0
        config.max_turns.steward = 100
        config.effort.steward = 'high'
        config.backends.steward = 'claude'
        config.escalation.host = '127.0.0.1'
        config.escalation.port = 8100
        config.timeouts.steward = 1800.0
        config.timeouts.triage = 300.0
        config.steward_completion_timeout = 300.0
        config.fused_memory.url = 'http://localhost:8002'
        config.fused_memory.project_id = 'dark_factory'
        # Real routing.* containers: anything not patching the invoke seam reaches
        # the real resolve_route, which does membership/dict ops a bare MagicMock
        # child cannot satisfy.  Stock values => byte-equivalent role_default routes.
        stamp_stock_routing_config(config)
        for k, v in (config_overrides or {}).items():
            setattr(config, k, v)

        if escalation_queue is None:
            queue = MagicMock()
            queue.make_id.return_value = 'esc-42-1'
            queue.get_by_task.return_value = []
            queue.get.return_value = None
            # Derived from the (already per-build) fixture-owned worktree rather
            # than a flat tmp_path literal: steward.py reads queue_dir into the
            # escalation-watcher argv, so two builds sharing one would be shared
            # mutable state.  A caller-supplied queue owns its own directory and
            # is never re-stamped.
            queue.queue_dir = worktree.parent / f'{worktree.name}-escalations'
            queue.queue_dir.mkdir(parents=True, exist_ok=True)
        else:
            queue = escalation_queue

        briefing = AsyncMock()
        briefing.build_steward_initial_prompt = AsyncMock(return_value='initial prompt')
        briefing.build_steward_continuation_prompt = AsyncMock(
            return_value='continuation prompt'
        )

        mcp = MagicMock()
        mcp.url = 'http://localhost:8002'
        mcp.mcp_config_json.return_value = {'mcpServers': {}}

        return TaskSteward(
            task_id=task['id'],
            task=task,
            worktree=worktree,
            config=config,
            mcp=mcp,
            escalation_queue=queue,
            briefing=briefing,
            usage_gate=None,
            event_store=event_store,
            cost_store=cost_store,
        )

    return _make


@pytest.fixture
def mock_orch_config(tmp_path: Path) -> MagicMock:
    """Return a MagicMock OrchestratorConfig with the standard harness defaults pre-applied.

    Defaults applied:
      - ``git`` = real ``GitConfig`` with main/task/origin/.worktrees
      - ``project_root`` = ``tmp_path``
      - ``usage_cap.enabled`` = False
      - ``review.enabled`` = False
      - ``sandbox.backend`` = 'auto'
      - ``fused_memory`` = pre-created sub-section mock (no default value)
      - ``escalation`` = pre-created sub-section mock (no default value)
      - every Harness-wired sqlite store's ``*_db_path`` under ``tmp_path``
        (``_harness_store_paths.point_harness_stores_at``)

    The top-level mock and each sub-section (usage_cap, review, sandbox,
    fused_memory, escalation) are spec_set'd against their pydantic model's
    fields so typos raise AttributeError on both get and set.

    Apply test-specific overrides directly on the returned object.

    Gotcha — pydantic_spec hides BaseModel methods
    -----------------------------------------------
    ``pydantic_spec`` (see ``_orch_helpers.py``) intentionally exposes
    ``model.model_fields`` names AND user-defined ``@property`` descriptors
    (e.g. ``overrides_db_path``) to ``MagicMock(spec_set=...)``.  BaseModel
    methods — ``model_dump``, ``model_validate``, ``model_copy``, etc. — are
    NOT in the proxy class, so ``spec_set`` rejects them on both *read* and
    *write*::

        mock_orch_config.model_dump()           # raises AttributeError
        mock_orch_config.model_dump = MagicMock(...)  # also raises AttributeError

    If a test genuinely needs BaseModel API access, use a real
    ``OrchestratorConfig`` (or the relevant sub-section model) instance
    instead of this fixture.  See ``_orch_helpers.pydantic_spec`` for the
    underlying rationale.
    """
    config = MagicMock(spec_set=pydantic_spec(OrchestratorConfig))
    config.git = GitConfig(
        main_branch='main',
        branch_prefix='task/',
        remote='origin',
        worktree_dir='.worktrees',
    )
    config.project_root = tmp_path
    config.usage_cap = MagicMock(spec_set=pydantic_spec(UsageCapConfig))
    config.usage_cap.enabled = False
    config.review = MagicMock(spec_set=pydantic_spec(ReviewConfig))
    config.review.enabled = False
    config.sandbox = MagicMock(spec_set=pydantic_spec(SandboxConfig))
    config.sandbox.backend = 'auto'
    config.fused_memory = MagicMock(spec_set=pydantic_spec(FusedMemoryConfig))
    config.escalation = MagicMock(spec_set=pydantic_spec(EscalationConfig))
    # Real numeric defaults for fields read by harness lifecycle loops —
    # MagicMock values would crash ``asyncio.sleep(<MagicMock>)``.
    # claimant_heartbeat_interval_secs mirrors the identical guard in
    # test_workflow_already_done.py:54 -- without it, a spec'd-MagicMock
    # config can leak into asyncio.sleep(MagicMock) in
    # _claimant_heartbeat_loop (workflow.py:2113) under load-exposed
    # teardown ordering, raising TypeError.
    config.claimant_heartbeat_interval_secs = 60.0
    # Harness.run builds RunSlots from this; a spec'd MagicMock raises TypeError in asyncio.Semaphore.
    config.main_health_fix_reserved_slots = 1
    # Task 3540: harness._resume_repend_liveness feeds this straight into
    # timedelta(seconds=...); a spec_set MagicMock attribute raises
    # TypeError there. THIS is the single owner of the value for the suite —
    # no test should re-pin it locally. Sourced from _orch_helpers so the
    # knob and the fixture rows built by `claimant_row` (whose fresh/stale
    # ages are 0.5x/2x this) can never drift apart.
    config.claimant_liveness_ttl_secs = CLAIMANT_TTL_SECS
    config.orphan_l0_check_interval_secs = 60.0
    config.orphan_l0_reaper_enabled = False
    config.orphan_l0_timeout_secs = 600.0
    config.terminal_status_watcher_enabled = False
    config.terminal_status_poll_interval_secs = 30.0
    # Stranded-in-progress reconcile sweep — disabled by default in tests so
    # the background loop doesn't spin up under fixtures that don't expect
    # an additional asyncio.Task to manage.
    config.stranded_reconcile_enabled = False
    config.stranded_reconcile_interval_secs = 900.0
    # No-landings circuit-breaker (task 1918/θ-1893). Disabled by default, like
    # the other background sweep loops above, so its asyncio.Task doesn't spin
    # up under fixtures that don't expect it — and so its `while True` loop
    # can't churn on MagicMock config (a MagicMock interval crashes
    # asyncio.sleep, which the loop logs-and-retries forever). window_samples /
    # disk_free_floor_bytes are read synchronously in Harness.__init__ to size
    # collections.deque(maxlen=...), so they must be real ints regardless of
    # `enabled` (a MagicMock there raises "TypeError: an integer is required").
    # Values mirror the production defaults (config.py: 60 s, 30 samples,
    # 50 GiB floor); breaker-specific tests override these per-test.
    config.no_landings_breaker_enabled = False
    config.no_landings_breaker_interval_secs = 60.0
    config.no_landings_breaker_window_samples = 30
    config.no_landings_breaker_disk_free_floor_bytes = 50 * 1024 * 1024 * 1024
    # Main-tip integrity sweep — disabled by default in tests (task 1907).
    # Left enabled, the sweep loop starts under mocked git_ops/transport, its
    # pass fails immediately, and (absent a real interval) the loop can spin
    # logging exceptions — starving the xdist worker until the 60s per-test
    # timeout os._exit()s it.  A real interval is also set so any test that
    # explicitly re-enables the sweep gets a sane asyncio.sleep() argument.
    config.main_tip_sweep_enabled = False
    config.main_tip_sweep_interval_secs = 1800.0
    # Warm-lane GC cadence loop — disabled by default in tests (task 1927).
    # Defaults on (warm_lane_gc_enabled=True) in production; left enabled here,
    # the loop's asyncio.sleep() call fires under the monkeypatched sleep and
    # inflates idle-sleep counts in TestHarnessRunForever (observed: assert 3 == 1).
    # Real interval set so any test that explicitly re-enables gets a sane
    # asyncio.sleep() argument instead of a MagicMock crash.
    config.warm_lane_gc_enabled = False
    config.warm_lane_gc_interval_secs = 600.0
    config.ptodo_liveness_sweep_enabled = False
    config.ptodo_liveness_sweep_interval_secs = 21600.0
    # Disabled like warm-lane-gc; a real model so its interval is a float (task 3159).
    config.task_meta_gc = TaskMetaGcConfig(enabled=False)
    # Gates both the deterministic recon sweep and the scheduled-deploy
    # settler, which share this interval.
    config.deterministic_recon_sweep_enabled = False
    config.deterministic_recon_sweep_interval_secs = 900.0
    # Always-on services (task 5344): no enable gate, so the interval must be real.
    config.merge_heartbeat_interval_secs = 15.0
    config.stale_service_restart_interval_secs = 15.0
    point_harness_stores_at(config, tmp_path)
    # Production default (task 4757). Unassigned, TaskWorkflow._invoke would
    # read a truthy Mock and run every mock-config workflow test strictly scoped.
    config.strict_mcp_config = False
    return config
