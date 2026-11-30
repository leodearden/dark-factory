"""pytest fixtures for fused-memory tests.

Non-fixture helpers (MockEdge, make_rebuild_detail, extract_cypher, …)
live in `_fm_helpers.py` — a uniquely-named sibling module — so they can
be imported from test files without conflicting with sibling subprojects'
conftests under `sys.modules['conftest']`, and in the `_fm_*.py` siblings
that `_fm_helpers`' module docstring lists.

Testing a `scripts/` script? `scripts/` is not a package and is not on
PYTHONPATH, so import it with `from _fm_helpers import
load_script_module` rather than writing another local
`spec_from_file_location` loader: the shared one reuses an already-loaded
module for the same file instead of re-executing it under the same
`sys.modules` key, and refuses to shadow a module it did not install.
Many older test modules still carry their own copy (task 3895 migrates
them); don't add one (task 3738).
"""

import asyncio
import os
import re
import sys
import warnings
import weakref
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder import EmbedderClient
from graphiti_core.llm_client import LLMClient

# Suite-wide git isolation (task 3355, incident esc-3072-3).  The verify lane
# runs `cd fused-memory && uv run pytest tests/`, which makes rootdir the
# SUBPROJECT — the repo-root conftest.py is never loaded, so each test-root
# conftest wires the defence itself.  APPEND the repo root, never insert(0, ...):
# at sys.path[0] it would make the subproject directories resolve as namespace
# packages pointing at the project folder instead of src/<pkg>/, beating the
# inserts below.
if str(REPO_ROOT := Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from df_pytest_isolation import (
    arm_leaked_drain_process_guard,
    arm_test_root_isolation,
    arm_usage_gate_sweep_confinement,
    reject_unsafe_basetemp,
)

# Make this file's directory importable by test modules so
# `from _fm_helpers import ...` resolves regardless of whether pytest
# is invoked from the subproject root or the workspace root.
_tests_dir = os.path.dirname(os.path.abspath(__file__))
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)

# Insert this worktree's shared/src at the front of sys.path so that
# `import shared` loads the local (possibly modified) code rather than
# whatever editable install the uv workspace has pinned to the main tree
# (mirrors orchestrator/tests/conftest.py's _SHARED_SRC insertion).
_shared_src = os.path.join(
    os.path.dirname(os.path.dirname(_tests_dir)),  # workspace root
    'shared', 'src',
)
if _shared_src not in sys.path:
    sys.path.insert(0, _shared_src)

# Likewise insert this worktree's escalation/src at the front of sys.path so
# that `import escalation` loads the local code rather than whatever editable
# install the uv workspace has pinned to another tree (mirrors the shared/src
# insertion above).
_escalation_src = os.path.join(
    os.path.dirname(os.path.dirname(_tests_dir)),  # workspace root
    'escalation', 'src',
)
if _escalation_src not in sys.path:
    sys.path.insert(0, _escalation_src)

from _fm_helpers import (  # noqa: E402
    complete_paged_read,
    install_identity_mocks,
    pydantic_spec,
    reap_leaked_ticket_workers,
    resolve_xdist_worker_id,
)
from _graphiti_fake import FakeGraphitiClient  # noqa: E402
from shared.pytest_fake_clock import (  # noqa: E402  # debt: ticket tkt_0RX7VH710F56TR7A4GHW9M6WNK
    fake_clock as fake_clock,
)

from fused_memory.backends.graphiti_client import GraphitiBackend  # noqa: E402
from fused_memory.config.schema import (  # noqa: E402
    EmbedderConfig,
    EmbedderProvidersConfig,
    FusedMemoryConfig,
    LLMConfig,
    LLMProvidersConfig,
    OpenAIProviderConfig,
    QueueConfig,
    RoutingConfig,
)
from fused_memory.models.scope import KNOWN_PROJECT_ROOTS_ENV  # noqa: E402


def pytest_configure(config):
    """Session-start hooks: basetemp safety, the suite-wide defences, UsageGate sweep confinement, async-httpx leak tracking.

    ``track_async_httpx_clients()`` runs HERE — at session start, before
    collection — rather than lazily from a fixture, so clients constructed at
    module import time are tracked too and can be reaped like any other
    (task 4412).

    ``shared.usage_gate`` here, and ``_fm_httpx_leaks`` here and in the two
    httpx-reaping fixtures, are imported function-locally because a
    module-level import after this file's ``sys.path`` setup would need a new
    ``E402`` suppression, which ``scripts/inline_suppressions.py`` refuses.

    ``_aim_falkordb_at_scratch`` ends the session with a usage error (exit 4)
    when it is aimed at the production FalkorDB, or, under the offline lane,
    when the scratch FalkorDB is unreachable (task 7792).
    """
    reject_unsafe_basetemp(config)
    arm_test_root_isolation(config)
    arm_leaked_drain_process_guard(config)
    from _fm_httpx_leaks import track_async_httpx_clients
    from shared import usage_gate

    arm_usage_gate_sweep_confinement(config, usage_gate)
    track_async_httpx_clients()
    _aim_falkordb_at_scratch()


def _aim_falkordb_at_scratch() -> None:
    """Importing ``_fm_falkor_live`` resolves the scratch endpoint, so the import is where production is refused."""
    from fused_memory.config.falkordb_endpoints import ProductionFalkorDBTarget

    try:
        from _fm_falkor_live import ScratchFalkorDBUnreachable, prepare_scratch_falkordb_session
    except ProductionFalkorDBTarget as error:
        raise pytest.UsageError(str(error)) from None
    try:
        prepare_scratch_falkordb_session(os.environ)
    except ScratchFalkorDBUnreachable as error:
        raise pytest.UsageError(str(error)) from None


@pytest.fixture(scope='session')
def worker_id(request) -> str:
    """Per-worker id ('gw0', 'gw1', … or 'master') — supplied HERE, not only by xdist.

    This deliberately SHADOWS pytest-xdist's own `worker_id` fixture
    (xdist/plugin.py) for every fused-memory test.  Motivating caller: the
    offline-deep lane's serial confirm re-run, which appends
    `-p no:xdist -o addopts=` (orchestrator/src/orchestrator/verify_cmd.py).
    `-p no:xdist` unregisters the plugin along with its FIXTURES — not just its
    `-n`/`--dist` CLI options — so every test requesting `worker_id` ERRORED at
    setup with `fixture 'worker_id' not found`, and a developer typing
    `pytest -p no:xdist` locally hit the same wall.

    Shadowing is safe precisely because `resolve_xdist_worker_id` delegates to
    xdist's own `get_xdist_worker_id`: under a healthy `-n auto` run the value
    returned here is produced by xdist's own function and is therefore
    identical, while under `-p no:xdist` this is the only provider left.

    `scope='session'` MATCHES xdist's own scope.  Every current consumer is
    function-scoped, so any scope would work today — but pytest forbids a
    broader-scoped fixture depending on a narrower one, so a function-scoped
    shim would ScopeMismatch the first time a session- or module-scoped fixture
    requested `worker_id`.  Not autouse: consumers request it explicitly.
    """
    return resolve_xdist_worker_id(request)


#: The canonical fused-memory config, by ABSOLUTE path, for the autouse
#: ``_isolate_fm_config`` pin below.  Derived from this file's location and
#: NEVER from ``Path.cwd()`` — a CWD-derived path would reintroduce the exact
#: leak the pin exists to close.
FM_CONFIG_PATH = Path(_tests_dir).parent / 'config' / 'config.yaml'

#: The top-level fields ``FusedMemoryConfig`` exposes to the environment.
#: DERIVED from the model, never listed by hand: a field added later is then
#: covered with no edit here, which is the drift that let this leak class
#: survive in one subproject after being fixed in the other.
_FM_CONFIG_FIELDS = frozenset(FusedMemoryConfig.model_fields)

#: The variables the TRACKED config interpolates into its PATH-VALUED leaves,
#: each mapped to its layout under a test's ``tmp_path``.  The layout's home is
#: the ``${VAR:default}`` in ``fused-memory/config/config.yaml``; it is mirrored
#: here so config-driven stores stay out of the tmp root a test uses for its
#: own files, and
#: ``test_config_hermeticity.py::test_the_pin_lays_out_tmp_path_as_the_tracked_config_does``
#: fails if the mirror drifts from that home.  A
#: THIRD env surface, reached through the YAML's own interpolation rather than
#: through pydantic's env layer, so the derived names above cannot see it:
#: measured with ``CONFIG_PATH`` already pinned at the canonical file,
#: ``PROJECT_ROOT=/pwned-by-env`` still rewrote both of its leaves, and this
#: repo's operator scripts do export ``PROJECT_ROOT``
#: (``scripts/memory-metadata-coverage-census.sh`` and two siblings).
#: LISTED rather than derived, unlike the model fields: deriving the
#: interpolation surface from the file would sweep in ``${OPENAI_API_KEY}`` and
#: ``${FALKORDB_URI:...}``, which the config reads from the environment BY
#: DESIGN.  Only path-valued names belong here.
_FM_CONFIG_PATH_INTERPOLATIONS = {
    'PROJECT_ROOT': Path('.'),
    'QUEUE_DATA_DIR': Path('data', 'queue'),
    'RECONCILIATION_DATA_DIR': Path('data', 'reconciliation'),
}


def _reads_as_a_config_override(env_name):
    """Whether pydantic-settings would read *env_name* as a config field.

    ``env_prefix=''`` makes the WHOLE name a top-level field name, and
    ``env_nested_delimiter='__'`` makes everything before the first ``__`` the
    top-level field of a nested override.  Both are matched case-insensitively
    because the model sets ``case_sensitive=False``.

    Nothing else matches: ``PATH`` is not ``path_scope_adjudicator``, and
    ``FOO__TASKMASTER`` has the head ``foo``.  That narrowness is deliberate —
    unrelated fixtures and the uv/venv machinery legitimately need the ambient
    environment, so a blanket clear would trade one nondeterminism for a worse
    one.  It is also asserted rather than merely asserted-in-prose:
    ``test_config_hermeticity.py::TestTheScrubStaysNarrow`` plants those
    near-miss names ambiently and fails if a widened match deletes one, which
    is the failure a reader would otherwise meet as a cascade in an unrelated
    suite.
    """
    lowered = env_name.lower()
    return lowered in _FM_CONFIG_FIELDS or lowered.split('__', 1)[0] in _FM_CONFIG_FIELDS


@pytest.fixture(autouse=True)
def _isolate_fm_config(monkeypatch, tmp_path):
    """Pin ``CONFIG_PATH`` at the canonical config so config resolution does
    not depend on the process CWD (task 5444), and its path leaves at this
    test's ``tmp_path`` (task 5481).

    ``FusedMemoryConfig`` is a pydantic-settings ``BaseSettings``, not a plain
    ``BaseModel``: ``fused_memory.config.schema::FusedMemoryConfig.settings_customise_sources``
    reads ``CONFIG_PATH`` with a default of the RELATIVE ``config/config.yaml``,
    and ``fused_memory.config.schema::YamlSettingsSource.__call__`` returns
    ``{}`` — silently — when that path does not exist.

    WITHOUT THIS PIN the YAML layer is present only when pytest happens to run
    from ``fused-memory/``.  Run the identical commit from the repo root and
    every field a test does not pass explicitly drops to its code default; the
    tracked ``taskmaster:`` section disappears and ``config.taskmaster``
    becomes ``None``.  That is not hypothetical: it is why
    ``test_referent_repair.py``'s taskmaster test read as green for both
    registered verify commands (both ``cd`` into ``fused-memory/``) and red for
    a human running it from the root — a phantom main-red that cost an
    investigation and produced a fix for a test that was never broken.  See
    ``plans/fused-memory-config-cwd-leak-rca-2026-09-13.md``.

    Pinning the CANONICAL file rather than an absent one reproduces the
    CWD=``fused-memory/`` semantics every currently-green test was written
    against, so the pin changes no test's meaning — it only makes the result
    the same from everywhere.  Tests that want pure schema defaults opt into
    ``code_default_config`` below.

    Mirrors the CONFIG-PATH half of
    ``orchestrator/tests/conftest.py::_isolate_orch_config``, whose docstring
    records the same reasoning for ``ORCH_CONFIG_PATH`` ("the absolute path is
    also CWD-independent, so the config no longer depends on running from
    ``orchestrator/``").  That hardening was applied subproject-locally and
    never propagated; this is the propagation.

    THE PATH-LEAF HALF.  The tracked file's path leaves interpolate the
    variables in ``_FM_CONFIG_PATH_INTERPOLATIONS``; this fixture points them
    at this test's ``tmp_path``, so a write through a bare config lands in tmp
    — the mirror of ``ORCH_PROJECT_ROOT`` in
    ``orchestrator/tests/conftest.py::_isolate_orch_config``.  It pins the
    YAML's own variables, not pydantic's nested ``TASKMASTER__PROJECT_ROOT``
    names: the env layer outranks the YAML, so those would override a test's
    OWN config file.  A test-body ``setenv`` of one of the three still wins.
    The measurement is in ``plans/fused-memory-config-cwd-leak-rca-2026-09-13.md``;
    ``test_config_hermeticity.py`` states both halves executably.

    ``monkeypatch.setenv`` restores the pre-existing value at teardown, so this
    SUBSUMES the ``preserve_config_path`` fixture it replaced — one fixture
    owning ``CONFIG_PATH`` rather than two with no defined ordering between
    them.  A test that sets ``CONFIG_PATH`` itself still wins: a
    function-scoped ``monkeypatch.setenv`` in the test body runs after this
    autouse fixture.  That same ordering is why the scrub below cannot — and
    must not — stop a test setting ``SERVER__PORT`` deliberately; it removes
    only what pytest INHERITED.

    THE ENVIRONMENT HALF.  Pinning the file closes only half the leak.  The
    model sets ``env_prefix=''``, so a bare ambient variable named after any
    top-level field is an unprefixed override that outranks the YAML.
    Measured: ``TASKMASTER='{"project_root": "/pwned-by-env"}'`` rewrites
    ``config.taskmaster.project_root`` even with ``CONFIG_PATH`` pointing at a
    missing file, so whatever the shell, the CI runner or a parent process
    happens to export decides what a test reads.  The names are DERIVED from
    the model rather than listed, mirroring
    ``orchestrator/src/orchestrator/verify.py``'s reason for scrubbing the
    whole ``ORCH_`` prefix: so a variable added later cannot reintroduce the
    class.  The comprehension snapshots the names before the loop deletes any,
    since mutating ``os.environ`` while iterating it raises.  The YAML's own
    interpolation surface, which pydantic never sees, is covered by the
    path-leaf pin above: ``setenv`` overwrites an inherited value.
    ``OVERLAY_ENV_VAR`` is a fourth env surface the model-field-derived scrub
    cannot see, and operators export it during the embedder soak, so it is
    deleted by name, and imported function-locally for the reason
    ``pytest_configure``'s docstring gives.
    """
    from fused_memory.config.overlay import OVERLAY_ENV_VAR

    for inherited in [name for name in os.environ if _reads_as_a_config_override(name)]:
        monkeypatch.delenv(inherited, raising=False)
    monkeypatch.delenv(OVERLAY_ENV_VAR, raising=False)

    for name, layout in _FM_CONFIG_PATH_INTERPOLATIONS.items():
        monkeypatch.setenv(name, str(tmp_path / layout))

    monkeypatch.setenv('CONFIG_PATH', str(FM_CONFIG_PATH))


@pytest.fixture(autouse=True)
def _no_inherited_project_registry(monkeypatch):
    """Drop an INHERITED ``DASHBOARD_KNOWN_PROJECT_ROOTS`` (task 3708).

    A ``GraphitiBackend`` built without ``registered_graph_ids`` (through
    ``MemoryService`` or a direct construction, rather than ``make_backend``)
    derives its index-provisioning registry from this variable plus
    ``taskmaster.project_root``.  The live service exports it, so an operator
    shell would otherwise register real project ids, and writes to them would
    attempt provisioning against mock drivers.  A test that sets it itself still
    wins, because its ``monkeypatch.setenv`` runs after this fixture.

    The project_root half is ``_isolate_fm_config``'s pin, this test's
    ``tmp_path``, so the derived registry registers that tmp dir's basename,
    never the launching checkout.
    """
    monkeypatch.delenv(KNOWN_PROJECT_ROOTS_ENV, raising=False)


@pytest.fixture(autouse=True)
def _isolate_fm_data_dir(monkeypatch, tmp_path):
    """Pin ``DARK_FACTORY_DATA_DIR`` at this test's ``tmp_path / 'data'`` (task 6456).

    Unpinned, ``fused_memory.middleware.task_interceptor::_combine_audit_path``
    appends every curator combine to ``<CWD>/data/combine_audit.jsonl``; run
    from the repo root that is the live service's own audit file, since the
    service's ``WorkingDirectory`` is the repo root.

    Separate from ``_isolate_fm_config`` because this variable is a
    module-level ``os.getenv``, not a config leaf.  The ``tmp_path / 'data'``
    layout mirrors a deployment rooted at ``tmp_path``, which is where
    ``_isolate_fm_config`` puts ``PROJECT_ROOT``.  ``setenv`` overwrites an
    inherited value; a test-body ``setenv`` still wins, as
    ``test_task_interceptor.py::audit_dir`` relies on.  See
    ``test_data_dir_hermeticity.py`` and
    ``plans/fused-memory-config-cwd-leak-rca-2026-09-13.md``.
    """
    monkeypatch.setenv('DARK_FACTORY_DATA_DIR', str(tmp_path / 'data'))


@pytest.fixture
def code_default_config(monkeypatch, tmp_path):
    """Resolve ``FusedMemoryConfig()`` from the SCHEMA alone, on request.

    Opt-in counterpart to the autouse ``_isolate_fm_config`` above.  That
    fixture deliberately keeps the tracked ``fused-memory/config/config.yaml``
    loaded, because that is what every currently-green test was written
    against — but it therefore leaves no way to ask what a field's CODE
    default is.  Pointing ``CONFIG_PATH`` at a guaranteed-absent file makes
    ``fused_memory.config.schema::YamlSettingsSource.__call__`` skip the YAML
    layer (its ``.exists()`` is False), so only the schema's own defaults
    remain.

    Request it explicitly, or via ``@pytest.mark.usefixtures``; NEVER autouse.
    It runs after the autouse pin and deliberately overrides it, so making it
    autouse would strip the YAML from the whole suite.

    THE MEASUREMENT THAT SIZES BOTH FIXTURES — taken at eb04f1d1c8, the whole
    suite with the YAML layer removed (``FM_CONFIG_PATH`` temporarily
    re-pointed at an absent file, less the two assertions in this branch that
    exist to pin the file's PRESENCE and so cannot survive its removal):
    ``1 failed, 19783 passed, 3 skipped`` in 265.69s.  The single failure is
    ``test_referent_repair.py::TestTheStormGateProjectRoot::test_the_taskmaster_project_root_is_never_used_as_a_fallback``
    — the trap this task exists because of.  Exactly one test in ~19.8k reads
    a value that only the ambient file supplies, which is why a CWD-dependent
    config could sit under this suite unnoticed.  Mirrors
    ``orchestrator/tests/conftest.py::code_default_config``, whose absent-file
    trick this copies.
    """
    monkeypatch.setenv('CONFIG_PATH', str(tmp_path / 'no-such-config.yaml'))


@dataclass(frozen=True)
class EscalationQueueRelocation:
    legacy_relpath: str
    relocated_relpath: str


@pytest.fixture
def escalation_queue_relocation(monkeypatch) -> EscalationQueueRelocation:
    """Simulate an operator relocating the escalation queue in its one home."""
    import shared.project_layout

    relocation = EscalationQueueRelocation(
        legacy_relpath=shared.project_layout.ESCALATION_QUEUE_RELPATH,
        relocated_relpath='data/relocated-escalations',
    )
    monkeypatch.setattr(
        shared.project_layout, 'ESCALATION_QUEUE_RELPATH', relocation.relocated_relpath
    )
    return relocation


@pytest_asyncio.fixture(autouse=True)
async def _reap_leaked_ticket_workers():
    """Drain any orphaned TaskInterceptor._curator_worker task at every
    test's teardown boundary.

    Runs while the per-test event loop is still open, so a worker leaked by
    a test that raised before its own cleanup (or by interceptor_with_store's
    teardown, which only cancels workers it can enumerate) cannot be
    destroyed-while-pending under a closing loop and surface as an
    order/xdist-dependent flake in a later, unrelated test (task 1907
    precedent for MergeWorker; see reap_leaked_ticket_workers in
    _fm_helpers.py for the _curator_worker case — task 2737). Cheap no-op
    for tests that leak nothing.
    """
    yield
    await reap_leaked_ticket_workers()


# ---------------------------------------------------------------------------
# Leaked async httpx client drain (task 4412) — TWO autouse arms.
#
# TEARDOWN ORDER IS LOAD-BEARING, and it is bought by an explicit FIXTURE
# DEPENDENCY, not by declaration order: the async arm REQUESTS the sync arm, so
# the sync arm is set up first and therefore torn down LAST, leaving the async
# arm to tear down FIRST. That matters because an async test's leaked clients
# must be closed inside that test's OWN still-open event loop — their
# connection pool has affinity to it.
#
# Declaration order does NOT decide this, despite the usual same-scope rule:
# pytest-asyncio 1.x async fixtures acquire an event-loop dependency that
# reorders them relative to plain autouse fixtures. MEASURED on the pinned
# toolchain before the dependency below was added: the sync arm tore down
# FIRST, the exact inverse of what declaration order predicts, and the
# real-I/O cohort's clients were aclose()d cross-loop from the sync arm's
# throwaway asyncio.run loop.
#
# Pinned behaviourally (not as source layout) by
# test_async_httpx_leak_isolation.py's
# test_aaa_leaked_client_records_its_closing_loop /
# test_aab_the_leak_was_closed_in_its_own_test_loop pair, which records which
# loop actually did the closing.
#
# Measured against: python 3.13.9, pytest 9.0.3, pytest-asyncio 1.3.0
# (asyncio_mode=strict), httpx 0.28.1, openai 2.31.0, anthropic 0.92.0. The
# ordering is a property of pytest-asyncio's fixture graph, so a bump to any of
# those is exactly when that pair should be re-run.
#
# ===========================================================================
# CONSTRAINT: NEVER build an async openai/anthropic client in a fixture scoped
# WIDER than `function` (module / package / session), or in a module-level
# cache a test then drops.
# ===========================================================================
# The drain has no notion of ownership or age: at EVERY test's teardown it
# closes every tracked client that is still open and resurrect-capable,
# whoever built it. A module- or session-scoped fixture's client would
# therefore be closed at the FIRST test's teardown, and its owner would fail
# much later with `Cannot send a request, as the client has been closed` — in
# an apparently unrelated test, which is the exact "blamed on an innocent
# test" shape this drain exists to REMOVE. Measured at time of writing: no
# fused-memory fixture holds such a client (the only module-scoped ones parse
# JSON fixtures), so the constraint costs nothing today.
#
# Scoping the reap to clients created during the current test was considered
# and REJECTED: it opens the inverse hole. A wider-scoped fixture's client
# dropped at ITS OWN teardown is then never drained, gets GC-finalised while
# some later test's loop is running, and resurrects as
# create_task(self.aclose()) — precisely the flake this task retires. Trading
# a real defence for a hypothetical one is the wrong way round, so the
# constraint is enforced by DISCOVERABILITY instead: the sync arm snapshots
# the already-leaked clients at SETUP and warns via
# _fm_httpx_leaks._warn_if_drain_closed_a_foreign_client whenever the drain closed
# one that pre-dated the current test — naming the trap at the teardown that
# sprang it, instead of leaving it to be diagnosed from the far-away symptom.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reap_leaked_async_httpx_clients_sync():
    """Close leaked openai/anthropic httpx clients left behind by a SYNC test.

    Task 4412. For WHY an unclosed openai/anthropic client emits a ``Task
    exception was never retrieved`` ERROR into some unrelated test's ``caplog``
    window, and why closing it at teardown makes that record unreachable, see
    the ONE canonical write-up of the mechanism —
    ``_fm_httpx_leaks.reap_leaked_async_httpx_clients``. It is deliberately not
    restated here.

    THIS ARM IS DEFENCE IN DEPTH, NOT COVERAGE OF A GAP THE ASYNC ARM LEAVES.
    Measured on the pinned toolchain (with a spy installed at collection time,
    so it survives function-scoped teardown unlike a ``monkeypatch`` one): the
    ``pytest_asyncio`` arm below DOES fire for a plain ``def test_``, in a
    throwaway loop of its own. So this arm is not what makes the sync cohort —
    ``test_graphiti_llm_client_construction.py``'s ``test_returns_openai_client``,
    16 of 40 measured leaks — get drained. What it buys is a cheap,
    version-independent backstop that does not depend on pytest-asyncio's
    fixture graph continuing to behave that way across a bump, and that still
    runs if the async arm is skipped or errors. Sibling precedents:
    ``_reap_leaked_ticket_workers`` above (task 2737) and
    ``orchestrator/tests/conftest.py``'s ``_reap_leaked_aiosqlite_connections``
    (task 2413).

    Runs LAST (the async arm requests it, so it is set up first), by which
    point an async test's clients are already closed and this is a no-op. The
    empty-check comes first so the ~14100-of-14147 tests that leak nothing pay
    only a WeakSet scan and never spin up an event loop. A client that reaches
    this arm still open never had its pool exercised on a live loop, so a
    throwaway ``asyncio.run`` loop closes it correctly.

    THE ``asyncio.run`` IS GUARDED, because this is the arm that can close a
    client CROSS-LOOP (its throwaway loop is not the one the client's pool was
    opened on). ``reap_leaked_async_httpx_clients`` suppresses
    ``asyncio.TimeoutError`` and ``RuntimeError``, but a foreign-loop
    ``aclose()`` on an anyio-backed pool can surface other types — and this is
    a fallback path measured as never firing under the shipped ordering, so a
    regression in it would otherwise be discovered by it erroring some
    innocent test's teardown. A warning keeps it loud without letting the
    BACKSTOP arm become a flake source itself.
    """
    from _fm_httpx_leaks import (
        _leaked_async_httpx_clients,
        _warn_if_drain_closed_a_foreign_client,
        reap_leaked_async_httpx_clients,
    )

    # Snapshot at SETUP (this arm is set up first, before the test body runs):
    # the clients already leaked by someone else. Weak refs, so the snapshot
    # never keeps a client alive or changes its GC timing.
    preexisting = weakref.WeakSet(_leaked_async_httpx_clients())
    yield
    if _leaked_async_httpx_clients():
        try:
            asyncio.run(reap_leaked_async_httpx_clients())
        except Exception as exc:  # a backstop must not fail the test
            warnings.warn(
                f'async-httpx drain fallback failed: {exc!r}. The sync arm '
                f'closes clients from a throwaway asyncio.run loop, so an '
                f'exception type beyond the suppressed TimeoutError/'
                f'RuntimeError reached it — widen the suppression in '
                f'_fm_httpx_leaks.reap_leaked_async_httpx_clients or fix the '
                f'ordering that sent this client to the fallback (task 4412).',
                stacklevel=2,
            )
    _warn_if_drain_closed_a_foreign_client(preexisting)


@pytest_asyncio.fixture(autouse=True)
async def _reap_leaked_async_httpx_clients(_reap_leaked_async_httpx_clients_sync):
    """Close leaked openai/anthropic httpx clients before this test's loop closes.

    Task 4412 — mechanism in ``_fm_httpx_leaks.reap_leaked_async_httpx_clients``,
    same as the sync arm above.

    THE ARGUMENT IS THE ORDERING, and it is the only reason it is there.
    Requesting the sync arm forces the sync arm to be SET UP first and so torn
    down LAST, which gives this arm teardown PRIORITY: an async test's clients
    are then closed inside that test's OWN still-open event loop, the
    correct-affinity path for ``test_local_endpoint_base_url_integration.py``,
    the only measured cohort that performs real I/O. Declaration order alone
    does not achieve this — see the block comment above for the measurement
    that showed the shipped order was the inverse — so do not "tidy" this
    parameter away. It is pinned by
    ``test_async_httpx_leak_isolation.py::test_aab_the_leak_was_closed_in_its_own_test_loop``.

    Best-effort and bounded — see ``reap_leaked_async_httpx_clients`` in
    ``_fm_httpx_leaks.py``: it never fails a test, and is a cheap no-op for the
    vast majority of tests that leak nothing.
    """
    from _fm_httpx_leaks import reap_leaked_async_httpx_clients

    yield
    await reap_leaked_async_httpx_clients()


@pytest.fixture
def standard_mock_config() -> MagicMock:
    """MagicMock config pre-configured with common 1536-dim embedder attributes.

    Used by run_* entrypoint tests (TestRunReindex, TestRunCleanup, etc.) that
    need a config mock but don't want to construct a full FusedMemoryConfig.
    Tests needing non-default values (e.g., 768-dim) can override in-place:

        def test_something(self, standard_mock_config):
            standard_mock_config.embedder.dimensions = 768

    Note: spec_set only constrains top-level attributes; nested attribute typos
    (e.g. cfg.embedder.dimensionz) are still silently accepted because cfg.embedder
    resolves to an unconstrained child MagicMock.
    """
    cfg = MagicMock(spec_set=pydantic_spec(FusedMemoryConfig))
    cfg.embedder.dimensions = 1536
    cfg.embedder.providers.openai = None
    cfg.embedder.model = 'text-embedding-3-small'
    return cfg


@pytest.fixture
def make_backend():
    """Factory fixture: returns a callable(config) -> GraphitiBackend with mock client.

    ``registered_graph_ids`` defaults to EMPTY, not to the derived registry, so
    no ambient DASHBOARD_KNOWN_PROJECT_ROOTS or CWD-derived project id can turn
    on index provisioning against a MagicMock driver (task 3708).

    For a client that enforces graphiti_core's uuid= contract, use
    make_backend_over_fake_graphiti.

    ``driver=`` replaces the default MagicMock driver; make_graph_driver builds one.
    ``graph_access=`` injects the provider every raw Cypher call resolves its
    graph through; ``_graph_access_fake.FakeGraphAccess`` is the test one.
    For a real driver and spec'd sub-clients, use make_wired_backend.
    """
    def _factory(
        config, *, registered_graph_ids=(), driver=None, graph_access=None,
    ) -> GraphitiBackend:
        backend = GraphitiBackend.with_driver(
            config,
            MagicMock() if driver is None else driver,
            registered_graph_ids=registered_graph_ids,
            graph_access=graph_access,
        )
        backend.client = MagicMock()
        return backend

    return _factory


@pytest.fixture
def build_memory_service(make_backend):
    """Factory fixture: the one way a test builds a real ``MemoryService``.

    Returns ``_factory(config, *, graphiti=None, mem0=None, write_journal=None,
    known_projects=None, taskmaster=None, planned_registry=None, **optional)``.
    Defaults: ``graphiti`` is ``make_backend(config)``; ``mem0`` is the lazy
    config-built ``Mem0Backend``; ``write_journal`` is an
    ``AsyncMock(spec=WriteJournal)``; ``known_projects`` is ``{}``;
    ``taskmaster`` and ``planned_registry`` are unwired.  ``**optional``
    forwards ``recon_journal``, ``recon_ledger``, ``mem0_retry_policy`` and
    ``queue_clock``.  It never calls ``initialize()``.  A test that asserts
    journaling passes a real ``WriteJournal`` over ``tmp_path``, as
    ``tests/test_journaling_integration.py``'s ``write_journal`` fixture does.
    """
    from fused_memory.services.memory_service import MemoryService
    from fused_memory.services.write_journal import WriteJournal

    def _factory(
        config,
        *,
        graphiti=None,
        mem0=None,
        write_journal=None,
        known_projects=None,
        taskmaster=None,
        planned_registry=None,
        **optional,
    ) -> MemoryService:
        recon_journal = optional.pop('recon_journal', None)
        recon_ledger = optional.pop('recon_ledger', None)
        service = MemoryService(config, **optional)
        service.graphiti = make_backend(config) if graphiti is None else graphiti
        if mem0 is not None:
            service.mem0 = mem0
        service.taskmaster = taskmaster
        service.set_write_journal(
            AsyncMock(spec=WriteJournal) if write_journal is None else write_journal,
        )
        service.set_known_projects({} if known_projects is None else known_projects)
        if planned_registry is not None:
            service.set_planned_registry(planned_registry)
        if recon_journal is not None:
            service.set_recon_journal(recon_journal)
        if recon_ledger is not None:
            service.set_recon_ledger(recon_ledger)
        return service

    return _factory


@pytest.fixture
def make_graph_driver():
    """Factory fixture: returns a callable(graphs) -> a real _MultiTenantFalkorDriver over *graphs*.

    The driver runs over a FalkorDB double whose ``select_graph(name)`` answers
    ``graphs[name]``; names are the canonical group ids the backend selects.  Pass
    it as ``make_backend(config, driver=...)`` instead of assigning
    ``backend._driver._get_graph``.
    """
    from _graph_access_fake import wired_graph

    from fused_memory.backends.graphiti_client import _MultiTenantFalkorDriver

    def _factory(graphs: Mapping[str, Any]) -> _MultiTenantFalkorDriver:
        falkor = MagicMock()
        falkor.select_graph.side_effect = lambda name: wired_graph(graphs, name)
        return _MultiTenantFalkorDriver(falkor_db=falkor)

    return _factory


class SubClients(NamedTuple):
    """Spec'd sub-client doubles, named as GraphitiBackend.with_driver's keywords."""

    llm_client: LLMClient
    embedder: EmbedderClient
    cross_encoder: CrossEncoderClient


class WiredBackend(NamedTuple):
    backend: GraphitiBackend
    sub_clients: SubClients


@pytest.fixture
def make_wired_backend(make_graph_driver):
    """Factory fixture: returns a callable(config, driver=None) -> WiredBackend.

    The backend is GraphitiBackend.with_driver over *driver* and fresh spec'd
    sub-client doubles, returned beside it so a test can assert identity.  The
    default driver is ``make_graph_driver({})``, which wires no graph.  Unlike
    make_backend, it assigns no base ``client``.  The registry is empty.
    """
    def _factory(config, driver=None) -> WiredBackend:
        sub_clients = SubClients(
            llm_client=MagicMock(spec=LLMClient),
            embedder=MagicMock(spec=EmbedderClient),
            cross_encoder=MagicMock(spec=CrossEncoderClient),
        )
        backend = GraphitiBackend.with_driver(
            config,
            make_graph_driver({}) if driver is None else driver,
            registered_graph_ids=(),
            **sub_clients._asdict(),
        )
        return WiredBackend(backend, sub_clients)

    return _factory


@pytest.fixture
def make_backend_over_fake_graphiti():
    """Factory fixture: returns a callable(config, fake, *, registered_graph_ids=()) -> GraphitiBackend over *fake*.

    The contract-faithful sibling of make_backend: use it when a test depends
    on graphiti_core's argument semantics (FakeGraphitiClient models the
    ``uuid=`` load-or-raise contract); use make_backend when a permissive
    MagicMock client suffices.  Same empty registry default as make_backend.

    The real backend stays in the path; only the graphiti_core client is
    replaced.  ``_driver_for`` returns None because there is no FalkorDB
    driver and the fake ignores ``client.search(driver=...)``.
    ``install_identity_mocks`` keeps the post-write reconcile off the
    nonexistent driver.
    """
    def _factory(
        config, fake: FakeGraphitiClient, *, registered_graph_ids=(),
    ) -> GraphitiBackend:
        backend = GraphitiBackend(config, registered_graph_ids=registered_graph_ids)
        backend.client = fake  # type: ignore[assignment]
        backend._client_for = MagicMock(return_value=fake)  # type: ignore[method-assign]
        backend._driver_for = MagicMock(return_value=None)  # type: ignore[method-assign]
        install_identity_mocks(backend)  # type: ignore[arg-type]
        return backend

    return _factory


@pytest.fixture
def make_graph_mock():
    """Factory fixture: returns a callable(rows, *, ro_rows, q_rows, header) -> MagicMock graph.

    The returned mock has both .query and .ro_query as AsyncMocks.

    ``header`` sets ``result.header`` on every returned result object, and
    defaults to ``[]`` rather than to the auto-``MagicMock`` attribute a bare
    ``MagicMock()`` would otherwise supply.  Code that resolves FalkorDB result
    columns BY NAME (``GraphitiBackend.list_indices``, and
    ``_fm_falkor_live.await_index_operational`` before it) iterates
    ``result.header``, and an auto-``MagicMock`` is not iterable — every mocked
    call would raise ``TypeError`` instead of exercising the code under test.
    The ``[]`` default is safe because no existing consumer of this fixture
    reads ``.header``; a by-name consumer must pass one explicitly.

    Header values are the measured live 2-tuples, e.g. (task 3706, measured
    2026-08-06 via ``GRAPH.RO_QUERY dark_factory "CALL db.indexes()"``)::

        [[1, 'label'], [1, 'properties'], [1, 'types'], [1, 'options'],
         [1, 'language'], [1, 'stopwords'], [1, 'entitytype'], [1, 'status'],
         [1, 'info']]

    CYPHER DISPATCH (task 4340).  Both mocks answer per the cypher they are
    given, rather than returning one static result for everything:

      - a cypher containing ``count(``      -> ``[[len(rows)]]``, a single row
      - a cypher containing ``SKIP n LIMIT m`` -> ``rows[n : n + m]``
      - anything else                       -> ``rows``, exactly as before

    This exists because two whole-graph reads are now paginated, and a
    paginated read issues a single-row ``count(*)`` census probe before its
    SKIP/LIMIT pages.  A static fixture would answer that census with a page
    of edge rows, whose first column is a uuid string — ``int('node-1')``
    raises, the count is unusable, and every caller would silently flip to
    ``complete=False`` plus a WARNING.  A shared fixture that lies about the
    read shape it stands in for is worse than a per-test patch: the next
    person to paginate something rediscovers the same trap.

    This fixture deliberately does NOT simulate the server's
    ``RESULTSET_SIZE`` truncation.  ONE ro_query-level double owns that
    behaviour — ``test_graph_read_pagination.FakeCappedGraph``, which also
    carries the stateful query log the truncation tests need — because two
    doubles that both claim to stand in for the same server drift, and the
    drift shows up as a test that passes against a fake nothing else agrees
    with.  A test that needs the cap should use that one.
    """
    skip_limit_re = re.compile(r'SKIP\s+(\d+)\s+LIMIT\s+(\d+)', re.IGNORECASE)
    # Deliberately NARROW: only a query whose entire projection is a bare row
    # count is a census probe. A loose `'count(' in cypher` test also captures
    # ordinary queries that return a count as one column among several — e.g.
    # find_duplicate_entity_nodes' `RETURN n.uuid, ..., count(e)` — and would
    # hand them a single-column [[n]] row, raising IndexError deep inside the
    # method under test rather than anywhere near the fixture.
    census_re = re.compile(r'RETURN\s+count\(\*\)\s*$', re.IGNORECASE)

    def _factory(
        rows: list[list] | None = None,
        *,
        ro_rows: list[list] | None = None,
        q_rows: list[list] | None = None,
        header: list | None = None,
    ) -> MagicMock:
        header_value = header if header is not None else []
        if ro_rows is not None or q_rows is not None:
            ro_row_data = ro_rows if ro_rows is not None else (rows or [])
            q_row_data = q_rows if q_rows is not None else (rows or [])
        else:
            ro_row_data = rows if rows is not None else []
            q_row_data = ro_row_data

        def _make_side_effect(row_data: list[list]):
            def _respond(cypher='', params=None, *args, **kwargs) -> MagicMock:
                text = cypher if isinstance(cypher, str) else ''
                if census_re.search(text.strip()):
                    # A single-row aggregate: never truncated by the row cap,
                    # and it agrees with the pages by construction.
                    result_set = [[len(row_data)]]
                else:
                    match = skip_limit_re.search(text)
                    if match:
                        skip, limit = int(match.group(1)), int(match.group(2))
                        result_set = row_data[skip: skip + limit]
                    else:
                        result_set = row_data
                result = MagicMock()
                result.result_set = result_set
                result.header = header_value
                return result

            return _respond

        graph_mock = MagicMock()
        graph_mock.query = AsyncMock(side_effect=_make_side_effect(q_row_data))
        graph_mock.ro_query = AsyncMock(side_effect=_make_side_effect(ro_row_data))
        return graph_mock

    return _factory


@pytest.fixture
def make_fake_maintenance_service():
    """Factory fixture: returns a callable(mock_cfg, mock_service) -> async context manager."""
    def _factory(mock_cfg, mock_service):
        @asynccontextmanager
        async def fake(config_path=None, *, config=None, open_as=None):
            yield mock_cfg, mock_service

        return fake

    return _factory


@pytest.fixture
def make_edge_backend():
    """Factory fixture: callable(backend, *, nodes, edges, nodes_read=None, edges_read=None) -> backend.

    Stubs the two paginated whole-graph reads, ``enumerate_entity_nodes`` and
    ``enumerate_all_valid_edges``, to return ``(nodes, nodes_read)`` and
    ``(edges, edges_read)``.  A read left as None is a proven-complete
    ``complete_paged_read`` sized to its collection.  Pass
    ``incomplete_paged_read(kind)`` to drive the completeness policy.

    The back-compat shims ``list_entity_nodes`` / ``get_all_valid_edges`` stay
    REAL: they delegate to these stubs and apply the shared policy, so a
    caller on either surface reads the same corpus.
    """
    def _factory(backend, *, nodes, edges, nodes_read=None, edges_read=None):
        if nodes_read is None:
            nodes_read = complete_paged_read(rows_seen=len(nodes))
        if edges_read is None:
            edges_read = complete_paged_read(
                rows_seen=sum(len(v) for v in edges.values())
            )
        backend.enumerate_entity_nodes = AsyncMock(return_value=(nodes, nodes_read))
        backend.enumerate_all_valid_edges = AsyncMock(return_value=(edges, edges_read))
        return backend

    return _factory


@pytest.fixture
def mock_config(tmp_path) -> FusedMemoryConfig:
    """A FusedMemoryConfig that doesn't require real API keys or services.

    NOT hermetic, despite reading that way.  ``FusedMemoryConfig`` is a
    pydantic-settings ``BaseSettings``: only the sections passed explicitly
    below are fixed here.  Every other field — ``taskmaster`` among them —
    comes from the YAML that ``_isolate_fm_config`` pins and from the
    environment (the model sets ``env_prefix=''``).  A test asserting on a
    field this factory does not name is asserting on the tracked
    ``fused-memory/config/config.yaml``, not on a code default.

    ``write_triage.enabled`` is the one YAML-sourced field pinned here, to
    off: the tracked YAML ships it on (task 3169), and with it on every
    Mem0-primary ``add_memory`` in a unit test would reach the real judge
    client.  A test of the triage path opts in on its own config.
    ``overreach_guard.shadow_enabled`` is pinned off for the same reason: with
    it on, every decision write in a unit test would reach the real overreach
    judge; a test of the shadow opts in on its own config.
    ``mem0.persist_history`` is pinned off too: with it on, any test that
    builds a real mem0 instance from this config would write the
    process-shared, xdist-contended, sandbox-read-only
    ``$MEM0_DIR/history.db`` rather than a private in-memory DB; a test of the
    persisted default opts in on its own config.
    """
    config = FusedMemoryConfig(
        llm=LLMConfig(
            provider='openai',
            model='gpt-4o-mini',
            providers=LLMProvidersConfig(
                openai=OpenAIProviderConfig(api_key='test-key'),
            ),
        ),
        embedder=EmbedderConfig(
            provider='openai',
            model='text-embedding-3-small',
            providers=EmbedderProvidersConfig(
                openai=OpenAIProviderConfig(api_key='test-key'),
            ),
        ),
        routing=RoutingConfig(
            use_heuristics=True,
            llm_fallback=False,
            confidence_threshold=0.7,
        ),
        queue=QueueConfig(
            semaphore_limit=5,
            workers_per_group=2,
            max_attempts=3,
            retry_base_seconds=0.05,
            write_timeout_seconds=2.0,
            data_dir=str(tmp_path / 'queue'),
        ),
    )
    config.write_triage.enabled = False
    config.overreach_guard.shadow_enabled = False
    config.mem0.persist_history = False
    return config


# ---------------------------------------------------------------------------
# The integration lane's in-use collection lease (task 4775)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _integration_collection_lease(request):
    """Hold an in-use lease for the duration of every ``integration`` test.

    ``scripts/cleanup_test_collections.py`` runs from cron every six hours
    and deletes every collection under ``PREFIXES`` unconditionally.  A live
    integration test seeds under one of those prefixes, so an unguarded
    sweep landing between its seed and its assertions empties the corpus out
    from under it — and leaves nothing behind pointing at the reaper.

    MARKER-KEYED AND AUTOUSE, rather than a module-level
    ``pytest.mark.usefixtures``.  A module-level opt-in could not reach two
    of the three modules that need it: ``test_memory_eval_retrieval_probe.py``
    and ``test_memory_eval_staleness_sweep.py`` deliberately mark
    ``integration`` PER-TEST, because ``addopts = -m 'not integration'``
    means a module-level mark would deselect the ~170 pure tests each of
    them carries (both files say so in a comment).  More importantly, ANY
    per-module opt-in is a thing a future integration module can forget, and
    silently forgetting the guard is exactly the failure this exists to
    prevent — the same argument the reaper's own docstring makes about a
    prefix coined in one file and reaped by a constant in another.

    Costs an unmarked test nothing: it yields immediately, loads no script
    and creates no directory, so the merge lane (which runs under
    ``-m 'not integration'``) never writes into the machine-global lease
    directory the live cron reads.

    The reaper is loaded LAZILY here rather than at conftest import time, so
    a session that never runs an integration test does not pay for it — the
    same deferral ``_fm_qdrant_live.qdrant_skipif`` applies to its probe.
    Via ``load_script_module`` — do not add another local
    ``spec_from_file_location`` loader (tasks 3738/3895).
    """
    if request.node.get_closest_marker('integration') is None:
        yield
        return

    from _fm_helpers import load_script_module

    reaper = load_script_module(
        Path(__file__).parent.parent / 'scripts' / 'cleanup_test_collections.py',
    )
    with reaper.hold_lease(owner=request.node.nodeid):
        yield
