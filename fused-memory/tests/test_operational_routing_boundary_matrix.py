"""ζ boundary-integration-gate matrix — operational-routing two-way boundary
(PRD ``plans/operational-ask-routing-prd.md``, task ζ/2806).

Unlike most of ``fused-memory/tests``, this suite is deliberately an
INTEGRATION gate, not a synthetic-input unit test: every scenario drives the
REAL read paths — the real ``submit_task``/``resolve_ticket``/``get_task``
MCP tools backed by a real :class:`SqliteTaskBackend` + real
``TaskInterceptor`` (task state), and a real ``EscalationQueue`` (escalation
state) — rather than mocking the interceptor and inspecting the metadata
FORWARDED to it (the pattern the α–ε leaf tests already use). All production
substrate this matrix asserts on landed via four already-merged dependency
tasks:

- α/2801: ``TaskMetadata.operational_mode`` Literal['gate','llm']='gate';
  enforce-mode ``parse_metadata(direction='write', enforce=True)`` raises on
  an invalid value.
- β/2802: ``inject_operational_routing`` (operational_routing_guard.py),
  wired into both ``tools.py:submit_task`` and
  ``TaskInterceptor.submit_task`` — coerces a declared
  ``execution_class ∈ {operational, decision}`` submission to a
  deterministic pure gate; ``operational`` + ``operational_mode='llm'``
  additionally stamps the ``x_operational_llm_gate`` marker.
- γ/2803: ``DeterministicRunner`` emits the ``operational_llm_needs_lane``
  token in the born-at-L2 escalation summary/detail when that marker is
  present (orchestrator-side; see ``orchestrator/tests/test_operational_routing_boundary_matrix.py``
  for the γ/scheduler-side realization, matrix row 4b).
- δ/2804: ``operational_ask_registry.match_candidate`` returns ``None``
  early for a TAGGED operational/decision candidate (the β boundary owns
  it); the untagged-legacy substring fallback is retained.
- ε/2805: ``render_source_completion_section`` is wired into both the
  Stage 1 and Stage 2 recon system prompts.

A RED result anywhere in this module is therefore a genuine integration
gap in already-landed, already-merged code — not a synthetic-input failure.
"""

from __future__ import annotations

import asyncio
import contextlib
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from shared.pure_gate_provenance import PURE_GATE_FROM_KEY

from fused_memory.middleware.curator_types import CuratorDecision
from fused_memory.middleware.operational_ask_registry import OperationalAskEntry
from fused_memory.middleware.operational_routing_guard import OPERATIONAL_LLM_GATE_MARKER_KEY
from fused_memory.middleware.task_curator import TaskCurator
from fused_memory.reconciliation.consolidation_gate import build_consolidation_gate_task
from fused_memory.server.tools import create_mcp_server


@pytest.fixture(autouse=True)
def passthrough_main_checkout(monkeypatch):
    """Stub resolve_main_checkout to pass its argument through unchanged.

    Mirrors test_task_tools.py's fixture of the same name: this suite's
    project roots are synthetic ``tmp_path``-based paths, not real git
    worktrees, so the real resolver would reject them.
    """
    monkeypatch.setattr(
        'fused_memory.server.tools.resolve_main_checkout', lambda p: str(p),
    )


async def _build_stack(tmp_path, *, enforce: bool):
    """Construct a live SqliteTaskBackend + EventBuffer + TicketStore +
    real TaskInterceptor + create_mcp_server stack.

    Mirrors ``real_task_stack`` (test_task_tools.py:51-93), with one
    addition this matrix's normal-path scenarios need: a real, non-None
    ``config`` (curator enabled — the default) so
    ``TaskInterceptor._get_curator()`` actually constructs a
    :class:`TaskCurator` instead of short-circuiting to ``None``. Scenario 1
    (step-5) neutralizes ``TaskCurator.curate_prepared`` at the class level and needs
    a REAL curator instance for that patch to matter (proving the boundary,
    not a merely-absent curator, coerced); scenario 5 (step-7) needs the
    curator's untagged-legacy substring fallback to genuinely run.
    ``config.taskmaster`` is explicitly cleared so ``_get_curator()``'s
    one-shot corpus-backfill background task never fires (it requires a
    truthy ``config.taskmaster.project_root``) — keeps the stack hermetic
    regardless of what the ambient fused-memory/config/config.yaml contains.
    ``config.curator.operational_ask_registry_path`` is set to a fixed
    placeholder so scenario 5's registry-injection helper (step-6) can
    short-circuit ``_maybe_route_deterministic``'s ``cfg_path is None``
    early-out; the placeholder is never actually read from disk because
    scenario 5 monkeypatches the loader function itself.
    """
    from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
    from fused_memory.config.schema import CuratorConfig, FusedMemoryConfig, TaskmasterConfig
    from fused_memory.middleware.task_interceptor import TaskInterceptor
    from fused_memory.middleware.ticket_store import TicketStore
    from fused_memory.reconciliation.event_buffer import EventBuffer

    backend = SqliteTaskBackend(
        TaskmasterConfig(project_root=str(tmp_path)), task_metadata_enforce=enforce,
    )
    await backend.start()
    event_buffer = EventBuffer(db_path=tmp_path / 'zeta_eb.db', buffer_size_threshold=100)
    await event_buffer.initialize()
    ticket_store = TicketStore(tmp_path / 'zeta_tickets.db')
    await ticket_store.initialize()

    config = FusedMemoryConfig()
    config.taskmaster = None
    config.curator = CuratorConfig(
        operational_ask_registry_path='zeta_unused_operational_ask_registry.yaml',
    )

    interceptor = TaskInterceptor(backend, None, event_buffer, config, ticket_store=ticket_store)
    server = create_mcp_server(AsyncMock(), task_interceptor=interceptor)
    return server, interceptor, backend, event_buffer, ticket_store


async def _teardown_stack(interceptor, ticket_store, event_buffer, backend):
    """Mirrors real_task_stack's teardown: close ticket_store, cancel any
    live curator-worker tasks, then close event_buffer and backend."""
    await ticket_store.close()
    for _wt in list(interceptor._worker_tasks.values()):
        if not _wt.done():
            _wt.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await _wt
    await event_buffer.close()
    await backend.close()


@pytest_asyncio.fixture
async def _real_stack(tmp_path):
    """Warn-mode real stack: yields ``(server, interceptor)``."""
    server, interceptor, backend, event_buffer, ticket_store = await _build_stack(
        tmp_path, enforce=False,
    )
    try:
        yield server, interceptor
    finally:
        await _teardown_stack(interceptor, ticket_store, event_buffer, backend)


@pytest_asyncio.fixture
async def _enforce_stack(tmp_path):
    """Enforce-mode real stack (``task_metadata_enforce=True``): yields
    ``(server, interceptor)``.

    Mirrors test_task_metadata_boundary.py's ``make_backend(enforce=True)``
    — scenario 6 (step-8) needs this to exercise the backend write-boundary
    rejection (the default backend runs warn-only and would not reject).
    """
    server, interceptor, backend, event_buffer, ticket_store = await _build_stack(
        tmp_path, enforce=True,
    )
    try:
        yield server, interceptor
    finally:
        await _teardown_stack(interceptor, ticket_store, event_buffer, backend)


async def _get_task_meta(server, root: str, task_id: str) -> dict:
    """Read back a task's metadata dict via the real get_task MCP tool."""
    result = await server._tool_manager.call_tool(
        'get_task', {'id': task_id, 'project_root': root},
    )
    assert 'error' not in result, f'get_task failed unexpectedly: {result!r}'
    return result['metadata']


async def _submit_normal_and_get(
    stack: tuple, root: str, metadata: dict | None, monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict, dict]:
    """Drive a NORMAL (non-planning_mode) submit_task -> resolve_ticket ->
    get_task round-trip, with the curator neutralized to a no-op 'create'.
    Returns ``(submit_result, stored_metadata)``.

    Monkeypatches ``TaskCurator.curate_prepared`` at the CLASS level to an
    async stub that answers every bundle with a plain ``action='create'``
    decision carrying no corpus/LLM-derived routing opinion of its own. Patching the class
    (rather than a specific instance) matters because the interceptor's
    curator is lazily constructed inside the ticket worker
    (``TaskInterceptor._get_curator``) AFTER this helper runs — patching the
    class before the submit call means whichever instance ``_get_curator``
    goes on to build still resolves ``.curate_prepared`` through the patched class
    attribute, so a REAL ``TaskCurator`` is still consulted (proving the
    boundary — not a merely-absent curator — is what coerces the result).
    This isolates the submit-boundary coercion (``inject_operational_routing``,
    task β) as the SOLE possible source of a deterministic pure-gate
    ``task_kind`` on this path: a no-op 'create' decision carries no routing
    opinion of its own.
    """
    async def _neutral_curate_prepared(self, prepared, project_id, project_root):
        return [
            CuratorDecision(action='create', justification='ζ-test-neutralized')
            for _ in prepared
        ]

    monkeypatch.setattr(TaskCurator, 'curate_prepared', _neutral_curate_prepared)

    server, _interceptor = stack
    submit_result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Zeta boundary probe: normal submit',
            'description': 'Normal (non-planning_mode) submission for the ζ boundary matrix.',
            'metadata': metadata,
        },
    )
    assert 'error' not in submit_result, f'submit_task failed unexpectedly: {submit_result!r}'
    ticket = submit_result['ticket']

    resolved = await server._tool_manager.call_tool(
        'resolve_ticket',
        {'ticket': ticket, 'project_root': root, 'timeout_seconds': 30},
    )
    assert resolved.get('status') == 'created', f'resolve_ticket did not create: {resolved!r}'
    task_id = resolved['task_id']

    return submit_result, await _get_task_meta(server, root, task_id)


# ---------------------------------------------------------------------------
# Scenario 2 — gate via planning_mode (matrix row 1/2: operational+gate)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planning_mode_operational_gate_coerces_to_pure_gate(_real_stack, tmp_path):
    """A planning_mode submit declaring execution_class='operational' +
    operational_mode='gate' is coerced to a deterministic pure gate.

    planning_mode bypasses the curator entirely (_submit_task_planning_mode
    is a synchronous, curator-free path), so this independently proves the
    submit-boundary coercion (inject_operational_routing, task β) fires on
    its own — the curator is never even consulted on this path.
    """
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Zeta boundary probe: gate via planning_mode',
            'description': 'Operational human-gated ask, submitted via planning_mode.',
            'planning_mode': True,
            'metadata': {
                'execution_class': 'operational',
                'operational_mode': 'gate',
            },
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'
    task_id = result['task_id']

    meta = await _get_task_meta(server, root, task_id)

    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert 'before_done' not in meta, f'got {meta!r}'


# ---------------------------------------------------------------------------
# Scenario 3 — decision -> pure gate (matrix row 1/3: decision, any mode)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planning_mode_decision_coerces_to_pure_gate(_real_stack, tmp_path):
    """A planning_mode submit declaring execution_class='decision' (no
    operational_mode) is also coerced to a deterministic pure gate.

    Confirms operational_routing_guard.inject_operational_routing maps
    execution_class='decision' (any/absent operational_mode) to the same
    pure-gate shape as the operational+gate case (scenario 2).
    """
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Zeta boundary probe: decision ask',
            'description': 'A judgment-call decision ask, submitted via planning_mode.',
            'planning_mode': True,
            'metadata': {'execution_class': 'decision'},
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'
    task_id = result['task_id']

    meta = await _get_task_meta(server, root, task_id)

    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert 'before_done' not in meta, f'got {meta!r}'


# ---------------------------------------------------------------------------
# Scenario 4a — llm task state (matrix row 4, producer half: the llm-gate
# marker + preserved operational_mode that task γ's DeterministicRunner
# (orchestrator/tests/test_operational_routing_boundary_matrix.py, scenario
# 4b) consumes).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planning_mode_operational_llm_stamps_gate_marker(_real_stack, tmp_path):
    """A planning_mode submit declaring execution_class='operational' +
    operational_mode='llm' is coerced to a deterministic pure gate AND
    stamped with the machine-checkable llm-gate marker.

    Confirms inject_operational_routing's llm sub-branch: the pure-gate
    shape applies (task_kind/always_escalates/before_done, as in scenario
    2) PLUS OPERATIONAL_LLM_GATE_MARKER_KEY is stamped True, PLUS the
    declared operational_mode='llm' survives the pure-gate stamp verbatim
    (both are readable by consumers — task γ's DeterministicRunner reads
    either).
    """
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Zeta boundary probe: llm gate needs a lane',
            'description': 'Operational ask that needs an LLM lane, submitted via planning_mode.',
            'planning_mode': True,
            'metadata': {
                'execution_class': 'operational',
                'operational_mode': 'llm',
            },
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'
    task_id = result['task_id']

    meta = await _get_task_meta(server, root, task_id)

    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert meta[OPERATIONAL_LLM_GATE_MARKER_KEY] is True, f'got {meta!r}'
    assert meta['operational_mode'] == 'llm', f'got {meta!r}'


# ---------------------------------------------------------------------------
# Scenario 1 — gate via NORMAL submit (matrix row 1/2: operational+gate,
# the two-way twin of scenario 2's planning_mode realization).
# ---------------------------------------------------------------------------


@pytest.mark.host
@pytest.mark.asyncio
async def test_normal_submit_operational_gate_coerces_to_pure_gate(
    _real_stack, tmp_path, monkeypatch,
):
    """A NORMAL (non-planning_mode) submit declaring execution_class='operational'
    + operational_mode='gate' is coerced to a deterministic pure gate, even
    with a REAL (curator-neutralized) curator in the loop.

    Uses _submit_normal_and_get (step-4), which monkeypatches
    TaskCurator.curate_prepared to a no-op 'create' decision carrying no routing opinion of its own — so a
    deterministic task_kind surviving persist+read-back on THIS path can only
    have come from the submit-boundary coercion (inject_operational_routing,
    task β), never from the curator. Two-way with scenario 2: that scenario
    proves the coercion on the curator-BYPASSING planning_mode path; this one
    proves it on the curator-CONSULTED normal path.
    """
    root = str(tmp_path / 'proj')

    _, meta = await _submit_normal_and_get(
        _real_stack,
        root,
        {'execution_class': 'operational', 'operational_mode': 'gate'},
        monkeypatch,
    )

    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert 'before_done' not in meta, f'got {meta!r}'


def _inject_operational_registry(
    monkeypatch: pytest.MonkeyPatch, entry: OperationalAskEntry,
) -> None:
    """Monkeypatch the operational-ask registry loader to return a single
    injected entry, for scenario 5's untagged-legacy substring-fallback test.

    Patches ``fused_memory.middleware.task_curator.load_operational_registry``
    at the MODULE level (never the shipped config/operational_ask_registry.yaml —
    a production-config edit is out of scope for this test-only task).
    ``TaskCurator.__init__`` reads this name from its own module when it binds
    ``self._operational_registry``'s loader, and the ticket worker constructs
    the curator lazily, after this patch — so the patched binding is picked up
    regardless of whatever (unread — scenario 5 never touches disk) path
    ``config.curator.operational_ask_registry_path`` names. The curator is
    deliberately left ACTIVE here (unlike ``_submit_normal_and_get``'s
    ``TaskCurator.curate_prepared`` neutralization) — scenario 5 must reach
    ``_maybe_route_deterministic`` for real.
    """
    def _fake_load(path):  # path unread; see docstring
        return [entry]

    monkeypatch.setattr(
        'fused_memory.middleware.task_curator.load_operational_registry',
        _fake_load,
    )


_LEGACY_PROBE_ENTRY = OperationalAskEntry(
    name='zeta_legacy_probe',
    reason="ζ scenario 5: untagged-legacy operational maintenance probe",
    title_substrings=['legacy operational maintenance'],
    description_substrings=['dry-run then apply against a live external store'],
)
_LEGACY_PROBE_TITLE = 'Zeta boundary probe: legacy operational maintenance ask'
_LEGACY_PROBE_DESCRIPTION = (
    'Recurring housekeeping: dry-run then apply against a live '
    'external store, zero repo files modified.'
)


# ---------------------------------------------------------------------------
# Scenario 5 — untagged legacy ask -> curator substring fallback intact
# (matrix row 5: the delta-retained untagged-legacy path; NOT owned by the
# beta submit boundary, since there is no execution_class to coerce on).
# ---------------------------------------------------------------------------


@pytest.mark.host
@pytest.mark.asyncio
async def test_untagged_legacy_ask_still_routed_by_curator_fallback(
    _real_stack, tmp_path, monkeypatch,
):
    """An UNTAGGED (no execution_class) submission matching a registry entry
    is still routed to a deterministic pure gate by the curator's
    untagged-legacy substring fallback (TaskCurator._maybe_route_deterministic),
    entirely independent of the beta submit-boundary coercion (which never
    fires here — inject_operational_routing is a byte-identical no-op for a
    submission with no declared execution_class).

    Unlike scenario 1, the curator is left ACTIVE (curate is NOT
    neutralized) — this proves delta's retained substring loop still fires
    post-boundary, short-circuiting before any LLM call
    (task_curator.py:1261).
    """
    _inject_operational_registry(monkeypatch, _LEGACY_PROBE_ENTRY)

    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    submit_result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': _LEGACY_PROBE_TITLE,
            'description': _LEGACY_PROBE_DESCRIPTION,
        },
    )
    assert 'error' not in submit_result, f'submit_task failed unexpectedly: {submit_result!r}'
    ticket = submit_result['ticket']

    resolved = await server._tool_manager.call_tool(
        'resolve_ticket',
        {'ticket': ticket, 'project_root': root, 'timeout_seconds': 30},
    )
    assert resolved.get('status') == 'created', f'resolve_ticket did not create: {resolved!r}'
    task_id = resolved['task_id']

    meta = await _get_task_meta(server, root, task_id)

    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert meta[PURE_GATE_FROM_KEY] == 'operational_ask_registry', f'got {meta!r}'
    # The curator decides route_deterministic inside the ticket worker, after
    # submit_task has already returned the ticket, so this path's record is the
    # stamp plus resolve_ticket's route_deterministic reason, never a notice.
    assert 'routing_notice' not in submit_result, f'got {submit_result!r}'


# ---------------------------------------------------------------------------
# Provenance stamp — every conversion records what triggered it in
# metadata.pure_gate_from, and the stamp survives both write paths.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planning_mode_operational_stamp_preserves_siblings_and_survives_update_merge(
    _real_stack, tmp_path, monkeypatch,
):
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Pure-gate provenance probe: planning_mode stamp',
            'description': 'Operational ask carrying sibling metadata keys, via planning_mode.',
            'planning_mode': True,
            'metadata': {
                'execution_class': 'operational',
                'files': ['docs/x.md'],
                'prd_path': 'plans/x.md',
                'x_probe_sibling': 'kept',
            },
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'
    task_id = result['task_id']

    meta = await _get_task_meta(server, root, task_id)

    assert meta[PURE_GATE_FROM_KEY] == 'execution_class=operational', f'got {meta!r}'
    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert meta['files'] == ['docs/x.md'], f'got {meta!r}'
    assert meta['prd_path'] == 'plans/x.md', f'got {meta!r}'
    assert meta['x_probe_sibling'] == 'kept', f'got {meta!r}'
    assert meta['human_decomposed'] is True, f'got {meta!r}'

    async def _no_corpus_reembed(self, task_id, candidate, project_id):
        return None

    monkeypatch.setattr(TaskCurator, 'reembed_task', _no_corpus_reembed)
    updated = await server._tool_manager.call_tool(
        'update_task', {'id': task_id, 'project_root': root, 'metadata': {'x_followup': 1}},
    )
    assert 'error' not in updated, f'update_task failed unexpectedly: {updated!r}'

    after = await _get_task_meta(server, root, task_id)

    assert after[PURE_GATE_FROM_KEY] == 'execution_class=operational', f'got {after!r}'
    assert after['files'] == ['docs/x.md'], f'got {after!r}'
    assert after['prd_path'] == 'plans/x.md', f'got {after!r}'
    assert after['x_probe_sibling'] == 'kept', f'got {after!r}'
    assert after['x_followup'] == 1, f'got {after!r}'


@pytest.mark.host
@pytest.mark.asyncio
async def test_normal_submit_operational_stamp_reaches_stored_task(
    _real_stack, tmp_path, monkeypatch,
):
    root = str(tmp_path / 'proj')

    _, meta = await _submit_normal_and_get(
        _real_stack,
        root,
        {'execution_class': 'decision', 'files': ['docs/y.md']},
        monkeypatch,
    )

    assert meta[PURE_GATE_FROM_KEY] == 'execution_class=decision', f'got {meta!r}'
    assert meta['files'] == ['docs/y.md'], f'got {meta!r}'


# ---------------------------------------------------------------------------
# Routing notice — the submit response says when a submit path converted the
# submission, on both creation paths, and stays silent otherwise.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planning_mode_operational_response_carries_routing_notice(_real_stack, tmp_path):
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Routing notice probe: planning_mode',
            'description': 'Operational ask, submitted via planning_mode.',
            'planning_mode': True,
            'metadata': {'execution_class': 'operational'},
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'

    assert result['routing_notice']['pure_gate_from'] == 'execution_class=operational', f'got {result!r}'
    meta = await _get_task_meta(server, root, result['task_id'])
    assert meta[PURE_GATE_FROM_KEY] == 'execution_class=operational', f'got {meta!r}'
    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'


@pytest.mark.host
@pytest.mark.asyncio
async def test_normal_submit_operational_ticket_response_carries_routing_notice(
    _real_stack, tmp_path, monkeypatch,
):
    root = str(tmp_path / 'proj')

    submit_result, meta = await _submit_normal_and_get(
        _real_stack, root, {'execution_class': 'operational'}, monkeypatch,
    )

    assert 'ticket' in submit_result, f'got {submit_result!r}'
    assert submit_result['routing_notice']['pure_gate_from'] == 'execution_class=operational', (
        f'got {submit_result!r}'
    )
    assert meta[PURE_GATE_FROM_KEY] == 'execution_class=operational', f'got {meta!r}'


@pytest.mark.asyncio
@pytest.mark.parametrize('metadata', [None, {'execution_class': 'code_tdd'}], ids=['none', 'code_tdd'])
async def test_unconverted_submission_carries_no_routing_notice_or_stamp(
    _real_stack, tmp_path, metadata,
):
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Routing notice probe: unconverted',
            'description': 'An ordinary agent-executable submission, via planning_mode.',
            'planning_mode': True,
            'metadata': metadata,
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'

    assert 'routing_notice' not in result, f'got {result!r}'
    meta = await _get_task_meta(server, root, result['task_id'])
    assert PURE_GATE_FROM_KEY not in meta, f'got {meta!r}'


@pytest.mark.host
@pytest.mark.asyncio
@pytest.mark.parametrize('metadata', [None, {'execution_class': 'code_tdd'}], ids=['none', 'code_tdd'])
async def test_normal_submit_unconverted_ticket_carries_no_routing_notice_or_stamp(
    _real_stack, tmp_path, monkeypatch, metadata,
):
    root = str(tmp_path / 'proj')

    submit_result, meta = await _submit_normal_and_get(_real_stack, root, metadata, monkeypatch)

    assert 'ticket' in submit_result, f'got {submit_result!r}'
    assert 'routing_notice' not in submit_result, f'got {submit_result!r}'
    assert PURE_GATE_FROM_KEY not in meta, f'got {meta!r}'


@pytest.mark.asyncio
async def test_planning_mode_failed_write_carries_no_routing_notice(_real_stack, tmp_path, monkeypatch):
    server, interceptor = _real_stack
    root = str(tmp_path / 'proj')
    monkeypatch.setattr(
        interceptor.taskmaster, 'add_task', AsyncMock(side_effect=RuntimeError('backend down')),
    )

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Routing notice probe: failed planning_mode write',
            'description': 'Operational ask whose planning_mode insert fails.',
            'planning_mode': True,
            'metadata': {'execution_class': 'operational'},
        },
    )

    assert result.get('error_type') == 'RuntimeError', f'got {result!r}'
    assert 'routing_notice' not in result, f'got {result!r}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('task_kind', 'metadata'),
    [
        ('deterministic', {'always_escalates': True, 'execution_class': 'operational'}),
        ('normal', {'execution_class': 'code_tdd'}),
    ],
    ids=['declared_gate', 'code_tdd'],
)
async def test_caller_supplied_stamp_is_dropped_at_the_submit_boundary(
    _real_stack, tmp_path, task_kind, metadata,
):
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': 'Routing notice probe: caller-supplied stamp',
            'description': 'Metadata cloned from get_task, still carrying a pure_gate_from stamp.',
            'planning_mode': True,
            'task_kind': task_kind,
            'metadata': {**metadata, PURE_GATE_FROM_KEY: 'execution_class=operational'},
        },
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'

    assert 'routing_notice' not in result, f'got {result!r}'
    meta = await _get_task_meta(server, root, result['task_id'])
    assert PURE_GATE_FROM_KEY not in meta, f'got {meta!r}'


@pytest.mark.asyncio
async def test_planning_mode_declared_consolidation_gate_gets_no_notice_or_stamp(_real_stack, tmp_path):
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')
    spec = build_consolidation_gate_task(topic='routing-notice-declared-gate')

    result = await server._tool_manager.call_tool(
        'submit_task', {**spec.as_submit_task_kwargs(), 'project_root': root, 'planning_mode': True},
    )
    assert 'error' not in result, f'submit_task failed unexpectedly: {result!r}'

    assert 'routing_notice' not in result, f'got {result!r}'
    meta = await _get_task_meta(server, root, result['task_id'])
    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert meta['execution_class'] == 'operational', f'got {meta!r}'
    assert PURE_GATE_FROM_KEY not in meta, f'got {meta!r}'


@pytest.mark.host
@pytest.mark.asyncio
async def test_untagged_declared_gate_routed_by_registry_is_not_stamped(
    _real_stack, tmp_path, monkeypatch,
):
    _inject_operational_registry(monkeypatch, _LEGACY_PROBE_ENTRY)
    server, _interceptor = _real_stack
    root = str(tmp_path / 'proj')

    submit_result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': _LEGACY_PROBE_TITLE,
            'description': _LEGACY_PROBE_DESCRIPTION,
            'task_kind': 'deterministic',
            'metadata': {'always_escalates': True},
        },
    )
    assert 'error' not in submit_result, f'submit_task failed unexpectedly: {submit_result!r}'

    resolved = await server._tool_manager.call_tool(
        'resolve_ticket',
        {'ticket': submit_result['ticket'], 'project_root': root, 'timeout_seconds': 30},
    )
    assert resolved.get('status') == 'created', f'resolve_ticket did not create: {resolved!r}'
    assert resolved['reason'].startswith('create: route_deterministic'), f'got {resolved!r}'

    meta = await _get_task_meta(server, root, resolved['task_id'])
    assert meta['task_kind'] == 'deterministic', f'got {meta!r}'
    assert meta['always_escalates'] is True, f'got {meta!r}'
    assert PURE_GATE_FROM_KEY not in meta, f'got {meta!r}'


# ---------------------------------------------------------------------------
# Scenario 6 — invalid operational_mode -> ValidationError, no task created
# (matrix row 6: the alpha write-boundary rejection, surfaced through
# submit_task in enforce mode).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_operational_mode_rejected_and_no_task_created(
    _enforce_stack, tmp_path,
):
    """A planning_mode submit declaring an unrecognized ``operational_mode``
    is rejected with a ValidationError, and no task row is created.

    The β submit-boundary coercion (``inject_operational_routing``) does NOT
    reject invalid ``operational_mode`` values by design (see its module
    docstring: ``operational`` + any mode other than ``llm`` takes the plain
    pure-gate branch, preserving the declared ``operational_mode`` verbatim
    via ``pure_gate_stamped``'s shallow copy) — rejection is
    owned by the shared ``TaskMetadata`` ``Literal['gate', 'llm']`` enforced
    at the backend WRITE boundary (``parse_metadata(direction='write',
    enforce=True)``), which only an ENFORCE-mode backend
    (``task_metadata_enforce=True``) actually raises on — the default
    backend runs warn-only (hence ``_enforce_stack``, not ``_real_stack``,
    here). The enforce-mode ``add_task`` raises a pydantic
    ``ValidationError`` from inside its write transaction, which
    ``_submit_task_planning_mode``'s exception handler wraps as
    ``{'error': ..., 'error_type': 'ValidationError'}``
    (task_interceptor.py:2349-2354), and the transaction rolls back before
    any INSERT — precedent: test_task_metadata_boundary.py's
    rolled-back-INSERT pattern (:41-63, 179-211).
    """
    server, _interceptor = _enforce_stack
    root = str(tmp_path / 'proj')
    title = 'Zeta boundary probe: invalid operational_mode'

    result = await server._tool_manager.call_tool(
        'submit_task',
        {
            'project_root': root,
            'title': title,
            'description': 'Operational ask declaring a bogus operational_mode, via planning_mode.',
            'planning_mode': True,
            'metadata': {
                'execution_class': 'operational',
                'operational_mode': 'bogus',
            },
        },
    )
    assert result.get('error_type') == 'ValidationError', f'got {result!r}'

    tasks_result = await server._tool_manager.call_tool(
        'get_tasks', {'project_root': root},
    )
    assert 'error' not in tasks_result, f'get_tasks failed unexpectedly: {tasks_result!r}'
    titles = [t.get('title') for t in tasks_result.get('tasks', [])]
    assert title not in titles, f'got {tasks_result!r}'


# ---------------------------------------------------------------------------
# Scenario 7 — recon source-completion: rendered Stage 1/2 system prompts
# (matrix row 7: the epsilon directive, asserted on the ASSEMBLED prompt
# product the recon agents actually run with — a functional artifact, not a
# docstring/comment introspection).
# ---------------------------------------------------------------------------


def test_recon_stage_prompts_carry_source_completion_directives():
    """The assembled Stage 1 and Stage 2 system prompts both carry the ε
    source-completion directives, and the residual-filing clause correctly
    splits by each stage's tool authority.

    Stage 2 (``build_stage2_system_prompt``, ``can_file_tasks=True`` at the
    ``render_source_completion_section`` call site in stage2.py) holds
    ``submit_task`` and files the residual itself; Stage 1
    (``STAGE1_SYSTEM_PROMPT``, ``can_file_tasks=False`` in stage1.py) does
    NOT hold it (``DISALLOW_TASK_WRITES``) and must relay to Stage 2 via
    ``flag_for_stage2`` instead.

    Assertions are split into two groups, both against real runtime
    artifacts (never a docstring/comment):

    1. Wiring, on the fully ASSEMBLED prompts: the section header and the
       execution_class/operational_mode metadata literals. These are stable
       because they are the actual field=value tokens the alpha/beta
       machinery reads elsewhere in the codebase, not free-form prose that
       could be benignly copy-edited.
    2. The can_file_tasks-conditional residual-clause split, checked directly
       against ``render_source_completion_section``'s own return value —
       the exact string each assembled prompt's f-string interpolates
       verbatim, so this is still the rendered content, just scoped
       precisely — using backtick-quoted tool/field NAME tokens
       (``submit_task``, ``flag_for_stage2``, ``flagged_items``: real
       identifiers used elsewhere in the codebase, not English clauses).
       Searching the full ~600-line assembled prompt for these same short
       names would NOT actually discriminate the split: each recurs there
       for unrelated reasons (e.g. Stage 2's own "Splitting Tasks" section
       also mentions submit_task, and Stage 1 documents flag_for_stage2
       extensively elsewhere), so an un-scoped token check would pass
       regardless of which branch actually rendered. Scoping to the render
       function's own output avoids that false-pass risk while still
       avoiding fragile full-English-clause pinning (prior prose pins
       'file it yourself' / 'Relay it to Stage 2' would break on a benign
       reword with no behavioral regression).
    """
    from fused_memory.reconciliation.prompts.stage1 import STAGE1_SYSTEM_PROMPT
    from fused_memory.reconciliation.prompts.stage2 import build_stage2_system_prompt
    from fused_memory.reconciliation.recon_self_model import render_source_completion_section

    stage1_prompt = STAGE1_SYSTEM_PROMPT
    stage2_prompt = build_stage2_system_prompt('dark_factory')

    for prompt in (stage1_prompt, stage2_prompt):
        assert '## Source-Completion' in prompt, f'missing section header: {prompt!r}'
        assert "execution_class='operational'" in prompt, f'missing execution_class guidance: {prompt!r}'
        assert "operational_mode='gate'" in prompt, f'missing operational_mode guidance: {prompt!r}'

    # Residual-clause split (can_file_tasks), scoped to the render function's
    # own output rather than searched for inside the surrounding assembled
    # prompt (see docstring). Tokens are backtick-quoted tool/field NAMES,
    # not English clauses, so a prose copy-edit to the surrounding sentence
    # cannot break this — only an actual change to which tool/channel each
    # stage is told to use would.
    stage2_section = render_source_completion_section(can_file_tasks=True)
    stage1_section = render_source_completion_section(can_file_tasks=False)

    assert '`submit_task`' in stage2_section, f'got {stage2_section!r}'
    assert '`flag_for_stage2`' not in stage2_section, f'got {stage2_section!r}'

    assert '`flag_for_stage2`' in stage1_section, f'got {stage1_section!r}'
    assert '`flagged_items`' in stage1_section, f'got {stage1_section!r}'
    assert '`submit_task`' not in stage1_section, f'got {stage1_section!r}'
