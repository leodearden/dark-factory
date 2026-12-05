"""Tests for merge_status Tier-3.5 git-authority resolution.

Isolated from test_server.py because:
- Real-git integration tests need subprocess/worktree fixtures incompatible
  with test_server.py's in-memory stubs.
- Isolating keeps the slower integration test grouped and avoids bloating
  the 3400-line test_server.py.

Shared patterns from the existing test suite:
- Cross-package import guard (mirrors test_server.py lines 30-54)
- call_merge_status / call_merge_request from _merge_tool_calls
- _stub_git_ops: returns SimpleNamespace with AsyncMock methods for unit tests
- Real-git fixtures (git_repo/_init_repo/orch_config/git_ops) modeled on
  test_workflow_status_on_resume.py:47-80 and test_git_ops.py
"""
from __future__ import annotations

import asyncio
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from unittest.mock import call as mock_call

import pytest
from _landing_verdicts import stub_landing_producer
from _merge_tool_calls import call_merge_request, call_merge_status
from _rebased_landing_git import (
    add_unlanded_branch,
    build_rebased_solo_landing,
    new_repo,
    reapply_tip_on_main,
)
from _rebased_landing_git import git as landing_git
from shared.merge_state import MergeReason
from shared.task_read import TaskFound, TaskReadFailed

from escalation.queue import EscalationQueue
from escalation.server import create_server

pytestmark = pytest.mark.medium

# ---------------------------------------------------------------------------
# Cross-package orchestrator imports.
# Mirrors test_server.py lines 30-54 exactly.
# ---------------------------------------------------------------------------
try:
    from orchestrator.config import (  # type: ignore[reportMissingImports]
        GitConfig,
        OrchestratorConfig,
    )
    from orchestrator.git_ops import GitOps, _run  # type: ignore[reportMissingImports]
    _ORCHESTRATOR_AVAILABLE = True
except ImportError:
    _ORCHESTRATOR_AVAILABLE = False
    GitConfig: Any = None  # type: ignore[assignment,misc]
    OrchestratorConfig: Any = None  # type: ignore[assignment,misc]
    GitOps: Any = None  # type: ignore[assignment,misc]
    _run: Any = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _stub_git_ops(**overrides) -> types.SimpleNamespace:
    """Return a SimpleNamespace stub for git_ops unit tests.

    Pass keyword args matching method names; each value must be an async
    callable (e.g. AsyncMock).  Unspecified methods default to AsyncMock()
    returning None / False so callers only specify the values they care about.

    Example::

        stub = _stub_git_ops(
            resolve_branch_sha=AsyncMock(return_value='a' * 40),
            is_ancestor=AsyncMock(return_value=True),
        )
        # stub.find_merge_marker is an AsyncMock(return_value=None) by default

    ``find_task_citation_commit`` / ``commit_effect_present_in_main`` are the
    two sub-methods ``validate_landing_evidence`` calls, which only the
    marker arm still reaches (task 4648).  They MUST be present by default:
    without them the SimpleNamespace raises AttributeError inside the
    Tier-3.5 fire-safe wrapper, which swallows it and degrades every
    marker-arm test to a misleading ``unknown`` that looks like a passing
    guard.  The live-ref arms ask ``branch_work_landed``, which a stub test
    replaces with :func:`stub_landing_producer`.  The defaults are the
    conservative pair — no citation found (so the gate rejects unless a test
    opts in) and effect present (so the FIX 1' guard is not what a test
    accidentally trips over).
    """
    stub = types.SimpleNamespace(
        resolve_branch_sha=AsyncMock(return_value=None),
        is_ancestor=AsyncMock(return_value=False),
        find_merge_marker=AsyncMock(return_value=None),
        find_task_citation_commit=AsyncMock(return_value=None),
        commit_effect_present_in_main=AsyncMock(return_value=True),
    )
    for name, fn in overrides.items():
        setattr(stub, name, fn)
    return stub


def _make_config(
    tmp_path: Path, *, commit_citation_pattern: str | None = None,
) -> OrchestratorConfig:  # type: ignore[reportInvalidTypeForm]
    """Build the standard unit-test OrchestratorConfig rooted at *tmp_path*.

    Wraps the GitConfig literal this module repeated inline.  ``None`` (the
    default) means "use the built-in DEFAULT_COMMIT_CITATION_PATTERN" and is
    NOT the opt-out; ``''`` is the documented per-project opt-out that
    disables the citation check entirely (config.py ``commit_citation_pattern``).
    """
    return OrchestratorConfig(
        project_root=tmp_path,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
            commit_citation_pattern=commit_citation_pattern,
        ),
    )


def _read_task_raising() -> AsyncMock:
    return AsyncMock(side_effect=RuntimeError('scheduler unreachable'))


def _read_task_reporting_failure() -> AsyncMock:
    return AsyncMock(
        return_value=TaskReadFailed("get_task error='boom', error_type='BackendUnavailable'"),
    )


def _stub_harness(
    git_ops, *, metadata: dict[str, Any] | None = None, faulty_read_task: AsyncMock | None = None,
) -> types.SimpleNamespace:
    """Return the standard merge_status harness stub wired to *git_ops*.

    By default the stub has NO ``scheduler`` attribute at all — which is the
    fail-soft path task 3103's
    ``escalation/src/escalation/git_authority.py::task_metadata`` helper is
    built for (metadata unavailable → skip the degeneracy check → still apply
    the citation gate), and the shape every pre-existing test in this module
    already uses.

    Pass ``metadata=`` to attach a ``.scheduler`` whose ``read_task`` resolves
    to ``TaskFound({'metadata': metadata})``, or ``faulty_read_task=`` to attach
    a scheduler fault: :func:`_read_task_reporting_failure` is the production
    shape, since the real ``Scheduler.read_task`` never raises, and
    :func:`_read_task_raising` is a duck-typed scheduler's.
    """
    harness = types.SimpleNamespace(
        _merge_worker=None,
        _terminal_retention=None,
        git_ops=git_ops,
    )
    if faulty_read_task is not None:
        harness.scheduler = types.SimpleNamespace(read_task=faulty_read_task)
    elif metadata is not None:
        harness.scheduler = types.SimpleNamespace(
            read_task=AsyncMock(return_value=TaskFound({'metadata': metadata})),
        )
    return harness


def _record_validate_landing_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> list[Any]:
    """Patch ``validate_landing_evidence`` with a DELEGATING recorder.

    Returns the list of :class:`unittest.mock.call` objects it accumulates,
    one per invocation, so a test can assert on the CALL CONTRACT.

    This is the first mocking seam in this module, which otherwise steers the
    real ``validate_landing_evidence`` entirely through ``_stub_git_ops``.
    That strategy is right for behaviour but structurally cannot observe an
    OPTIONAL keyword argument that is simply never passed — the exact
    miswiring these tests exist to catch.  A recorder that DELEGATES to the
    real function is the minimum-damage seam: the existing behavioural pins
    keep running the real decision logic, and only the call contract is
    additionally observed.

    Patch the DEFINING module, not the importer: server.py's
    ``from orchestrator.merge_lane.landing_evidence import ...`` is lazy and inside the
    function body, so the module attribute is re-resolved on every call.

    Read ``call.kwargs['delivered_checks']`` BY NAME rather than by positional
    index, so the pin survives task 4500 flipping that parameter to
    keyword-only.
    """
    from orchestrator.merge_lane.landing_evidence import (
        validate_landing_evidence as _real,
    )

    calls: list[Any] = []

    async def _recorder(*args: Any, **kwargs: Any) -> Any:
        calls.append(mock_call(*args, **kwargs))
        return await _real(*args, **kwargs)

    monkeypatch.setattr(
        'orchestrator.merge_lane.landing_evidence.validate_landing_evidence', _recorder,
    )
    return calls


# ---------------------------------------------------------------------------
# Real-git fixtures — modeled on test_workflow_status_on_resume.py:47-80
# and test_git_ops.py.  Only used by integration tests guarded with
# @pytest.mark.skipif(not _ORCHESTRATOR_AVAILABLE, ...).
# ---------------------------------------------------------------------------


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    repo.mkdir()
    asyncio.run(_init_repo(repo))
    return repo


async def _init_repo(repo: Path) -> None:
    await _run(['git', 'init', '-b', 'main'], cwd=repo)
    await _run(['git', 'config', 'user.email', 'test@test.com'], cwd=repo)
    await _run(['git', 'config', 'user.name', 'Test'], cwd=repo)
    (repo / 'README.md').write_text('# Test\n')
    await _run(['git', 'add', '-A'], cwd=repo)
    await _run(['git', 'commit', '-m', 'Initial commit'], cwd=repo)


@pytest.fixture
def orch_config(git_repo: Path) -> OrchestratorConfig:  # type: ignore[reportInvalidTypeForm]
    return OrchestratorConfig(
        project_root=git_repo,
        max_concurrent_tasks=1,
        git=GitConfig(
            main_branch='main',
            branch_prefix='task/',
            remote='origin',
            worktree_dir='.worktrees',
        ),
    )


@pytest.fixture
def git_ops(orch_config: OrchestratorConfig) -> GitOps:  # type: ignore[reportInvalidTypeForm]
    return GitOps(orch_config.git, orch_config.project_root)


@pytest.fixture
def fresh_landing_tally(monkeypatch: pytest.MonkeyPatch) -> None:
    """Charge the real ``branch_work_landed``'s verdicts to a throwaway tally.

    The patch-id arm runs the producer for real, and it charges the
    process-lifetime ``orchestrator.merge_lane.landing_evidence.LANDING_TALLY``
    on every verdict; that attribute's own comment says tests replace it.
    """
    from orchestrator.merge_lane.landing_evidence import LandingTally
    monkeypatch.setattr(
        'orchestrator.merge_lane.landing_evidence.LANDING_TALLY', LandingTally(),
    )


# ---------------------------------------------------------------------------
# Unit tests — in-memory stubs, no real git required
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(not _ORCHESTRATOR_AVAILABLE, reason='orchestrator package not installed')
class TestMergeStatusGitAuthority:
    """Unit tests for the git-authority Tier-3.5 inside merge_status."""

    # ── step-1: is_ancestor live-branch path ─────────────────────────────────

    async def test_live_branch_on_main_returns_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When tip is not None and is_ancestor(tip, 'main') → state='done'/found_on_main.

        Verifies:
        - state == 'done', kind == 'found_on_main', generation == 1
        - merge_sha == the evidence ``branch_work_landed`` anchors on (task
          4648; task 3103 retired the ``merge_sha == tip`` wart this
          assertion used to pin)
        - the (tip, 'main') ancestry call is made
        - find_merge_marker was NOT called (cheaper-common-path ordering: skip
          the find_merge_marker scan when the branch ref is still live)
        """
        tip = 'a' * 40
        main_sha = 'm' * 40  # distinct from tip so the tip != main_tip guard passes
        citation = 'c' * 40
        stub_landing_producer(monkeypatch, 'landed', evidence_sha=citation)
        rsb = AsyncMock(side_effect=lambda b: tip if b == 'task/123' else main_sha)
        ia = AsyncMock(return_value=True)
        fmm = AsyncMock(return_value=None)
        stub_git = _stub_git_ops(
            resolve_branch_sha=rsb,
            is_ancestor=ia,
            find_merge_marker=fmm,
        )
        stub_harness = _stub_harness(stub_git)
        esc_queue = EscalationQueue(tmp_path / 'esc')
        config = _make_config(tmp_path)
        # NO event_store — durable tiers miss, so Tier-3.5 must fire
        server = create_server(esc_queue, harness=stub_harness, orch_config=config)

        result = await call_merge_status(server, task_id='123')

        assert result.get('state') == 'done', f'Expected state=done, got: {result}'
        assert result.get('kind') == 'found_on_main', f'Expected kind=found_on_main, got: {result}'
        assert result.get('merge_sha') == citation, (
            f'Expected merge_sha={citation!r} (the citation commit on main), got: {result}'
        )
        assert result.get('generation') == 1, f'Expected generation=1, got: {result}'

        # Verify routing: the (tip, 'main') ancestry call is made.
        assert (tip, 'main') in [c.args for c in ia.call_args_list], (
            f'Expected an is_ancestor(tip, main) call, got: {ia.call_args_list}'
        )
        # find_merge_marker must NOT be called when tip is present
        fmm.assert_not_called()

    # ── step-3: deleted-branch find_merge_marker path (canonical 4352 shape) ──

    async def test_deleted_branch_find_merge_marker_returns_done(
        self, tmp_path: Path
    ) -> None:
        """When branch ref is gone (tip=None), find_merge_marker finds the merge commit.

        This is the canonical 4352 lost-record shape: task merged to main,
        branch+worktree deleted, retention ring/event store record lost —
        but the merge commit is findable on main via git log.

        Verifies:
        - state == 'done', kind == 'found_on_main', merge_sha == marker, generation == 1
        - find_merge_marker was called with full ref 'task/456'
        - is_ancestor is NOT called (tip is None, cheaper-common-path ordering)
        """
        marker = 'b' * 40
        rsb = AsyncMock(return_value=None)   # branch ref gone
        ia = AsyncMock(return_value=False)
        fmm = AsyncMock(return_value=marker)
        stub_git = _stub_git_ops(
            resolve_branch_sha=rsb,
            is_ancestor=ia,
            find_merge_marker=fmm,
        )
        stub_harness = _stub_harness(stub_git)
        esc_queue = EscalationQueue(tmp_path / 'esc')
        config = _make_config(tmp_path)
        server = create_server(esc_queue, harness=stub_harness, orch_config=config)

        result = await call_merge_status(server, task_id='456')

        assert result.get('state') == 'done', f'Expected state=done, got: {result}'
        assert result.get('kind') == 'found_on_main', f'Expected kind=found_on_main, got: {result}'
        assert result.get('merge_sha') == marker, f'Expected merge_sha={marker!r}, got: {result}'
        assert result.get('generation') == 1, f'Expected generation=1, got: {result}'

        # find_merge_marker called with full ref 'task/456'
        fmm.assert_called_once_with('task/456')
        # is_ancestor must NOT be called when tip is None.  This stub harness
        # has no .scheduler, so metadata resolves {} and the task-3103
        # predates-this-incarnation veto is skipped before its is_ancestor call.
        ia.assert_not_called()
        # ...but the CANDIDATE-mode effect-present gate DOES run, against the
        # marker.  Pinned explicitly so the guard is not merely incidentally
        # satisfied by _stub_git_ops's permissive default.
        stub_git.commit_effect_present_in_main.assert_awaited_once_with(marker)

    # ── step-5: fire-safety + negatives + guards ──────────────────────────────

    async def _make_server_with_git_ops(
        self, tmp_path: Path, stub_git
    ) -> Any:
        """Helper: create a server with git_ops wired, no event_store."""
        esc_queue = EscalationQueue(tmp_path / 'esc')
        stub_harness = _stub_harness(stub_git)
        config = _make_config(tmp_path)
        return create_server(esc_queue, harness=stub_harness, orch_config=config)

    async def test_fire_safe_resolve_branch_sha_raises_returns_unknown(
        self, tmp_path: Path
    ) -> None:
        """(a) fire-safe: resolve_branch_sha raising → a git probe_failed unknown, no raise."""
        rsb = AsyncMock(side_effect=RuntimeError('git exploded'))
        stub_git = _stub_git_ops(resolve_branch_sha=rsb)
        server = await self._make_server_with_git_ops(tmp_path, stub_git)

        result = await call_merge_status(server, task_id='T')

        assert result.get('state') == 'unknown', f'Expected unknown, got: {result}'
        assert result.get('reason') == MergeReason.probe_failed, f'Expected probe_failed: {result}'
        assert result.get('source') == 'git', f'Expected source=git: {result}'
        assert 'hint' in result, f'Expected hint key in unknown response: {result}'

    async def test_fire_safe_is_ancestor_raises_returns_unknown(
        self, tmp_path: Path
    ) -> None:
        """(a) fire-safe: is_ancestor raising → a git probe_failed unknown, no raise."""
        tip = 'c' * 40
        rsb = AsyncMock(side_effect=lambda b: tip if b.startswith('task/') else 'm' * 40)
        ia = AsyncMock(side_effect=RuntimeError('git subprocess died'))
        stub_git = _stub_git_ops(resolve_branch_sha=rsb, is_ancestor=ia)
        server = await self._make_server_with_git_ops(tmp_path, stub_git)

        result = await call_merge_status(server, task_id='T')

        assert result.get('state') == 'unknown', f'Expected unknown, got: {result}'
        assert result.get('reason') == MergeReason.probe_failed, f'Expected probe_failed: {result}'
        assert result.get('source') == 'git', f'Expected source=git: {result}'
        assert 'hint' in result, f'Expected hint key in unknown response: {result}'

    @pytest.mark.usefixtures('fresh_landing_tally')
    async def test_patch_id_arm_git_error_returns_unknown(self, tmp_path: Path) -> None:
        """A patch-id arm that could not look answers unknown, never a miss.

        The stub answers only the dispatch's two calls (a live tip that is
        neither main's tip nor an ancestor of it), so the real
        ``branch_work_landed`` hits a missing primitive and reports
        ``git_error``.
        """
        tip = 'a' * 40
        stub_git = types.SimpleNamespace(
            resolve_branch_sha=AsyncMock(
                side_effect=lambda b: tip if b.startswith('task/') else 'm' * 40,
            ),
            is_ancestor=AsyncMock(return_value=False),
        )
        server = await self._make_server_with_git_ops(tmp_path, stub_git)

        result = await call_merge_status(server, task_id='T')

        assert result.get('state') == 'unknown', f'got: {result}'
        assert result.get('reason') == MergeReason.probe_failed, f'got: {result}'
        assert result.get('source') == 'git', f'got: {result}'

    async def test_genuine_miss_branch_present_not_on_main_returns_no_record(
        self, tmp_path: Path
    ) -> None:
        """(b) genuine miss: tip present, is_ancestor=False, no marker → no_record.

        A branch that exists but hasn't landed on main yet must NOT
        false-positive as 'done'.
        """
        tip = 'd' * 40
        rsb = AsyncMock(return_value=tip)
        ia = AsyncMock(return_value=False)
        fmm = AsyncMock(return_value=None)
        stub_git = _stub_git_ops(resolve_branch_sha=rsb, is_ancestor=ia,
                                  find_merge_marker=fmm)
        server = await self._make_server_with_git_ops(tmp_path, stub_git)

        result = await call_merge_status(server, task_id='T-pending')

        assert result.get('state') == 'no_record', (
            f'Branch not on main must be no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'
        # find_merge_marker must NOT be called when tip is present (cheaper path)
        fmm.assert_not_called()

    async def test_guard_orch_config_absent_returns_no_record(
        self, tmp_path: Path
    ) -> None:
        """(c) guard: git_ops present but no orch_config → the git tier is skipped."""
        stub_git = _stub_git_ops(
            resolve_branch_sha=AsyncMock(return_value='e' * 40),
            is_ancestor=AsyncMock(return_value=True),
        )
        stub_harness = types.SimpleNamespace(
            _merge_worker=None,
            _terminal_retention=None,
            git_ops=stub_git,
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        # No orch_config passed — Tier-3.5 must be skipped
        server = create_server(esc_queue, harness=stub_harness)

        result = await call_merge_status(server, task_id='T-noconfig')

        assert result.get('state') == 'no_record', (
            f'No orch_config must yield no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'

    async def test_guard_git_ops_absent_returns_no_record(
        self, tmp_path: Path
    ) -> None:
        """(d) guard: harness without git_ops attr → the git tier is skipped."""
        # Harness with NO git_ops attribute at all
        stub_harness = types.SimpleNamespace(
            _merge_worker=None,
            _terminal_retention=None,
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        config = OrchestratorConfig(
            project_root=tmp_path,
            max_concurrent_tasks=1,
            git=GitConfig(main_branch='main', branch_prefix='task/', remote='origin',
                          worktree_dir='.worktrees'),
        )
        server = create_server(esc_queue, harness=stub_harness, orch_config=config)

        result = await call_merge_status(server, task_id='T-nogit')

        assert result.get('state') == 'no_record', (
            f'No git_ops must yield no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'

    # ── suggestion-1: branch-at-main-HEAD no-op guard ────────────────────────

    async def test_branch_at_main_head_returns_no_record(
        self, tmp_path: Path
    ) -> None:
        """Branch tip == main tip (no extra commits) must return no_record, not done.

        A commit is its own ancestor, so is_ancestor(tip, main) would return
        True even when the branch has no extra commits and nothing has been
        merged — a false-positive 'done'.

        The tip != main_tip guard prevents this: when the branch sits at
        exactly main's HEAD, the git tier reports no signal and the walk ends
        in no_record.  is_ancestor must NOT be called (Python short-circuit).
        """
        tip = 'f' * 40  # branch and main both at the same SHA
        rsb = AsyncMock(return_value=tip)   # returns same SHA for ALL resolve calls
        ia = AsyncMock(return_value=True)   # would satisfy is_ancestor if called
        fmm = AsyncMock(return_value=None)
        stub_git = _stub_git_ops(
            resolve_branch_sha=rsb,
            is_ancestor=ia,
            find_merge_marker=fmm,
        )
        server = await self._make_server_with_git_ops(tmp_path, stub_git)

        result = await call_merge_status(server, task_id='same-as-main')

        assert result.get('state') == 'no_record', (
            f'Branch at main HEAD must return no_record (not false-positive done): {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'
        # is_ancestor must NOT be called — tip==main_tip guard short-circuits first
        ia.assert_not_called()
        # find_merge_marker must NOT be called — tip is not None so deleted-branch
        # path is not entered
        fmm.assert_not_called()

    # ── task 3103: ancestor-arm degeneracy guard ─────────────────────────────

    async def test_degenerate_ancestor_branch_returns_no_record(
        self, tmp_path: Path
    ) -> None:
        """A branch parked at an OLD main commit must return no_record, not done.

        The live 3024/3031 shape (53 of the 64 reify census candidates): a
        warm-lane CoW seed that faulted, or a task that never committed, sits
        at a commit that IS an ancestor of main and is NOT main's tip — so
        both conjuncts of the pre-existing `tip != main_tip and is_ancestor`
        guard pass and the tier answers a confident `done` against a commit
        containing none of the task's work.

        branch_tip_sha == branch_base_sha proves zero commits were ever
        pushed, so the git tier reports no signal and the answer is no_record.
        """
        tip = 'a' * 40
        main_sha = 'm' * 40
        stub_git = _stub_git_ops(
            resolve_branch_sha=AsyncMock(
                side_effect=lambda b: tip if b == 'task/3024' else main_sha
            ),
            is_ancestor=AsyncMock(return_value=True),
        )
        # branch_base_sha == tip → the branch never advanced past creation
        stub_harness = _stub_harness(stub_git, metadata={'branch_base_sha': tip})
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue, harness=stub_harness, orch_config=_make_config(tmp_path),
        )

        result = await call_merge_status(server, task_id='3024')

        assert result.get('state') == 'no_record', (
            f'Degenerate branch must NOT resolve as done, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'
        assert 'hint' in result, f'Expected hint key in no_record response: {result}'
        # No terminal-shaped keys may leak into the epistemic answer
        assert 'merge_sha' not in result, f'merge_sha leaked into no_record: {result}'
        assert 'kind' not in result, f'kind leaked into no_record: {result}'

    async def test_degenerate_branch_with_citation_on_main_still_no_record(
        self, tmp_path: Path
    ) -> None:
        """Ordering pin: the degeneracy guard runs BEFORE the citation gate.

        The reify-5493 case that triggered the investigation: a degenerate
        branch whose task nonetheless HAS a citing commit on main (someone
        landed a `docs(5493): ...` commit directly).  A citation-first — or
        citation-only — design accepts here and still answers a wrong `done`.

        Asserting find_task_citation_commit is never called is the only
        assertion that would catch a refactor reordering the two gates.
        """
        tip = 'a' * 40
        main_sha = 'm' * 40
        citation = 'c' * 40
        ftcc = AsyncMock(return_value=citation)
        stub_git = _stub_git_ops(
            resolve_branch_sha=AsyncMock(
                side_effect=lambda b: tip if b == 'task/5493' else main_sha
            ),
            is_ancestor=AsyncMock(return_value=True),
            find_task_citation_commit=ftcc,
            commit_effect_present_in_main=AsyncMock(return_value=True),
        )
        stub_harness = _stub_harness(stub_git, metadata={'branch_base_sha': tip})
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue, harness=stub_harness, orch_config=_make_config(tmp_path),
        )

        result = await call_merge_status(server, task_id='5493')

        assert result.get('state') == 'no_record', (
            f'Degenerate branch must stay no_record even with a citation on '
            f'main, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'
        ftcc.assert_not_called()

    async def test_degenerate_guard_consults_task_metadata_by_bare_id(
        self, tmp_path: Path
    ) -> None:
        """The metadata lookup uses the BARE task id, not the branch ref.

        Entered via the already-prefixed ``branch='task/3024'`` form (the
        shape the live repro used), the bare id must be derived by stripping
        the configured prefix — re-prefixing would look up a task that does
        not exist and silently lose the guard.
        """
        tip = 'a' * 40
        main_sha = 'm' * 40
        stub_git = _stub_git_ops(
            resolve_branch_sha=AsyncMock(
                side_effect=lambda b: tip if b == 'task/3024' else main_sha
            ),
            is_ancestor=AsyncMock(return_value=True),
        )
        stub_harness = _stub_harness(stub_git, metadata={'branch_base_sha': tip})
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue, harness=stub_harness, orch_config=_make_config(tmp_path),
        )

        result = await call_merge_status(server, branch='task/3024')

        assert result.get('state') == 'no_record', (
            f'Degenerate branch via branch= form must be no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'
        stub_harness.scheduler.read_task.assert_awaited_once_with('3024')

    # ── task 3103: ancestor-arm citation gate ────────────────────────────────

    def _ancestor_arm_server(
        self,
        tmp_path: Path,
        tid: str,
        *,
        tip: str,
        metadata: dict[str, Any] | None = None,
        faulty_read_task: AsyncMock | None = None,
        commit_citation_pattern: str | None = None,
    ) -> tuple[Any, types.SimpleNamespace]:
        """Build a server whose branch is a NON-degenerate ancestor of main.

        Returns ``(server, stub_git)`` so callers can assert on the stubs.
        Past its own guards the arm asks ``branch_work_landed``, which a
        caller stubs with :func:`stub_landing_producer` (task 4648).
        """
        main_sha = 'm' * 40
        stub_git = _stub_git_ops(
            resolve_branch_sha=AsyncMock(
                side_effect=lambda b: tip if b == f'task/{tid}' else main_sha
            ),
            is_ancestor=AsyncMock(return_value=True),
        )
        stub_harness = _stub_harness(
            stub_git, metadata=metadata, faulty_read_task=faulty_read_task,
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue,
            harness=stub_harness,
            orch_config=_make_config(
                tmp_path, commit_citation_pattern=commit_citation_pattern,
            ),
        )
        return server, stub_git

    async def test_reseeded_ancestor_branch_without_citation_returns_unattributable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A re-seeded branch with nothing attributing it must be unattributable.

        The 11-of-64 class the degeneracy predicate MISSES: a warm lane
        re-seeded the branch ref to a NEWER main commit after creation, so
        ``tip != branch_base_sha`` and the branch reads as non-degenerate —
        yet it still carries zero of the task's own work.  Only the
        producer's attribution tier catches this (``no_attribution``), which
        is why neither guard ships alone.  The producer is stubbed here; that
        its patch-id-only attribution really refuses the shape is pinned in
        real git by ``test_git_authority.py::TestProbeLandingAncestorArmDecidesByBranchWorkLanded``
        (esc-4648-5).
        """
        producer = stub_landing_producer(monkeypatch, 'no_attribution')
        server, _ = self._ancestor_arm_server(
            tmp_path, '3031', tip='a' * 40,
            metadata={'branch_base_sha': 'b' * 40},   # != tip → non-degenerate
        )

        result = await call_merge_status(server, task_id='3031')

        assert result.get('state') == 'no_record', (
            f'Uncited ancestor branch must be no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.landing_unattributable, f'got: {result}'
        producer.assert_awaited_once()

    async def test_cited_ancestor_branch_returns_done_with_evidence_sha(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """TRUE POSITIVE: an attributed landing resolves done.

        merge_sha must be the commit on main the producer anchors on, not the
        branch tip — this pins the fix to the documented
        ``found_on_main_response`` wart (for a --no-ff merge the branch tip is
        a different commit from the one on main).
        """
        tip = 'a' * 40
        citation = 'c' * 40
        stub_landing_producer(monkeypatch, 'landed', evidence_sha=citation)
        server, _ = self._ancestor_arm_server(
            tmp_path, '900', tip=tip, metadata={'branch_base_sha': 'b' * 40},
        )

        result = await call_merge_status(server, task_id='900')

        assert result.get('state') == 'done', f'Expected done, got: {result}'
        assert result.get('kind') == 'found_on_main', f'Expected found_on_main: {result}'
        assert result.get('merge_sha') == citation, (
            f'merge_sha must be the citation commit on main ({citation!r}), '
            f'not the branch tip ({tip!r}); got: {result.get("merge_sha")!r}'
        )

    async def test_cited_ancestor_branch_effect_absent_still_returns_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The ancestor arm no longer reads effect survival (task 4648).

        Main's later edits to the landed paths cannot unland it: that is
        ``docs/prds/landed-not-done-recovery.md`` D1's non-decay contract,
        which ``branch_work_landed`` keeps.  The effect-present probe is
        wired to answer "absent" and must never be asked; only the
        deleted-branch marker arm still asks it
        (``test_marker_effect_absent_returns_unattributable``).  The real-git
        pin is ``test_git_authority.py``'s
        ``TestProbeLandingAncestorArmDecidesByBranchWorkLanded``.
        """
        stub_landing_producer(monkeypatch, 'landed', evidence_sha='c' * 40)
        server, stub_git = self._ancestor_arm_server(
            tmp_path, '901', tip='a' * 40, metadata={'branch_base_sha': 'b' * 40},
        )
        stub_git.commit_effect_present_in_main = AsyncMock(return_value=False)

        result = await call_merge_status(server, task_id='901')

        assert result.get('state') == 'done', f'Expected done, got: {result}'
        assert result.get('merge_sha') == 'c' * 40, f'got: {result}'
        stub_git.commit_effect_present_in_main.assert_not_awaited()

    async def test_absent_branch_base_sha_without_citation_returns_unattributable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Metadata {} fails OPEN out of degeneracy — the producer decides."""
        producer = stub_landing_producer(monkeypatch, 'no_attribution')
        server, _ = self._ancestor_arm_server(tmp_path, '902', tip='a' * 40, metadata={})

        result = await call_merge_status(server, task_id='902')

        assert result.get('state') == 'no_record', (
            f'No branch_base_sha and no citation must be no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.landing_unattributable, f'got: {result}'
        assert producer.await_args is not None
        assert producer.await_args.kwargs['metadata'] == {}

    async def test_absent_branch_base_sha_with_citation_returns_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pre-#1226 backward compat: no base sha, but a real citation → done.

        The deliberate fail-open direction — a task filed before
        branch_base_sha was recorded must not be hard-failed when its landing
        is positively attributable on main.
        """
        citation = 'c' * 40
        stub_landing_producer(monkeypatch, 'landed', evidence_sha=citation)
        server, _ = self._ancestor_arm_server(tmp_path, '903', tip='a' * 40, metadata={})

        result = await call_merge_status(server, task_id='903')

        assert result.get('state') == 'done', f'Expected done, got: {result}'
        assert result.get('merge_sha') == citation, (
            f'Expected merge_sha={citation!r}, got: {result.get("merge_sha")!r}'
        )

    async def test_citation_pattern_disabled_still_returns_done(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """commit_citation_pattern='' is the documented per-project opt-out.

        find_task_citation_commit honours '' by returning None for
        everything, and an ancestor tip has no patch-id twin to fall back on,
        so asking the producer would find every landing unattributed and turn
        Tier 3.5 into dead code for projects without citation conventions.
        The producer is skipped entirely; the degeneracy guard still applies.
        """
        tip = 'a' * 40
        producer = stub_landing_producer(monkeypatch, 'no_attribution')
        server, stub_git = self._ancestor_arm_server(
            tmp_path, '904', tip=tip,
            metadata={'branch_base_sha': 'b' * 40},
            commit_citation_pattern='',
        )

        result = await call_merge_status(server, task_id='904')

        assert result.get('state') == 'done', (
            f'Citation-disabled projects must keep pre-fix behaviour, got: {result}'
        )
        assert result.get('merge_sha') == tip, (
            f'Expected merge_sha={tip!r} (branch tip) when the citation gate is '
            f'disabled, got: {result.get("merge_sha")!r}'
        )
        stub_git.find_task_citation_commit.assert_not_called()
        producer.assert_not_awaited()

    async def test_citation_pattern_none_uses_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """None means "use the built-in default" and is NOT the opt-out."""
        producer = stub_landing_producer(monkeypatch, 'no_attribution')
        server, _ = self._ancestor_arm_server(
            tmp_path, '905', tip='a' * 40,
            metadata={'branch_base_sha': 'b' * 40},
            commit_citation_pattern=None,
        )

        await call_merge_status(server, task_id='905')

        producer.assert_awaited_once()
        assert producer.await_args is not None
        assert producer.await_args.kwargs['pattern_template'] is None

    @pytest.mark.parametrize(
        'faulty_read_task',
        [_read_task_reporting_failure, _read_task_raising],
        ids=['reports_failure', 'raises'],
    )
    @pytest.mark.parametrize(
        ('landing', 'expected_state', 'expected_reason'),
        [
            ('landed', 'done', None),
            ('no_attribution', 'no_record', MergeReason.landing_unattributable),
        ],
        ids=['cited', 'uncited'],
    )
    async def test_scheduler_fault_still_applies_citation_gate(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        landing: str,
        expected_state: str,
        expected_reason: MergeReason | None,
        faulty_read_task: Callable[[], AsyncMock],
    ) -> None:
        """A scheduler fault degrades ONE guard, never the whole probe.

        The metadata lookup's own try/except is nested inside the Tier-3.5
        fire-safe wrapper precisely so a failing read_task cannot swallow the
        producer's attribution tier along with the degeneracy check.
        """
        producer = stub_landing_producer(
            monkeypatch, landing, evidence_sha='c' * 40 if landing == 'landed' else None,
        )
        server, _ = self._ancestor_arm_server(
            tmp_path, '906', tip='a' * 40, faulty_read_task=faulty_read_task(),
        )

        result = await call_merge_status(server, task_id='906')

        assert isinstance(result, dict), 'merge_status must not raise'
        assert result.get('state') == expected_state, (
            f'Expected {expected_state} with a failing scheduler, got: {result}'
        )
        assert result.get('reason') == expected_reason, f'got: {result}'
        assert producer.await_args is not None
        assert producer.await_args.kwargs['metadata'] == {}

    # ── task 3103: marker-arm veto + CANDIDATE-mode landing evidence ─────────

    def _marker_arm_server(
        self,
        tmp_path: Path,
        *,
        marker: str,
        marker_predates_base: bool = False,
        effect_present: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[Any, types.SimpleNamespace]:
        """Build a server on the deleted-branch (tip=None) marker arm."""
        stub_git = _stub_git_ops(
            resolve_branch_sha=AsyncMock(return_value=None),   # branch ref gone
            is_ancestor=AsyncMock(return_value=marker_predates_base),
            find_merge_marker=AsyncMock(return_value=marker),
            commit_effect_present_in_main=AsyncMock(return_value=effect_present),
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue,
            harness=_stub_harness(stub_git, metadata=metadata),
            orch_config=_make_config(tmp_path),
        )
        return server, stub_git

    async def test_marker_predating_branch_base_sha_returns_no_record(
        self, tmp_path: Path
    ) -> None:
        """A marker older than this incarnation's base belongs to a PREVIOUS run.

        The branch was deleted and recreated under the same task id, so a
        merge marker on main that PREDATES the recorded branch_base_sha
        attributes a previous incarnation's merge to the current task.
        Mirrors the harness's marker-arm veto.

        The veto must short-circuit BEFORE CANDIDATE-mode validation, so the
        effect-present probe is never run.
        """
        marker = 'd' * 40
        server, stub_git = self._marker_arm_server(
            tmp_path, marker=marker, marker_predates_base=True,
            metadata={'branch_base_sha': 'b' * 40},
        )

        result = await call_merge_status(server, task_id='800')

        assert result.get('state') == 'no_record', (
            f'A marker predating branch_base_sha must be no_record, got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'
        stub_git.commit_effect_present_in_main.assert_not_called()

    async def test_marker_not_predating_base_returns_done(
        self, tmp_path: Path
    ) -> None:
        """The task-1748 / reify-4352 deleted-branch case must not regress."""
        marker = 'd' * 40
        server, _ = self._marker_arm_server(
            tmp_path, marker=marker, marker_predates_base=False,
            effect_present=True, metadata={'branch_base_sha': 'b' * 40},
        )

        result = await call_merge_status(server, task_id='801')

        assert result.get('state') == 'done', f'Expected done, got: {result}'
        assert result.get('kind') == 'found_on_main', f'Expected found_on_main: {result}'
        assert result.get('merge_sha') == marker, (
            f'Expected merge_sha={marker!r}, got: {result.get("merge_sha")!r}'
        )

    @pytest.mark.parametrize(
        'metadata',
        [{}, {'branch_base_sha': 'abc'}, {'branch_base_sha': 'A' * 40},
         {'branch_base_sha': 12345}],
        ids=['absent', 'too_short', 'uppercase', 'non_str'],
    )
    async def test_marker_with_unusable_branch_base_sha_skips_veto(
        self, tmp_path: Path, metadata: dict[str, Any]
    ) -> None:
        """An absent or malformed base fails OPEN out of the veto.

        is_valid_sha_40 sits on the LEFT of the veto's ``and`` so a bad value
        never reaches is_ancestor — the same short-circuit ordering as the
        harness.  The CANDIDATE-mode effect-present gate still applies.
        """
        marker = 'd' * 40
        server, stub_git = self._marker_arm_server(
            tmp_path, marker=marker, marker_predates_base=True,  # would veto if reached
            effect_present=True, metadata=metadata,
        )

        result = await call_merge_status(server, task_id='802')

        assert result.get('state') == 'done', (
            f'An unusable branch_base_sha must skip the veto, got: {result}'
        )
        assert result.get('merge_sha') == marker
        stub_git.is_ancestor.assert_not_called()

    async def test_marker_effect_absent_returns_unattributable(
        self, tmp_path: Path
    ) -> None:
        """FIX 1' on the marker arm: a reverted merge must not read as done.

        The task-1175 clobber — the marker's subject match establishes
        attribution, but a later commit on main may have reverted exactly the
        paths it touched.
        """
        server, _ = self._marker_arm_server(
            tmp_path, marker='d' * 40, marker_predates_base=False,
            effect_present=False, metadata={'branch_base_sha': 'b' * 40},
        )

        result = await call_merge_status(server, task_id='803')

        assert result.get('state') == 'no_record', (
            f'A marker whose effect is absent at main HEAD must be no_record, '
            f'got: {result}'
        )
        assert result.get('reason') == MergeReason.landing_unattributable, f'got: {result}'

    # ── task 4498: delivered_checks wiring at the marker arm ─────────────────
    #
    # ``validate_landing_evidence``'s ``delivered_checks`` parameter is
    # THREE-STATE and the states are not interchangeable: ``None`` is the
    # documented 'unwired' sentinel (recorded as
    # ``probe['delivered_checks_state']``), while ``[]`` means "wired, and
    # this task declares no checks".  Task 4500 is the capstone that flips
    # the parameter to required + keyword-only, and an 'unwired' state seen
    # after it lands means a site regressed to the default.  Since task 4648
    # the marker arm is this module's only ``validate_landing_evidence``
    # site: the ancestor arm decides by ``branch_work_landed``, which takes no
    # delivered checks, and the two ancestor tests below pin that it makes no
    # validator call under the same two metadata shapes.

    async def test_ancestor_arm_with_declared_checks_makes_no_validator_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Declared checks and the recorded base (task 7836) reach the producer in its metadata."""
        calls = _record_validate_landing_evidence(monkeypatch)
        producer = stub_landing_producer(monkeypatch, 'landed', evidence_sha='c' * 40)
        declared = [{'kind': 'grep', 'pattern': 'def foo', 'expect': 'present'}]
        metadata = {'branch_base_sha': 'b' * 40, 'delivered_checks': declared}
        server, _ = self._ancestor_arm_server(
            tmp_path, '4498', tip='a' * 40, metadata=metadata,
        )

        await call_merge_status(server, task_id='4498')

        assert calls == [], f'The ancestor arm must not call the validator, got: {calls}'
        assert producer.await_args is not None
        assert producer.await_args.kwargs['metadata'] == metadata

    async def test_ancestor_arm_with_unavailable_metadata_makes_no_validator_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unavailable metadata fetch fails open to ``{}`` for the producer."""
        calls = _record_validate_landing_evidence(monkeypatch)
        producer = stub_landing_producer(monkeypatch, 'landed', evidence_sha='c' * 40)
        server, _ = self._ancestor_arm_server(
            tmp_path, '4499', tip='a' * 40,
            metadata=None,   # no .scheduler at all → metadata fetch yields {}
        )

        await call_merge_status(server, task_id='4499')

        assert calls == [], f'The ancestor arm must not call the validator, got: {calls}'
        assert producer.await_args is not None
        assert producer.await_args.kwargs['metadata'] == {}

    async def test_marker_arm_forwards_declared_delivered_checks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CANDIDATE arm: a task's declared checks reach the validator."""
        calls = _record_validate_landing_evidence(monkeypatch)
        declared = [{'kind': 'grep', 'pattern': 'def bar', 'expect': 'absent'}]
        server, _ = self._marker_arm_server(
            tmp_path, marker='d' * 40, marker_predates_base=False,
            metadata={'branch_base_sha': 'b' * 40, 'delivered_checks': declared},
        )

        await call_merge_status(server, task_id='4498')

        assert len(calls) == 1, (
            f'Expected exactly one validate_landing_evidence call, got: {calls}'
        )
        assert calls[0].kwargs['delivered_checks'] == declared, (
            f"Marker arm must forward the task's declared delivered_checks, "
            f'got: {calls[0].kwargs.get("delivered_checks")!r}'
        )

    @pytest.mark.parametrize(
        ('declaration', 'forwarded'),
        [
            pytest.param(
                ['junk', {'kind': 'grep', 'pattern': 'def bar', 'expect': 'absent'}],
                [{'kind': 'grep', 'pattern': 'def bar', 'expect': 'absent'}],
                id='non-dict-entry-dropped',
            ),
            pytest.param(
                {'kind': 'grep', 'pattern': 'def bar', 'expect': 'absent'},
                [],
                id='bare-dict-value-never-iterated-by-key',
            ),
        ],
    )
    async def test_marker_arm_forwards_only_declared_check_descriptors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        declaration: Any, forwarded: list[dict[str, Any]],
    ) -> None:
        calls = _record_validate_landing_evidence(monkeypatch)
        server, _ = self._marker_arm_server(
            tmp_path, marker='d' * 40, marker_predates_base=False,
            metadata={'branch_base_sha': 'b' * 40, 'delivered_checks': declaration},
        )

        await call_merge_status(server, task_id='4498')

        assert len(calls) == 1
        assert calls[0].kwargs['delivered_checks'] == forwarded

    async def test_marker_arm_forwards_empty_list_never_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CANDIDATE arm: an unavailable metadata fetch still reads as WIRED.

        The load-bearing assertion.  With no ``.scheduler`` on the harness the
        metadata fetch fails open to ``{}``, so there is no ``delivered_checks``
        key to forward — but the site IS wired, and must therefore pass ``[]``
        rather than the ``None`` that would make it report
        ``delivered_checks_state == 'unwired'`` to task 4500.
        """
        calls = _record_validate_landing_evidence(monkeypatch)
        server, _ = self._marker_arm_server(
            tmp_path, marker='d' * 40, marker_predates_base=False,
            metadata=None,   # no .scheduler at all → metadata fetch yields {}
        )

        await call_merge_status(server, task_id='4499')

        assert len(calls) == 1, (
            f'Expected exactly one validate_landing_evidence call, got: {calls}'
        )
        forwarded = calls[0].kwargs['delivered_checks']
        assert forwarded == [], (
            f'Marker arm must forward [], got: {forwarded!r}'
        )
        assert forwarded is not None, (
            'None is the documented UNWIRED sentinel — a wired site must never '
            'send it, or task 4500 loses the signal it acts on'
        )


# ---------------------------------------------------------------------------
# Real-git integration test — the canonical 4352 lost-record shape end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.skipif(not _ORCHESTRATOR_AVAILABLE, reason='orchestrator package not installed')
class TestMergeStatusGitAuthorityIntegration:
    """End-to-end integration test using real git operations.

    Exercises the canonical 4352 shape:
        land branch to main → advance main → delete branch + worktree →
        no ring/event-store record → merge_status must return done/found_on_main.

    Real git subprocess is required to validate the find_merge_marker code
    path that the SimpleNamespace stubs cannot exercise.
    """

    async def test_4352_lost_record_returns_done_found_on_main(
        self, tmp_path: Path, git_ops: GitOps, orch_config: OrchestratorConfig  # type: ignore[reportInvalidTypeForm]
    ) -> None:
        """After merge+delete with no ring/event-store record, merge_status returns done.

        Sequence:
        1. Create worktree for task '770', commit a file.
        2. merge_to_main → advance_main (branch lands on main).
        3. cleanup_merge_worktree + cleanup_worktree (branch+worktree deleted).
        4. Build server with NO event_store, stub_harness with real git_ops.
        5. Call merge_status(task_id='770').
        6. Assert: state='done', kind='found_on_main', merge_sha==result.merge_commit,
           len(merge_sha)==40.
        """
        tid = '770'

        # --- Step 1: create worktree and commit ---
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'{tid}.py').write_text(f'{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add {tid}')

        # --- Step 2: merge to main ---
        merge_result = await git_ops.merge_to_main(wt_info.path, tid)
        assert merge_result.success, f'merge_to_main failed: {merge_result}'
        assert merge_result.merge_commit is not None
        assert merge_result.merge_worktree is not None

        adv = await git_ops.advance_main(merge_result.merge_commit)
        assert adv.result == 'advanced'

        expected_sha = merge_result.merge_commit

        # --- Step 3: delete branch + worktree (4352 shape) ---
        await git_ops.cleanup_merge_worktree(merge_result.merge_worktree)
        await git_ops.cleanup_worktree(wt_info.path, tid)

        # Verify branch is gone (confirms the find_merge_marker path will fire)
        rc, sha_out, _ = await _run(
            ['git', 'rev-parse', '--verify', f'task/{tid}'],
            cwd=git_ops.project_root,
        )
        assert rc != 0, f'Branch should be gone (non-zero rc) but rc={rc}, sha={sha_out!r}'

        # --- Step 4: server with NO event_store (ring/event-store miss) ---
        stub_harness = types.SimpleNamespace(
            _merge_worker=None,
            _terminal_retention=None,
            git_ops=git_ops,
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(esc_queue, harness=stub_harness, orch_config=orch_config)

        # --- Step 5 & 6: call merge_status and assert ---
        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'done', (
            f'Expected done/found_on_main after 4352 shape, got: {result}'
        )
        assert result.get('kind') == 'found_on_main', (
            f'Expected kind=found_on_main, got: {result}'
        )
        assert result.get('merge_sha') == expected_sha, (
            f'Expected merge_sha={expected_sha!r}, got: {result.get("merge_sha")!r}'
        )
        assert len(result['merge_sha']) == 40, (
            f'merge_sha must be a 40-char SHA, got: {result["merge_sha"]!r}'
        )

    async def test_degenerate_branch_parked_on_old_main_returns_no_record(
        self, tmp_path: Path, git_ops: GitOps, orch_config: OrchestratorConfig  # type: ignore[reportInvalidTypeForm]
    ) -> None:
        """End-to-end, no stubs: the user-observable false-positive signal.

        Reproduces the live shape behind ~71 non-terminal tasks: a branch
        created at some main commit that never received a commit, while main
        moved on.  The branch IS an ancestor of main and is NOT at main's tip
        — exactly the census preconditions — so before task 3103 merge_status
        answered done/found_on_main against a foreign commit.

        The advancing commit on main deliberately does NOT cite the task, so
        the citation gate is not what produces the no_record here; the
        degeneracy guard is.
        """
        tid = '3024'
        branch = f'task/{tid}'

        # --- Branch created at current main, zero commits pushed to it ---
        rc, base_raw, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert rc == 0
        branch_base_sha = base_raw.strip()
        rc, _, err = await _run(
            ['git', 'branch', branch, branch_base_sha], cwd=git_ops.project_root,
        )
        assert rc == 0, f'branch create failed: {err!r}'

        # --- main advances with an unrelated, non-citing commit ---
        (git_ops.project_root / 'unrelated.txt').write_text('someone else\n')
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'chore: unrelated work by another task'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'main advance failed: {err!r}'

        # --- The census preconditions the false positive rode on ---
        assert await git_ops.is_ancestor(branch, 'main'), (
            'precondition: the parked branch must be an ancestor of main'
        )
        rc, main_tip_raw, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert rc == 0
        assert main_tip_raw.strip() != branch_base_sha, (
            'precondition: branch tip must differ from main tip'
        )

        stub_harness = _stub_harness(
            git_ops, metadata={'branch_base_sha': branch_base_sha},
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue, harness=stub_harness, orch_config=orch_config,
        )

        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'no_record', (
            f'A branch parked on an old main commit must return no_record, '
            f'got: {result}'
        )
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'

    async def test_reseeded_uncited_ancestor_branch_returns_unattributable(
        self, tmp_path: Path, git_ops: GitOps, orch_config: OrchestratorConfig  # type: ignore[reportInvalidTypeForm]
    ) -> None:
        """End-to-end: a re-seeded branch the degeneracy predicate MISSES.

        A warm lane reset the branch ref FORWARD to a newer main commit after
        creation, so ``tip != branch_base_sha`` and the branch reads as
        non-degenerate — yet it still carries zero of the task's own work and
        no commit on main cites it.  ``branch_work_landed`` finds the tip
        contained (it is an ancestor of main) but nothing attributes it to
        the task, so it answers ``no_attribution``.  Only that attribution
        tier catches this class, which is why both guards ship together.
        """
        tid = '3031'
        branch = f'task/{tid}'

        rc, base_raw, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert rc == 0
        branch_base_sha = base_raw.strip()
        rc, _, err = await _run(
            ['git', 'branch', branch, branch_base_sha], cwd=git_ops.project_root,
        )
        assert rc == 0, f'branch create failed: {err!r}'

        # --- main advances with an unrelated, non-citing commit ---
        (git_ops.project_root / 'unrelated.txt').write_text('someone else\n')
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'chore: unrelated work by another task'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'main advance failed: {err!r}'
        rc, new_main_raw, _ = await _run(
            ['git', 'rev-parse', 'main'], cwd=git_ops.project_root,
        )
        assert rc == 0
        new_main = new_main_raw.strip()

        # --- warm-lane re-seed: reset the branch ref forward to newer main ---
        rc, _, err = await _run(
            ['git', 'branch', '-f', branch, new_main], cwd=git_ops.project_root,
        )
        assert rc == 0, f'branch re-seed failed: {err!r}'

        # main advances once more so tip != main_tip still holds
        (git_ops.project_root / 'unrelated2.txt').write_text('and again\n')
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'chore: more unrelated work'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'second main advance failed: {err!r}'

        # --- preconditions: non-degenerate, yet an ancestor of main ---
        assert await git_ops.resolve_branch_sha(branch) != branch_base_sha, (
            'precondition: the re-seeded tip must differ from branch_base_sha '
            '(so the degeneracy predicate misses)'
        )
        assert await git_ops.is_ancestor(branch, 'main'), (
            'precondition: the re-seeded branch must be an ancestor of main'
        )

        stub_harness = _stub_harness(
            git_ops, metadata={'branch_base_sha': branch_base_sha},
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(
            esc_queue, harness=stub_harness, orch_config=orch_config,
        )

        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'no_record', (
            f'A re-seeded, uncited ancestor branch must return no_record, '
            f'got: {result}'
        )
        assert result.get('reason') == MergeReason.landing_unattributable, f'got: {result}'

    async def test_live_branch_merge_sha_is_the_citation_commit_on_main(
        self, tmp_path: Path, git_ops: GitOps, orch_config: OrchestratorConfig  # type: ignore[reportInvalidTypeForm]
    ) -> None:
        """Live-branch path: merge_sha is the citation commit ON MAIN.

        Inverts the pre-3103 pin (``merge_sha == branch_tip``), which recorded
        the documented ``found_on_main_response`` wart: for a ``--no-ff``
        merge the branch tip is NOT a commit on main's first-parent chain, so
        provenance stamped from it pointed at the wrong commit.

        The tier now returns ``branch_work_landed``'s ``evidence_sha``, which
        its citation tier finds first.  ``merge_to_main`` writes the canonical
        ``Merge task/<id> into main`` subject, which
        ``DEFAULT_COMMIT_CITATION_PATTERN`` matches, so the evidence sha IS the
        merge commit — the honest provenance anchor the runbooks stamp.

        Sequence:
        1. Create worktree for task '771', commit a file.
        2. Capture branch tip SHA before merging.
        3. merge_to_main → advance_main.
        4. Do NOT clean up branch — keep it alive (live-branch path fires).
        5. Build server with NO event_store.
        6. Call merge_status(task_id='771').
        7. Assert: merge_sha == the merge commit on main (NOT the branch tip).
        """
        tid = '771'

        # --- Step 1: create worktree and commit ---
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'{tid}.py').write_text(f'{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add {tid}')

        # --- Step 2: capture branch tip before merge ---
        rc, branch_tip_raw, _ = await _run(
            ['git', 'rev-parse', f'task/{tid}'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'Expected rc=0 resolving branch tip, got rc={rc}'
        branch_tip = branch_tip_raw.strip()
        assert len(branch_tip) == 40, f'Expected 40-char SHA, got {branch_tip!r}'

        # --- Step 3: merge to main (--no-ff creates a distinct merge commit) ---
        merge_result = await git_ops.merge_to_main(wt_info.path, tid)
        assert merge_result.success, f'merge_to_main failed: {merge_result}'
        assert merge_result.merge_commit is not None
        # For --no-ff the merge commit is distinct from the branch tip
        assert merge_result.merge_commit != branch_tip, (
            'merge_to_main did a fast-forward — branch_tip == merge_commit; '
            'this test requires --no-ff to demonstrate the semantic distinction'
        )
        adv = await git_ops.advance_main(merge_result.merge_commit)
        assert adv.result == 'advanced'

        # --- Step 4: intentionally keep branch alive → is_ancestor path fires ---
        # (no cleanup_worktree / cleanup_merge_worktree)

        # --- Step 5: server with NO event_store ---
        stub_harness = types.SimpleNamespace(
            _merge_worker=None,
            _terminal_retention=None,
            git_ops=git_ops,
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(esc_queue, harness=stub_harness, orch_config=orch_config)

        # --- Steps 6 & 7: call merge_status and assert merge_sha == merge_commit ---
        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'done', (
            f'Expected done/found_on_main for live branch on main, got: {result}'
        )
        assert result.get('kind') == 'found_on_main', (
            f'Expected kind=found_on_main, got: {result}'
        )
        # Live-branch path returns the citation commit found on main
        assert result.get('merge_sha') == merge_result.merge_commit, (
            f'Live-branch path must return the citation commit on main. '
            f'Expected merge_sha={merge_result.merge_commit!r}, '
            f'branch_tip={branch_tip!r}, '
            f'got merge_sha={result.get("merge_sha")!r}'
        )
        # Explicitly pin the inversion: the branch tip is NOT the answer any
        # more (--no-ff creates a distinct merge commit on main, and that
        # commit is the honest provenance anchor)
        assert result['merge_sha'] != branch_tip, (
            'merge_sha must be the merge commit on main, not the branch tip'
        )

    async def test_landed_then_file_edited_on_main_returns_done(
        self, tmp_path: Path, git_ops: GitOps, orch_config: OrchestratorConfig  # type: ignore[reportInvalidTypeForm]
    ) -> None:
        """A landed-then-EDITED task reads ``done``.

        The task genuinely landed — merged with ``--no-ff``, cited on main,
        never reverted — and a LATER unrelated commit then EXTENDED a file the
        landing touched.

        History: this once answered ``unknown``, because the ancestor arm's
        effect-present guard required the touched paths to be BYTE-IDENTICAL
        between the merged parent and current main, which rejected 95.4% of
        landed merges.  Task 3116 relaxed that to line survival.  Task 4648
        then moved the arm off effect presence altogether: it is decided by
        ``branch_work_landed``, which finds the tip contained by ancestry and
        attributes it to the merge commit's citation, so no later edit to the
        landed paths can unland it.  The non-decay pin under heavier churn is
        ``test_git_authority.py``'s
        ``TestProbeLandingAncestorArmDecidesByBranchWorkLanded``.
        """
        tid = '772'

        # --- Land the task for real: commit, --no-ff merge, advance main ---
        wt_info = await git_ops.create_worktree(tid)
        assert wt_info is not None
        (wt_info.path / f'{tid}.py').write_text(f'{tid} = True\n')
        await git_ops.commit(wt_info.path, f'Add {tid}')

        merge_result = await git_ops.merge_to_main(wt_info.path, tid)
        assert merge_result.success, f'merge_to_main failed: {merge_result}'
        assert merge_result.merge_commit is not None
        adv = await git_ops.advance_main(merge_result.merge_commit)
        assert adv.result == 'advanced'

        # --- Branch stays alive → the live-branch (ancestor) arm fires ---

        # --- A LATER, unrelated commit edits the same file on main ---
        # The subject deliberately does not cite the task, so the citation
        # discovered below is still the merge commit.
        (git_ops.project_root / f'{tid}.py').write_text(
            f'{tid} = True\nLATER = "an unrelated task extended this module"\n'
        )
        await _run(['git', 'add', '-A'], cwd=git_ops.project_root)
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'chore: extend a shared module'],
            cwd=git_ops.project_root,
        )
        assert rc == 0, f'later edit failed: {err!r}'

        # --- Preconditions: this is a GENUINE landing, not a degenerate or
        # uncited branch. ---
        assert await git_ops.is_ancestor(f'task/{tid}', 'main'), (
            'precondition: the landed branch must be an ancestor of main'
        )
        citation = await git_ops.find_task_citation_commit(tid)
        assert citation == merge_result.merge_commit, (
            f'precondition: main must still cite the task via the merge '
            f'commit, got citation={citation!r}'
        )
        # The legacy effect-present probe agrees the landing survives an
        # append-only edit; the ancestor arm no longer asks it (task 4648).
        assert await git_ops.commit_effect_present_in_main(
            merge_result.merge_commit
        ), (
            'precondition: an append-only later edit must leave the branch\'s '
            'added lines surviving, so the effect reads as present'
        )

        stub_harness = types.SimpleNamespace(
            _merge_worker=None,
            _terminal_retention=None,
            git_ops=git_ops,
        )
        esc_queue = EscalationQueue(tmp_path / 'esc')
        server = create_server(esc_queue, harness=stub_harness, orch_config=orch_config)

        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'done', (
            f'A landed-then-EXTENDED task must now read as done — the survival '
            f'predicate (task 3116 part b) replaced byte-identity, got: {result}'
        )
        assert result.get('kind') == 'found_on_main', (
            f'Expected kind=found_on_main, got: {result}'
        )
        assert result.get('merge_sha') == merge_result.merge_commit, (
            f'Expected merge_sha={merge_result.merge_commit!r}, got: {result}'
        )

    @pytest.mark.usefixtures('fresh_landing_tally')
    async def test_rebased_solo_landing_with_retained_ref_returns_done(
        self, tmp_path: Path,
    ) -> None:
        """The worker-rebased solo landing answers ``done`` with no record anywhere.

        ``GitOps.advance_main``'s rebased path rewrites every branch commit
        onto main, writes no merge marker and retains ``task/<id>`` at its
        pre-rebase tip, so neither the ancestor arm nor the marker arm can
        see it.  The patch-id arm answers on every poll key that names the
        branch, and its merge_sha is the rebased citing commit on main.
        """
        tid = '6978'
        branch = f'task/{tid}'
        landing = build_rebased_solo_landing(tmp_path / 'repo', tid, cited=True)
        repo = landing.repo

        rc, _, _ = await _run(['git', 'merge-base', '--is-ancestor', branch, 'main'], cwd=repo)
        assert rc == 1, 'precondition: the retained tip is not an ancestor of main'
        assert landing_git(
            repo, 'log', 'main', '--fixed-strings', f'--grep=Merge {branch} into main',
            '--format=%H',
        ) == '', 'precondition: a rebased fast-forward writes no merge marker'
        assert landing_git(repo, 'rev-parse', '--verify', branch) == landing.branch_tip, (
            'precondition: the ref is retained at its pre-rebase tip'
        )

        config = _make_config(repo)
        server = create_server(
            EscalationQueue(tmp_path / 'esc'),
            harness=_stub_harness(GitOps(config.git, repo)), orch_config=config,
        )

        for poll in ({'task_id': tid}, {'branch': tid}, {'branch': branch}):
            result = await call_merge_status(server, **poll)

            assert result.get('state') == 'done', f'{poll}: {result}'
            assert result.get('kind') == 'found_on_main', f'{poll}: {result}'
            assert result.get('source') == 'git', f'{poll}: {result}'
            assert result.get('merge_sha') == landing.citing_sha, f'{poll}: {result}'
            rc, _, _ = await _run(
                ['git', 'merge-base', '--is-ancestor', result['merge_sha'], 'main'], cwd=repo,
            )
            assert rc == 0, f'{poll}: merge_sha must be a commit on main'

    @pytest.mark.usefixtures('fresh_landing_tally')
    async def test_live_unlanded_branch_is_not_done(self, tmp_path: Path) -> None:
        """A non-ancestor live branch whose work is absent stays a plain miss.

        Never ``done``, and never ``unknown`` either: the patch-id arm's
        ``not_landed`` is a clean negative, not a probe that could not look.
        """
        tid = '6979'
        repo = tmp_path / 'repo'
        new_repo(repo)
        add_unlanded_branch(repo, tid)
        config = _make_config(repo)
        server = create_server(
            EscalationQueue(tmp_path / 'esc'),
            harness=_stub_harness(GitOps(config.git, repo)), orch_config=config,
        )

        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'no_record', f'got: {result}'
        assert result.get('reason') == MergeReason.never_submitted, f'got: {result}'

    @pytest.mark.usefixtures('fresh_landing_tally')
    async def test_contained_but_unattributable_rebased_landing_answers_landing_unattributable(
        self, tmp_path: Path,
    ) -> None:
        """Every branch commit is on main but no single sha carries the tip's patch.

        The tip was reverted and re-applied on main, so two commits share its
        patch-id and subject.  git proved the landing; only attribution
        failed, which is ``landing_unattributable`` (do not resubmit), never
        ``never_submitted``.
        """
        tid = '6980'
        landing = build_rebased_solo_landing(tmp_path / 'repo', tid, cited=False)
        reapply_tip_on_main(landing)
        config = _make_config(landing.repo)
        server = create_server(
            EscalationQueue(tmp_path / 'esc'),
            harness=_stub_harness(GitOps(config.git, landing.repo)), orch_config=config,
        )

        result = await call_merge_status(server, task_id=tid)

        assert result.get('state') == 'no_record', f'got: {result}'
        assert result.get('reason') == MergeReason.landing_unattributable, f'got: {result}'


# ---------------------------------------------------------------------------
# merge_request's use of the extracted tier (task 4887 / PRD label ζ)
#
# This module contained ZERO references to ``merge_request`` before this
# class, which is the narrow sense in which ζ calls its degenerate-branch
# fast path "uncovered".  At REPO level that is false — ``test_server_
# chokepoint.py::TestMergeRequestDegenerateBranchFastPath`` is a 10-test
# class covering the guard behaviourally, and those cases are the real
# behaviour pin for this site.  So nothing here re-asserts behaviour they
# already prove; what genuinely had no coverage is the SEAM the extraction
# creates, and that is all this class pins.
# ---------------------------------------------------------------------------


async def _run_merge_request_fast_path(
    tmp_path: Path,
    *,
    tip: str = 'a' * 40,
    task_id: str = '591',
    branch: str = '591',
    metadata: dict[str, Any] | None = None,
    scheduler_raises: bool = False,
) -> dict[str, Any]:
    """Drive merge_request's submit-time fast path once, ancestor arm.

    Adapted from ``test_server_chokepoint.py::_run_fast_path_probe`` (which
    threads far more knobs than this seam needs) down to the wiring these two
    tests actually exercise.  ``is_ancestor`` always answers True, so the
    ancestor arm hits and the tool returns ``already_merged`` before any
    worker or queue interaction — which is why no fake worker is needed here.
    """
    from orchestrator.merge_lane.worker import (
        InFlightMergeRegistry,
    )

    git_ops = types.SimpleNamespace(
        resolve_branch_sha=AsyncMock(return_value=tip),
        is_ancestor=AsyncMock(return_value=True),
        find_inflight_merge_worktree=AsyncMock(return_value=None),
    )
    harness = types.SimpleNamespace(git_ops=git_ops)
    harness.scheduler = types.SimpleNamespace(
        read_task=(
            AsyncMock(side_effect=RuntimeError('scheduler unreachable'))
            if scheduler_raises
            else AsyncMock(return_value=TaskFound({'metadata': metadata or {}}))
        ),
    )

    server = create_server(
        EscalationQueue(tmp_path / 'esc'),
        merge_queue=asyncio.Queue(),
        orch_config=_make_config(tmp_path),
        harness=harness,
        merge_inflight_registry=InFlightMergeRegistry(),
    )
    return await call_merge_request(
        server,
        task_id=task_id, branch=branch,
        worktree=str(tmp_path / 'wt'), description='', wait_secs=5,
    )


@pytest.mark.asyncio
@pytest.mark.skipif(not _ORCHESTRATOR_AVAILABLE, reason='orchestrator package not installed')
class TestMergeRequestUsesTheExtractedTier:
    """merge_request reaches task metadata through the EXTRACTED seam."""

    async def test_probes_with_the_merge_request_site_and_a_branch_derived_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two wiring facts one call proves, neither of them behavioural.

        ``site='merge_request'`` — task 3103 review #3: a submit-path
        scheduler fault logged as a ``merge_status`` failure is invisible to
        an operator grepping for a submit-path degradation.

        The id comes from ``full_branch.removeprefix(branch_prefix)``, NOT
        from the independently-supplied ``task_id`` parameter (review #6).
        merge_request takes the two as separate parameters; keying the
        metadata off one and the tip off the other would compare task X's
        recorded ``branch_base_sha`` against task Y's branch tip, silently
        disabling the guard on every mismatched submission.  Passing
        DIFFERING values is what makes the distinction observable at all.
        """
        import escalation.git_authority as git_authority
        real = git_authority.task_metadata
        calls: list[Any] = []

        async def _recorder(*args: Any, **kwargs: Any) -> Any:
            calls.append(mock_call(*args, **kwargs))
            return await real(*args, **kwargs)

        monkeypatch.setattr(git_authority, 'task_metadata', _recorder)

        await _run_merge_request_fast_path(
            tmp_path, task_id='591', branch='777',
            metadata={'branch_base_sha': 'b' * 40},
        )

        assert len(calls) == 1, f'Expected exactly one probe, got: {calls}'
        assert calls[0].kwargs['site'] == 'merge_request', (
            f'got site={calls[0].kwargs.get("site")!r}'
        )
        assert '777' in calls[0].args, (
            f'The id must be derived from the BRANCH (777), not from the '
            f'task_id parameter (591); got args={calls[0].args!r}'
        )
        assert '591' not in calls[0].args, (
            f'The caller-supplied task_id must not key the lookup; '
            f'got args={calls[0].args!r}'
        )

    async def test_fails_open_when_the_fetch_reports_unavailable(
        self, tmp_path: Path
    ) -> None:
        """Behaviour-preservation: merge_request reads ``.metadata`` and
        IGNORES the new ``unavailable`` flag, exactly as today.

        With a scheduler whose ``read_task`` raises, the extracted probe
        reports ``unavailable=True`` — and the fast path must still answer
        its legacy ``already_merged`` rather than raising or declining.  A
        metadata fault must degrade a single guard, not the whole submission.
        Surfacing the flag here is task 4651's, not this task's.
        """
        result = await _run_merge_request_fast_path(
            tmp_path, scheduler_raises=True,
        )

        assert result.get('status') == 'already_merged', (
            f'A scheduler fault must not change the fast path, got: {result}'
        )
