"""Real-git end-to-end tests for the already-landed dispatch gate's shared
landing-evidence helper (task 2678).

Every other test covering ``validate_landing_evidence`` and its five call
sites (``test_landing_evidence.py``, ``test_harness_already_landed_gate_wiring.py``,
``test_reconcile_stranded.py``, ``test_merge_queue_coalesce.py``) drives them
with a ``MagicMock`` ``git_ops`` whose sub-methods are individually stubbed.
This file is the ONE user-observable, real-git boundary check: a genuine
temporary git repository, a REAL ``GitOps`` rooted at it (only
``McpLifecycle`` / ``Scheduler`` / ``BriefingAssembler`` are patched out —
mirrors every other file's ``_build_harness`` helper, which never patches
``GitOps``), and ``Harness._already_landed_dispatch_gate`` driven directly.

Covers the PRD boundary-test sketch (``plans/found-on-main-provenance-integrity-prd.md``)
scenarios #5 and #6, plus a control:

  #5  A no-ff merge marker survives as an ancestor of main forever, but a
      LATER commit on main reverts exactly the deliverable it introduced.
      The branch ref is already deleted (post-merge cleanup), so only the
      merge-marker arm can attribute this landing, and it judges the marker
      by ``validate_attributed_landing``'s patch-id commit check (task
      12742): the marker's own change is non-empty and in main's history, so
      the task is stamped done.  That is D1's accepted revert-blind residual
      (``docs/prds/landed-not-done-recovery.effect-present-caller-enumeration.md``
      §5); an EMPTY marker (the task-1175 shape) is what the check refuses.
  ctrl Same shape but the deliverable is NOT reverted — the gate marks the
      task done anchored on the marker sha, and no escalation is filed.
  #6  A branch's changed files coincidentally match main's independent
      content, but no commit on main cites the task and none is the tip's
      patch-id twin.  The live tip is not an ancestor of main, so the gate's
      off-main-tip arm asks ``branch_work_landed`` (task 4648): the branch's
      own commit is not patch-id contained in main, so it is ``not_landed``.
      The deleted ``citation or get_main_sha()`` fallback must not resurface:
      no fabricated anchor, no ``mark_done``, and no escalation, since
      nothing of the branch is on main to attribute.
  twin #6's narrowing (esc-4862-1): when main's independent commit IS the
      tip's patch-id twin, that real commit carries the branch's diff, so
      the gate marks done anchored on it — never on main HEAD.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _git_fixtures import seed_repo

from orchestrator.git_ops import _run
from orchestrator.harness import Harness
from orchestrator.merge_lane.landing_evidence import (
    LandingMethod,
    LandingReason,
    branch_work_landed,
    validate_landing_evidence,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.medium]


# ---------------------------------------------------------------------------
# Real git repo fixture (mirrors test_git_ops.py::git_repo, via _git_fixtures.seed_repo).
# ---------------------------------------------------------------------------

@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Create a temporary git repository with an initial commit on main."""
    return seed_repo(tmp_path / 'repo')


# ---------------------------------------------------------------------------
# Harness construction — real GitOps, stub scheduler + escalation queue.
# ---------------------------------------------------------------------------

def _build_harness(mock_orch_config) -> Harness:
    """Construct a Harness with heavy constructors patched out.

    Mirrors test_harness_already_landed_gate_wiring.py's ``_build_harness``
    exactly — only ``McpLifecycle`` / ``Scheduler`` / ``BriefingAssembler``
    are patched, so ``Harness.__init__`` still builds a genuine
    ``GitOps(config.git, config.project_root, ...)``.  Callers point
    ``mock_orch_config.project_root`` at a real git repo BEFORE calling this
    so every git_ops call (``resolve_branch_sha``, ``is_ancestor``,
    ``find_merge_marker``, ``net_diff_is_empty``, ``is_ancestor_checked``,
    ``find_task_citation_commit``, and the patch-id reads behind
    ``branch_work_landed``) runs a real git subprocess against genuine
    repository state instead of a mock.
    """
    mock_orch_config.max_concurrent_tasks = 2
    mock_orch_config.fused_memory.project_id = 'test'

    with patch('orchestrator.harness.McpLifecycle'), \
         patch('orchestrator.harness.Scheduler'), \
         patch('orchestrator.harness.BriefingAssembler'):
        return Harness(mock_orch_config)


def _wire_gate_harness(mock_orch_config, repo: Path, *, task_id: str) -> Harness:
    """Build a Harness with real GitOps rooted at *repo*, a stub scheduler
    recording ``mark_done``, and a recording (MagicMock) escalation queue —
    ready to drive ``_already_landed_dispatch_gate`` end-to-end.

    ``metadata`` carries no ``branch_base_sha`` — the marker-path stale
    check (``_is_valid_sha_40`` guard) is a no-op without one, which is
    correct here: these scenarios are all a FIRST incarnation's landing,
    never a re-created branch under the same task id.
    """
    mock_orch_config.project_root = repo
    h = _build_harness(mock_orch_config)
    h.scheduler.get_task = AsyncMock(
        return_value={'id': task_id, 'metadata': {}},
    )
    h.scheduler.mark_done = AsyncMock()
    h._escalation_queue = MagicMock()
    h._escalation_queue.has_open_l1 = MagicMock(return_value=False)
    # Explicit (task 3534): the gate's veto reads the ANY-LEVEL pending rows,
    # so "no open escalations" must be stated, not inherited from
    # MagicMock.__iter__'s empty default.
    h._escalation_queue.get_by_task = MagicMock(return_value=[])
    h._escalation_queue.make_id = MagicMock(return_value=f'esc-{task_id}-1')
    # Explicit for the same reason (task 4499): the filer's auto-dismiss guard
    # reads a TERMINAL record on this citation, so "nothing was previously
    # adjudicated" must be stated, not inherited from MagicMock's truthy
    # auto-child — which would silently suppress every filing below.
    h._escalation_queue.find_terminal_by_citation = MagicMock(return_value=None)
    return h


async def _drive_gate(h: Harness, task_id: str) -> tuple[bool, MagicMock]:
    """Run the already-landed gate once for *task_id*; return its result and
    the escalation queue's ``submit`` recorder."""
    result = await h._already_landed_dispatch_gate(task_id)
    return result, cast(MagicMock, h._escalation_queue).submit


# ---------------------------------------------------------------------------
# Real-git scenario builders.
# ---------------------------------------------------------------------------

async def _land_via_merge_marker(
    repo: Path, task_id: str, *, revert_deliverable: bool,
) -> str:
    """Build the task-1175 merge-marker shape: ``task/{task_id}`` is merged
    ``--no-ff`` into main, then its branch ref is deleted (as
    ``cleanup_worktree`` would after ``advance_main`` but before
    ``set_task_status('done')`` lands) — so only the merge marker, not a
    live branch ref, can attribute this landing.

    When *revert_deliverable* is True, a LATER commit on main removes the
    deliverable the merge introduced (PRD boundary-test #5, the task-1175
    reverted-merge shape): the merge commit remains an ancestor of main
    forever, but its own second-parent content is no longer present at
    HEAD.  When False, the deliverable is left intact (the control case).

    Returns the merge marker's commit sha.
    """
    branch = f'task/{task_id}'
    rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=repo)
    assert rc == 0, f'checkout {branch} failed: {err}'
    (repo / 'deliverable.py').write_text('deliverable\n')
    rc, _, err = await _run(['git', 'add', 'deliverable.py'], cwd=repo)
    assert rc == 0, f'git add failed: {err}'
    rc, _, err = await _run(
        ['git', 'commit', '-m', f'impl({task_id}): add deliverable'], cwd=repo,
    )
    assert rc == 0, f'deliverable commit failed: {err}'

    rc, _, err = await _run(['git', 'checkout', 'main'], cwd=repo)
    assert rc == 0, f'checkout main failed: {err}'
    rc, _, err = await _run(
        ['git', 'merge', '--no-ff', branch, '-m', f'Merge {branch} into main'],
        cwd=repo,
    )
    assert rc == 0, f'merge failed: {err}'
    rc, marker_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    assert rc == 0, f'rev-parse failed: {err}'
    marker_sha = marker_sha.strip()

    rc, _, err = await _run(['git', 'branch', '-D', branch], cwd=repo)
    assert rc == 0, f'branch -D failed: {err}'

    if revert_deliverable:
        (repo / 'deliverable.py').unlink()
        rc, _, err = await _run(['git', 'add', '-A'], cwd=repo)
        assert rc == 0, f'git add -A failed: {err}'
        rc, _, err = await _run(
            ['git', 'commit', '-m', 'revert deliverable'], cwd=repo,
        )
        assert rc == 0, f'revert commit failed: {err}'

    return marker_sha


async def _land_content_equivalent_without_citation(
    repo: Path, task_id: str, *, main_commit_is_twin: bool,
) -> str:
    """Build a branch whose changed file coincidentally matches main's own
    INDEPENDENT content (the content-equivalence fallback), with NO commit
    anywhere citing *task_id*.  The branch is left live (not merged, not
    deleted) so the ancestry and marker paths both fall through to the
    content-equivalence fallback.

    Main's independent commit adds the same ``shared.txt``.  When
    *main_commit_is_twin* is False it also adds ``main_only.txt``, so its
    diff differs from the branch tip's and main holds no
    ``git patch-id --stable`` twin of the tip — PRD boundary-test #6 as
    narrowed by esc-4862-1.  When True its diff equals the tip's, so it IS
    the tip's twin.  A later unrelated main commit keeps that commit
    distinct from main HEAD.

    Returns main's independent commit sha.
    """
    branch = f'task/{task_id}'
    rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=repo)
    assert rc == 0, f'checkout {branch} failed: {err}'
    (repo / 'shared.txt').write_text('coincidental content\n')
    await _commit_all(repo, 'wip: add shared.txt on branch')

    rc, _, err = await _run(['git', 'checkout', 'main'], cwd=repo)
    assert rc == 0, f'checkout main failed: {err}'
    (repo / 'shared.txt').write_text('coincidental content\n')
    if not main_commit_is_twin:
        (repo / 'main_only.txt').write_text('only main adds this\n')
    independent = await _commit_all(repo, 'chore: unrelated shared.txt on main')
    (repo / 'NOTES.md').write_text('a later unrelated note\n')
    await _commit_all(repo, 'docs: a later unrelated note on main')
    return independent


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAlreadyLandedGateRealGitBoundaries:
    """Real-git end-to-end coverage for PRD boundary-tests #5 and #6."""

    async def test_reverted_merge_marker_is_stamped_done_revert_blind(
        self, mock_orch_config, git_repo,
    ) -> None:
        """PRD boundary-test #5, end-to-end: a merge marker on main whose
        branch content a later main commit reverted.  The marker's own
        change is non-empty and in main's history, so the patch-id commit
        check accepts and the task is stamped done on the marker sha with no
        escalation — D1's accepted revert-blind residual (task 12742).
        """
        task_id = '1175'
        marker_sha = await _land_via_merge_marker(
            git_repo, task_id, revert_deliverable=True,
        )
        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        mark_done = AsyncMock()
        h.scheduler.mark_done = mark_done

        result, submit = await _drive_gate(h, task_id)

        assert result is True
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        assert mark_done.await_args.kwargs['sha'] == marker_sha
        submit.assert_not_called()

    async def test_intact_merge_marker_marks_done_no_escalation(
        self, mock_orch_config, git_repo,
    ) -> None:
        """Control for boundary-test #5: the deliverable is NOT reverted,
        so the real ``commit_effect_present_in_main`` check accepts — the
        gate marks the task done anchored on the marker sha, with no
        escalation filed.
        """
        task_id = '1176'
        marker_sha = await _land_via_merge_marker(
            git_repo, task_id, revert_deliverable=False,
        )
        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)

        result = await h._already_landed_dispatch_gate(task_id)

        assert result is True
        cast(AsyncMock, h.scheduler.mark_done).assert_awaited_once()
        call = cast(AsyncMock, h.scheduler.mark_done).await_args
        assert call is not None
        assert call.args[0] == task_id
        assert call.kwargs['kind'] == 'found_on_main'
        assert call.kwargs['sha'] == marker_sha
        cast(MagicMock, h._escalation_queue).submit.assert_not_called()

    async def test_content_equivalent_no_citation_is_not_landed_no_mark_done(
        self, mock_orch_config, git_repo,
    ) -> None:
        """PRD boundary-test #6, end-to-end, as narrowed by esc-4862-1:
        branch content coincidentally matches main, but no commit on main
        cites the task AND main holds no patch-id twin of the branch tip.

        What the gate's producer decides, measured on this fixture: the
        branch's own commit has no patch-id equivalent in main, so
        ``branch_work_landed`` answers ``not_landed``.  The gate must not
        fabricate an anchor from main HEAD (the deleted ``or
        get_main_sha()`` fallback), must not stamp done, and files no
        escalation: there is no landed work to attribute.  The legacy
        DISCOVERY producer's own answer on the same fixture is still
        ``no_citation`` with the declined fallback ``unanchored``.
        """
        task_id = '77'
        branch = f'task/{task_id}'
        await _land_content_equivalent_without_citation(
            git_repo, task_id, main_commit_is_twin=False,
        )
        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        tip = await h.git_ops.resolve_branch_sha(branch)

        decided = await branch_work_landed(
            h.git_ops, task_id, branch, branch_tip_sha=tip, pattern_template=None,
        )
        assert decided.reason is LandingReason.not_landed
        legacy = await validate_landing_evidence(
            h.git_ops, task_id, branch, branch_tip_sha=tip,
        )
        assert legacy.reason == 'no_citation'
        assert legacy.probe['content_fallback'] == 'unanchored'

        result, submit = await _drive_gate(h, task_id)

        assert result is False
        cast(AsyncMock, h.scheduler.mark_done).assert_not_awaited()
        submit.assert_not_called()

    async def test_content_equivalent_patch_id_twin_marks_done_on_the_twin(
        self, mock_orch_config, git_repo,
    ) -> None:
        """The accepting side of #6's narrowing (esc-4862-1): the same
        uncited, content-equivalent branch, but main's independent commit IS
        the tip's ``git patch-id --stable`` twin — a real main commit
        carrying the branch's diff, not a fabricated anchor.  The gate's
        producer, ``branch_work_landed``, finds the branch's commit
        contained and attributes it to that twin (DISCOVERY's own fallback
        would attribute the same commit as ``content_equivalence``), and the
        gate marks the task done anchored on that twin, never on main HEAD
        or the branch tip, with no escalation.
        """
        task_id = '78'
        branch = f'task/{task_id}'
        twin = await _land_content_equivalent_without_citation(
            git_repo, task_id, main_commit_is_twin=True,
        )
        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        mark_done = AsyncMock()
        h.scheduler.mark_done = mark_done
        tip = await h.git_ops.resolve_branch_sha(branch)
        assert twin not in (tip, await h.git_ops.get_main_sha())

        verdict = await validate_landing_evidence(
            h.git_ops, task_id, branch, branch_tip_sha=tip,
        )
        assert verdict.method is LandingMethod.content_equivalence
        assert verdict.evidence_sha == twin
        decided = await branch_work_landed(
            h.git_ops, task_id, branch, branch_tip_sha=tip, pattern_template=None,
        )
        assert decided.method is LandingMethod.patch_id
        assert decided.evidence_sha == twin

        result, submit = await _drive_gate(h, task_id)

        assert result is True
        mark_done.assert_awaited_once()
        call = mark_done.await_args
        assert call is not None
        assert call.kwargs['kind'] == 'found_on_main'
        assert call.kwargs['sha'] == twin
        submit.assert_not_called()


async def _commit_all(repo: Path, message: str) -> str:
    """Stage everything (including deletions) and commit, returning the sha."""
    rc, _, err = await _run(['git', 'add', '-A'], cwd=repo)
    assert rc == 0, f'git add -A failed: {err}'
    rc, _, err = await _run(['git', 'commit', '-m', message], cwd=repo)
    assert rc == 0, f'commit {message!r} failed: {err}'
    rc, sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    assert rc == 0, f'rev-parse failed: {err}'
    return sha.strip()


def _lines(prefix: str, count: int) -> str:
    """*count* unique, non-blank lines.

    Uniqueness is load-bearing: survival is measured by line-SET membership,
    so a duplicated or short-common line can be "present" at main by pure
    coincidence and a fixture that tripped over it would measure the
    coincidence instead of the deliverable.
    """
    return ''.join(f'{prefix}_{i:05d} = {i}\n' for i in range(count))


async def _land_branch_marker(
    repo: Path, task_id: str, mutate, main_edit=None, branch_followup=None,
) -> str:
    """Land ``task/{task_id}`` via a ``Merge task/N into main`` no-ff marker.

    *mutate* is called with *repo* on the branch and may write OR delete files
    (staging is ``git add -A``, so a deletion is a first-class deliverable —
    that is the vacuous shape task 3116 b3 exists for).  The branch ref is
    deleted after the merge, exactly as ``cleanup_worktree`` does before
    ``set_task_status('done')`` lands, so only the marker can attribute the
    landing.  Returns the marker sha.

    *branch_followup*, when given, is a second branch commit made the same
    way after *mutate*'s.

    *main_edit*, when given, is called with *repo* back on main AFTER the
    branch commit and BEFORE the merge, and its result is committed on main.
    ORDER IS THE WHOLE POINT: the branch must fork BEFORE that edit, so
    ``merge-base(parent1, parent2)`` precedes it and the ``--no-ff`` merge
    genuinely auto-integrates two independent edits.  Making the edit first
    and forking afterwards produces a fixture where main HEAD's tree for the
    touched paths is byte-identical to parent2's — no divergence at all — so
    even the retired byte-identity predicate would accept it and the test
    would discriminate nothing.
    """
    branch = f'task/{task_id}'
    rc, _, err = await _run(['git', 'checkout', '-b', branch], cwd=repo)
    assert rc == 0, f'checkout {branch} failed: {err}'
    mutate(repo)
    await _commit_all(repo, f'impl({task_id}): branch work')
    if branch_followup is not None:
        branch_followup(repo)
        await _commit_all(repo, f'impl({task_id}): branch follow-up')
    rc, _, err = await _run(['git', 'checkout', 'main'], cwd=repo)
    assert rc == 0, f'checkout main failed: {err}'
    if main_edit is not None:
        main_edit(repo)
        await _commit_all(repo, "chore: an unrelated task's edit to a hot file")
    rc, _, err = await _run(
        ['git', 'merge', '--no-ff', branch, '-m', f'Merge {branch} into main'],
        cwd=repo,
    )
    assert rc == 0, f'merge failed: {err}'
    rc, marker_sha, err = await _run(['git', 'rev-parse', 'HEAD'], cwd=repo)
    assert rc == 0, f'rev-parse failed: {err}'
    rc, _, err = await _run(['git', 'branch', '-D', branch], cwd=repo)
    assert rc == 0, f'branch -D failed: {err}'
    return marker_sha.strip()


class TestAlreadyLandedGateSurvivalSemantics:
    """End-to-end: later main edits never unland a merge marker (tasks 3116, 12742).

    Every scenario here is a CLEAN LANDING that the pre-3116 byte-identity
    check rejected.  The cost of each rejection was not a cheap re-check: the
    task was left pending, DISPATCHED to an agent on the next tick for a full
    plan/verify/review cycle, and a spurious ``task_failure`` escalation was
    filed — and because byte-identity, once broken, is never restored, the
    condition is ABSORBING, so it repeated every tick.  Three live tasks
    (3653, 3640, 3717) burned days and ~5.80 USD this way.  Since task 12742
    the marker is judged by the patch-id commit check, which asks only
    whether its own change is non-empty and in main's history, so no later
    main edit, a revert included, refuses it; an empty marker still is.

    These drive the REAL gate over REAL git state, which is the only place the
    whole chain — marker discovery, the patch-id commit check, escalation
    filing — is exercised together.
    """

    async def test_cotouched_hot_file_no_longer_reads_as_a_revert(
        self, mock_orch_config, git_repo,
    ) -> None:
        """(a) THE INSTANCE-2 SHAPE: the branch touches its own deliverable
        AND a shared hot file that main independently edited at a distant,
        non-conflicting line before the merge.

        This landing is CLEAN — the deliverable is present at main and so is
        every line the branch added to the shared file.  Byte-identity said
        otherwise purely because main carries an unrelated neighbour's edit to
        a co-touched file, and that false positive is what cost a full
        spurious dispatch.  The gate must accept: mark_done awaited, no
        escalation.

        The fixture ORDER is what makes this shape real, and is asserted
        below rather than assumed.  The branch forks from the seeded manifest
        FIRST and APPENDS its entry to the file as read from disk; only then
        does the neighbour prepend its line on main.  So the fork point
        precedes the neighbour commit, ``git merge --no-ff`` auto-integrates
        two genuinely independent edits, and main HEAD carries BOTH — while
        parent2's pre-merge blob carries only the branch's.
        ``test_git_ops.py``'s ``test_merge_names_only_the_co_touched_hot_file``
        pins the survival primitive on the same shape.
        """
        task_id = '3640'
        (git_repo / 'shared.manifest').write_text(_lines('shared', 40))
        await _commit_all(git_repo, 'seed the shared hot file')

        def _branch_work(repo: Path) -> None:
            (repo / 'deliverable.py').write_text(_lines('deliv', 12))
            manifest = repo / 'shared.manifest'
            manifest.write_text(manifest.read_text() + _lines('branch_entry', 3))

        def _neighbour_edit(repo: Path) -> None:
            manifest = repo / 'shared.manifest'
            manifest.write_text(_lines('neighbour', 1) + manifest.read_text())

        marker_sha = await _land_branch_marker(
            git_repo, task_id, _branch_work, main_edit=_neighbour_edit,
        )

        merged_manifest = (git_repo / 'shared.manifest').read_text()
        assert 'neighbour_00000' in merged_manifest, (
            "main HEAD must carry the neighbour's independent edit"
        )
        assert 'branch_entry_00000' in merged_manifest, (
            "main HEAD must carry the branch's own added lines"
        )

        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)

        result = await h._already_landed_dispatch_gate(task_id)

        assert result is True, 'a clean landing beside a co-touched hot file'
        cast(AsyncMock, h.scheduler.mark_done).assert_awaited_once()
        call = cast(AsyncMock, h.scheduler.mark_done).await_args
        assert call is not None
        assert call.kwargs['sha'] == marker_sha
        cast(MagicMock, h._escalation_queue).submit.assert_not_called()

    async def test_later_additive_evolution_no_longer_reads_as_a_revert(
        self, mock_orch_config, git_repo,
    ) -> None:
        """(b) THE TASK-3653 SHAPE: the merge lands, then main ADDS further
        lines to the same file without disturbing any the branch added.

        Byte-identity is broken; survival is total.  This is the exact live
        shape that re-dispatched task 3653 and left it blocked four days.
        """
        task_id = '3653'

        def _branch_work(repo: Path) -> None:
            (repo / 'deliverable.py').write_text(_lines('deliv', 12))

        marker_sha = await _land_branch_marker(git_repo, task_id, _branch_work)
        (git_repo / 'deliverable.py').write_text(
            _lines('deliv', 12) + _lines('later_unrelated', 8),
        )
        await _commit_all(git_repo, 'feat: a later task appends to the same file')

        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        result = await h._already_landed_dispatch_gate(task_id)

        assert result is True
        cast(AsyncMock, h.scheduler.mark_done).assert_awaited_once()
        call = cast(AsyncMock, h.scheduler.mark_done).await_args
        assert call is not None
        assert call.kwargs['sha'] == marker_sha
        cast(MagicMock, h._escalation_queue).submit.assert_not_called()

    async def test_deletion_deliverable_is_accepted_when_it_holds(
        self, mock_orch_config, git_repo,
    ) -> None:
        """(d) A deliverable that is a FILE DELETION adds no lines at all, so
        an added-lines-survive test is trivially true for it.

        Reached through the REAL gate, not just the unit tests: the vacuous
        arm must decide it by the mechanism that applies — is the file still
        absent at main — and accept.
        """
        task_id = '3717'
        (git_repo / 'obsolete.py').write_text(_lines('obsolete', 20))
        await _commit_all(git_repo, 'seed the file this task will delete')

        marker_sha = await _land_branch_marker(
            git_repo, task_id, lambda repo: (repo / 'obsolete.py').unlink(),
        )

        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        result = await h._already_landed_dispatch_gate(task_id)

        assert result is True
        cast(AsyncMock, h.scheduler.mark_done).assert_awaited_once()
        call = cast(AsyncMock, h.scheduler.mark_done).await_args
        assert call is not None
        assert call.kwargs['sha'] == marker_sha
        cast(MagicMock, h._escalation_queue).submit.assert_not_called()

    async def test_resurrected_deletion_is_stamped_done_revert_blind(
        self, mock_orch_config, git_repo,
    ) -> None:
        """(d), revert half: putting back the file the deliverable removed is a
        genuine revert, and it is D1's accepted revert-blind residual (task
        12742): the marker's own change, a deletion, is non-empty and in
        main's history, so the task is stamped done on the marker sha.
        """
        task_id = '3718'
        (git_repo / 'obsolete.py').write_text(_lines('obsolete', 20))
        await _commit_all(git_repo, 'seed the file this task will delete')
        marker_sha = await _land_branch_marker(
            git_repo, task_id, lambda repo: (repo / 'obsolete.py').unlink(),
        )
        (git_repo / 'obsolete.py').write_text(_lines('obsolete', 20))
        await _commit_all(git_repo, 'resurrect the deleted file on main')

        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        mark_done = AsyncMock()
        h.scheduler.mark_done = mark_done
        result, submit = await _drive_gate(h, task_id)

        assert result is True
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        assert mark_done.await_args.kwargs['sha'] == marker_sha
        submit.assert_not_called()

    async def test_rewritten_marker_is_stamped_done_without_asking_survival(
        self, mock_orch_config, git_repo,
    ) -> None:
        """Every line the marker added was rewritten on main, so survival
        would reject; the patch-id commit check never asks it."""
        task_id = '12742'
        marker_sha = await _land_branch_marker(
            git_repo, task_id,
            lambda repo: (repo / 'deliverable.py').write_text(_lines('deliv', 12)),
        )
        (git_repo / 'deliverable.py').write_text(_lines('rewritten', 12))
        await _commit_all(git_repo, 'refactor: rewrite the deliverable')
        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)
        mark_done = AsyncMock()
        h.scheduler.mark_done = mark_done
        assert await h.git_ops.commit_effect_present_in_main(marker_sha) is False
        survival_reads = {
            name: AsyncMock(wraps=getattr(h.git_ops, name))
            for name in (
                'commit_effect_present_in_main',
                'describe_commit_effect_in_main',
                'branch_content_in_main',
            )
        }
        for name, spy in survival_reads.items():
            setattr(h.git_ops, name, spy)

        result, submit = await _drive_gate(h, task_id)

        assert result is True
        mark_done.assert_awaited_once()
        assert mark_done.await_args is not None
        assert mark_done.await_args.kwargs['sha'] == marker_sha
        submit.assert_not_called()
        for spy in survival_reads.values():
            spy.assert_not_awaited()

    async def test_empty_marker_is_refused_as_a_no_op_landing(
        self, mock_orch_config, git_repo,
    ) -> None:
        """The task-1175 shape: the branch adds a file, then removes it, so
        its marker's own change is empty."""
        task_id = '1177'

        def _add_scratch(repo: Path) -> None:
            (repo / 'scratch.py').write_text(_lines('scratch', 5))

        marker_sha = await _land_branch_marker(
            git_repo, task_id, _add_scratch,
            branch_followup=lambda repo: (repo / 'scratch.py').unlink(),
        )
        h = _wire_gate_harness(mock_orch_config, git_repo, task_id=task_id)

        result, submit = await _drive_gate(h, task_id)

        assert result is False
        cast(AsyncMock, h.scheduler.mark_done).assert_not_awaited()
        submit.assert_called_once()
        esc = submit.call_args[0][0]
        assert esc.category == 'provenance_unattributed'
        assert marker_sha in esc.detail
        assert 'no_op_landing' in esc.detail
