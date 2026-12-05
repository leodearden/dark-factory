"""γ's descope-disposition gate at submission, driven over real git (task 4033).

``plans/task-amendment-delivery-prd.md`` C6 and §10 rows 11–12: an ``orphan``
or ``revert`` descope record must be true of the branch that is about to land.
Every scene is a real repository; only the gate's public names are used.
"""
from __future__ import annotations

import logging
import os
import shlex
import shutil
from pathlib import Path

import pytest
from _git_fixtures import RepoSeed, seed_repo
from _merged_in_branch import git
from escalation.categories import EscalationCategory
from escalation.queue import EscalationQueue

from orchestrator.merge_lane.gates import (
    DESCOPE_GATE_GIT_ERROR_STORM_SENTINEL,
    DESCOPE_NOT_HONOURED_REASON_PREFIX,
    DescopeDispositionVerdict,
    DescopeGateTally,
    UnhonouredDescope,
    check_descope_dispositions,
)
from orchestrator.merge_lane.git_read import GitReadFailed
from orchestrator.plan_descope import DESCOPED_STEPS_KEY, DescopeDisposition

pytestmark = [pytest.mark.asyncio, pytest.mark.medium]

_SEED = RepoSeed(
    files=(('p.txt', 'p0\n'), ('q.txt', 'q0\n'), ('r.json', '{}\n')),
    message='base',
)


def _repo(tmp_path: Path) -> Path:
    repo = seed_repo(tmp_path / 'repo', _SEED)
    git(repo, 'checkout', '-q', '-b', 'task')
    return repo


def _commit(repo: Path, files: dict[str, str | None], message: str) -> str:
    for rel, text in files.items():
        target = repo / rel
        if text is None:
            target.unlink()
        else:
            target.write_text(text)
    git(repo, 'add', '-A')
    git(repo, 'commit', '-q', '-m', message)
    return git(repo, 'rev-parse', 'HEAD')


def _on_side_branch(repo: Path, files: dict[str, str | None], message: str) -> str:
    """Commit *files* on a branch ``old`` cut from main, then return to ``task``."""
    git(repo, 'checkout', '-q', '-b', 'old', 'main')
    sha = _commit(repo, files, message)
    git(repo, 'checkout', '-q', 'task')
    return sha


def _entry(step_id: str, commit: str, disposition: str) -> dict:
    return {
        'step_id': step_id,
        'commit': commit,
        'disposition': disposition,
        'authority': 'esc-4033-2',
        'note': 'dropped by a revalidation',
    }


def _plan(*entries: dict) -> dict:
    return {DESCOPED_STEPS_KEY: list(entries)}


async def _check(plan: dict, checkout: Path) -> DescopeDispositionVerdict:
    return await check_descope_dispositions(
        plan, checkout, 'main',
        escalation_queue=None, task_id='4033', tally=DescopeGateTally(),
    )


# --- no orphan/revert entry: no git work at all ----------------------------


@pytest.mark.parametrize(
    'plan',
    [
        _plan(_entry('step-1', 'abcdef1234', 'ride-along')),
        {'steps': 'junk', '_other': [1, 2, 3]},
    ],
)
async def test_no_checked_entry_does_no_git_work(tmp_path: Path, plan: dict):
    verdict = await _check(plan, tmp_path / 'absent')
    assert verdict.passed
    assert verdict.fail_open is None


# --- orphan ----------------------------------------------------------------


async def test_11a_orphan_on_the_branch_is_refused(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    verdict = await _check(_plan(_entry('step-1', x, 'orphan')), repo)
    assert not verdict.passed
    assert verdict.unhonoured == (
        UnhonouredDescope(step_id='step-1', commit=x, disposition='orphan', landed_as=x),
    )
    reason = verdict.reason()
    assert reason.startswith(DESCOPE_NOT_HONOURED_REASON_PREFIX)
    for part in (x, 'step-1', 'orphan'):
        assert part in reason


async def test_abbreviated_orphan_record_is_refused(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    verdict = await _check(_plan(_entry('step-1', x[:10], 'orphan')), repo)
    assert not verdict.passed
    assert [(u.commit, u.landed_as) for u in verdict.unhonoured] == [(x[:10], x)]


async def test_11a_rebased_orphan_is_refused_naming_the_recorded_sha_only(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _on_side_branch(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'r.json': '{"task": 1}\n'}, 'task work')
    git(repo, 'cherry-pick', x)
    x_prime = git(repo, 'rev-parse', 'HEAD')
    assert x_prime != x
    verdict = await _check(_plan(_entry('step-1', x, 'orphan')), repo)
    assert not verdict.passed
    assert [u.landed_as for u in verdict.unhonoured] == [x_prime]
    assert x in verdict.reason()
    assert x_prime not in verdict.reason()


async def test_patch_equivalent_duplicates_are_kept_and_the_newest_decides(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _on_side_branch(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'p.txt': 'pX\n'}, 'apply X by hand')
    _commit(repo, {'p.txt': 'p0\n'}, 'undo it by hand')
    reapply = _commit(repo, {'p.txt': 'pX\n'}, 'apply X again')
    verdict = await _check(_plan(_entry('step-1', x, 'orphan')), repo)
    assert not verdict.passed
    assert [u.landed_as for u in verdict.unhonoured] == [reapply]


async def test_12a_orphan_absent_from_the_branch_passes(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _on_side_branch(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'q.txt': 'q1\n'}, 'unrelated task work')
    verdict = await _check(_plan(_entry('step-1', x, 'orphan')), repo)
    assert verdict.passed
    assert verdict.unhonoured == ()


async def test_12e_twin_already_on_main_is_outside_the_range(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _on_side_branch(repo, {'p.txt': 'pX\n'}, 'X')
    git(repo, 'checkout', '-q', 'main')
    git(repo, 'cherry-pick', x)
    git(repo, 'checkout', '-q', '-B', 'task', 'main')
    _commit(repo, {'q.txt': 'q1\n'}, 'task work')
    verdict = await _check(_plan(_entry('step-1', x, 'orphan')), repo)
    assert verdict.passed


async def test_unresolvable_recorded_commit_passes_and_is_reported(tmp_path: Path):
    repo = _repo(tmp_path)
    _commit(repo, {'p.txt': 'pX\n'}, 'task work')
    verdict = await _check(_plan(_entry('step-1', 'deadbeefdeadbeef00', 'orphan')), repo)
    assert verdict.passed
    assert [(e.step_id, e.commit) for e in verdict.unresolvable] == [
        ('step-1', 'deadbeefdeadbeef00'),
    ]


async def test_an_invalid_record_beside_a_valid_orphan_is_reported_and_the_orphan_judged(
    tmp_path: Path,
):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    malformed = {**_entry('step-2', x, 'orphan'), 'note': None}
    verdict = await _check(_plan(_entry('step-1', x, 'orphan'), malformed), repo)
    assert not verdict.passed
    assert [u.step_id for u in verdict.unhonoured] == ['step-1']
    [message] = verdict.invalid_records
    assert "'note'" in message


async def test_unchecked_records_are_logged_on_a_passing_verdict(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
):
    repo = _repo(tmp_path)
    _commit(repo, {'p.txt': 'pX\n'}, 'task work')
    malformed = {**_entry('step-2', 'abcdef1234', 'revert'), 'note': None}
    plan = _plan(_entry('step-1', 'deadbeefdeadbeef00', 'orphan'), malformed)
    with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
        verdict = await _check(plan, repo)
    assert verdict.passed
    logged = '\n'.join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert 'step_id=step-1 commit=deadbeefdeadbeef00' in logged
    assert "'note'" in logged


@pytest.mark.parametrize('disposition', list(DescopeDisposition))
async def test_every_disposition_but_ride_along_is_refused_when_its_commit_lands_untouched(
    tmp_path: Path, disposition: DescopeDisposition,
):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    verdict = await _check(_plan(_entry('step-1', x, disposition)), repo)
    assert verdict.passed is (disposition is DescopeDisposition.RIDE_ALONG)


async def test_the_reason_names_only_the_remedy_of_each_refused_disposition(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    orphan = (await _check(_plan(_entry('step-1', x, 'orphan')), repo)).reason()
    revert = (await _check(_plan(_entry('step-1', x, 'revert')), repo)).reason()
    both = (await _check(_plan(
        _entry('step-1', x, 'orphan'), _entry('step-2', x, 'revert'),
    ), repo)).reason()
    assert 'To honour orphan' in orphan and 'To honour revert' not in orphan
    assert 'To honour revert' in revert and 'To honour orphan' not in revert
    assert 'To honour orphan' in both and 'To honour revert' in both


async def test_12d_unowned_amend_commits_without_descope_records_pass(tmp_path: Path):
    repo = _repo(tmp_path)
    _commit(repo, {'p.txt': 'p1\n'}, 'amend: first')
    _commit(repo, {'q.txt': 'q1\n'}, 'amend: second')
    verdict = await _check({}, repo)
    assert verdict.passed
    assert verdict.unhonoured == ()


# --- revert ----------------------------------------------------------------


def _reverted(x: str) -> dict:
    return _plan(_entry('step-1', x, 'revert'))


async def test_11b_revert_with_nothing_restored_is_refused(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n', 'q.txt': 'qX\n'}, 'X')
    verdict = await _check(_reverted(x), repo)
    assert not verdict.passed
    assert [(u.step_id, u.commit, u.disposition) for u in verdict.unhonoured] == [
        ('step-1', x, 'revert'),
    ]


async def test_11c_a_later_kept_edit_is_not_a_revert(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n', 'q.txt': 'qX\n'}, 'X')
    _commit(repo, {'p.txt': 'p2\n'}, 'edit p onward')
    verdict = await _check(_reverted(x), repo)
    assert not verdict.passed


async def test_12b_partial_hand_revert_of_one_file_passes(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'r.json': '{"x": 1}\n', 'p.txt': 'pX\n', 'q.txt': 'qX\n'}, 'X')
    _commit(repo, {'r.json': '{}\n'}, 'restore r.json by hand')
    verdict = await _check(_reverted(x), repo)
    assert verdict.passed


async def test_12f_restored_at_some_point_after_x_passes_though_edited_again(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'p.txt': 'p0\n'}, 'R: restore p')
    _commit(repo, {'p.txt': 'p3\n'}, 'edit p again')
    verdict = await _check(_reverted(x), repo)
    assert verdict.passed


async def test_a_file_x_added_and_a_later_commit_deleted_is_restored(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'new.txt': 'new\n'}, 'X adds new.txt')
    _commit(repo, {'new.txt': None}, 'delete new.txt')
    verdict = await _check(_reverted(x), repo)
    assert verdict.passed


async def test_the_newest_landing_decides_a_revert(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'p.txt': 'p0\n'}, 'R: restore p')
    r2 = _commit(repo, {'p.txt': 'pX\n'}, 'R2: re-apply X')
    verdict = await _check(_reverted(x), repo)
    assert not verdict.passed
    assert [u.landed_as for u in verdict.unhonoured] == [r2]


async def test_revert_whose_commit_never_lands_passes(tmp_path: Path):
    repo = _repo(tmp_path)
    x = _on_side_branch(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'q.txt': 'q1\n'}, 'unrelated task work')
    verdict = await _check(_reverted(x), repo)
    assert verdict.passed


# --- ambient git config cannot blind the patch-id arm ----------------------


def _rebased_orphan_scene(repo: Path) -> tuple[str, str]:
    """X on side branch ``old``, then task work, then X cherry-picked onto ``task`` as X'."""
    x = _on_side_branch(repo, {'p.txt': 'pX\n'}, 'X')
    _commit(repo, {'r.json': '{"task": 1}\n'}, 'task work')
    git(repo, 'cherry-pick', x)
    return x, git(repo, 'rev-parse', 'HEAD')


@pytest.mark.parametrize(
    ('key', 'value'), [('log.abbrevCommit', 'true'), ('format.pretty', 'format:%h')],
)
async def test_rebased_orphan_is_refused_whatever_the_log_header_config(
    tmp_path: Path, key: str, value: str,
):
    repo = _repo(tmp_path)
    x, x_prime = _rebased_orphan_scene(repo)
    git(repo, 'config', key, value)
    verdict = await _check(_plan(_entry('step-1', x, 'orphan')), repo)
    assert not verdict.passed
    assert verdict.fail_open is None
    assert [u.landed_as for u in verdict.unhonoured] == [x_prime]


def _zero_patch_id_commits(monkeypatch: pytest.MonkeyPatch, bin_dir: Path) -> None:
    """Put a ``git`` first on PATH whose ``patch-id`` names every commit as 40 zeros."""
    real_git = shutil.which('git')
    assert real_git is not None
    bin_dir.mkdir(parents=True)
    shim = bin_dir / 'git'
    shim.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = patch-id ]; then\n'
        f'  {shlex.quote(real_git)} "$@" | sed \'s/ .*$/ {"0" * 40}/\'\n'
        '  exit 0\n'
        'fi\n'
        f'exec {shlex.quote(real_git)} "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')


async def test_a_patch_id_line_naming_a_commit_outside_the_range_fails_open_and_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    repo = _repo(tmp_path)
    x, _ = _rebased_orphan_scene(repo)
    _zero_patch_id_commits(monkeypatch, tmp_path / 'bin')
    queue = EscalationQueue(tmp_path / 'esc')
    tally = DescopeGateTally(clock=_Clock())
    plan = _plan(_entry('step-1', x, 'orphan'))
    for _ in range(DescopeGateTally.STORM_THRESHOLD):
        verdict = await check_descope_dispositions(
            plan, repo, 'main', escalation_queue=queue, task_id='4033', tally=tally,
        )
        assert verdict.passed
        assert verdict.unhonoured == ()
        assert isinstance(verdict.fail_open, GitReadFailed)
        assert verdict.fail_open.command[:2] == ('git', 'patch-id')
        assert '0' * 40 in verdict.fail_open.stderr
    assert len(_storm_alarms(queue)) == 1


# --- fail-open on a git error, with a storm escape -------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _fail_open_scene(tmp_path: Path) -> tuple[Path, dict]:
    repo = _repo(tmp_path)
    x = _commit(repo, {'p.txt': 'pX\n'}, 'X')
    return repo, _plan(_entry('step-1', x, 'orphan'))


async def _fail_open(
    repo: Path, plan: dict, *, queue: EscalationQueue | None, tally: DescopeGateTally,
) -> DescopeDispositionVerdict:
    return await check_descope_dispositions(
        plan, repo, 'no-such-main', escalation_queue=queue, task_id='4033', tally=tally,
    )


def _storm_alarms(queue: EscalationQueue) -> list:
    return queue.get_by_task(DESCOPE_GATE_GIT_ERROR_STORM_SENTINEL, status='pending', level=1)


async def test_a_git_error_fails_open_keeping_the_command_and_stderr(tmp_path: Path):
    repo, plan = _fail_open_scene(tmp_path)
    verdict = await _fail_open(repo, plan, queue=None, tally=DescopeGateTally())
    assert verdict.passed
    assert verdict.unhonoured == ()
    assert isinstance(verdict.fail_open, GitReadFailed)
    assert verdict.fail_open.command[:2] == ('git', 'merge-base')
    assert verdict.fail_open.stderr.strip()


async def test_a_recorded_commit_git_cannot_look_up_fails_open_and_is_counted(tmp_path: Path):
    not_a_repo = tmp_path / 'notgit'
    not_a_repo.mkdir()
    queue = EscalationQueue(tmp_path / 'esc')
    tally = DescopeGateTally(clock=_Clock())
    plan = _plan(_entry('step-1', 'abcdef1234', 'orphan'))
    for _ in range(DescopeGateTally.STORM_THRESHOLD):
        verdict = await check_descope_dispositions(
            plan, not_a_repo, 'main', escalation_queue=queue, task_id='4033', tally=tally,
        )
        assert verdict.passed
        assert verdict.unresolvable == ()
        assert isinstance(verdict.fail_open, GitReadFailed)
        assert verdict.fail_open.command[:2] == ('git', 'rev-parse')
        assert verdict.fail_open.stderr.strip()
    assert len(_storm_alarms(queue)) == 1


async def test_a_fail_open_storm_files_one_deduped_alarm(tmp_path: Path):
    repo, plan = _fail_open_scene(tmp_path)
    queue = EscalationQueue(tmp_path / 'esc')
    tally = DescopeGateTally(clock=_Clock())
    for _ in range(DescopeGateTally.STORM_THRESHOLD - 1):
        await _fail_open(repo, plan, queue=queue, tally=tally)
    assert _storm_alarms(queue) == []
    await _fail_open(repo, plan, queue=queue, tally=tally)
    alarms = _storm_alarms(queue)
    assert len(alarms) == 1
    assert alarms[0].category == EscalationCategory.DESCOPE_GATE_GIT_ERROR
    await _fail_open(repo, plan, queue=queue, tally=tally)
    assert len(_storm_alarms(queue)) == 1


async def test_the_storm_window_slides(tmp_path: Path):
    repo, plan = _fail_open_scene(tmp_path)
    queue = EscalationQueue(tmp_path / 'esc')
    clock = _Clock()
    tally = DescopeGateTally(clock=clock)
    for _ in range(DescopeGateTally.STORM_THRESHOLD - 1):
        await _fail_open(repo, plan, queue=queue, tally=tally)
    clock.now += DescopeGateTally.WINDOW_SECS + 1
    await _fail_open(repo, plan, queue=queue, tally=tally)
    assert _storm_alarms(queue) == []


async def test_a_storm_without_a_queue_still_fails_open(tmp_path: Path):
    repo, plan = _fail_open_scene(tmp_path)
    tally = DescopeGateTally(clock=_Clock())
    for _ in range(DescopeGateTally.STORM_THRESHOLD):
        verdict = await _fail_open(repo, plan, queue=None, tally=tally)
        assert verdict.passed
        assert verdict.fail_open is not None


async def test_the_tally_counts_unresolvable_records(tmp_path: Path):
    repo = _repo(tmp_path)
    _commit(repo, {'p.txt': 'pX\n'}, 'task work')
    tally = DescopeGateTally()
    before = tally.unresolvable_total
    plan = _plan(
        _entry('step-1', 'deadbeefdeadbeef00', 'orphan'),
        _entry('step-2', 'feedfacefeedface00', 'revert'),
    )
    await check_descope_dispositions(
        plan, repo, 'main', escalation_queue=None, task_id='4033', tally=tally,
    )
    assert tally.unresolvable_total == before + 2
