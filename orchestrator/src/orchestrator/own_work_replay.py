"""The settle's replay of a stacked branch's own commits onto main.

A branch's own commits are those above its recorded stack base
(``orchestrator/src/orchestrator/branch_stack.py::StackBaseLedger``).  The
replay moves them onto main and PAUSES at a conflict instead of aborting; the
record is dropped only once the replay is complete
(plans/start-on-queued-work-prd.md §5.6 step 3).  Each call is stateless: a
paused result carries everything its continue or abort needs.

Layering as branch_stack: the git runner is injected, and nothing here imports
git_ops or merge_lane.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from orchestrator.branch_stack import (
    StackBaseLedger,
    StackBaseRead,
    StackRecordState,
    conflicted_paths,
)
from orchestrator.rebase_drops import run_rebase_reporting_drops
from orchestrator.rebase_recovery import operation_still_in_progress
from orchestrator.ref_ledger import GitReadError, GitRunner, git_out


class ReplayOutcome(StrEnum):
    NOT_STACKED = 'not_stacked'
    COMPLETED = 'completed'
    PAUSED = 'paused'
    REFUSED = 'refused'
    CHECK_FAILED = 'check_failed'
    ABORTED = 'aborted'
    ABORT_FAILED = 'abort_failed'


_MAY_STOP_BEFORE_THE_RANGE_IS_KNOWN = frozenset({ReplayOutcome.NOT_STACKED, ReplayOutcome.REFUSED})


@dataclass(frozen=True)
class OwnWorkReplay:
    """Verdict of replaying *branch*'s commits above *base* onto *onto*, in
    *worktree*, from the tip *old_tip*.  Only NOT_STACKED and REFUSED may stop
    before that range is known; COMPLETED, and only it, carries ``new_tip``."""

    outcome: ReplayOutcome
    branch: str
    worktree: Path
    onto: str | None
    base: str | None
    old_tip: str | None
    new_tip: str | None = None
    conflicted_paths: tuple[str, ...] = ()
    detail: str = ''

    def __post_init__(self) -> None:
        if (self.outcome is ReplayOutcome.COMPLETED) != (self.new_tip is not None):
            raise ValueError(
                f'a {self.outcome} replay of {self.branch} cannot have new tip {self.new_tip}',
            )
        range_unknown = None in (self.onto, self.base, self.old_tip)
        if range_unknown and self.outcome not in _MAY_STOP_BEFORE_THE_RANGE_IS_KNOWN:
            raise ValueError(
                f'a {self.outcome} replay of {self.branch} needs onto, base and old tip',
            )


class _Unmet(Exception):
    """A condition the replay checks does not hold; the message names it."""


@dataclass(frozen=True)
class _Range:
    """What one replay moves: *branch*'s commits above *base*, from *old_tip*, onto *onto*."""

    branch: str
    worktree: Path
    onto: str
    base: str
    old_tip: str

    def result(
        self, outcome: ReplayOutcome, *, new_tip: str | None = None,
        conflicted: tuple[str, ...] = (), detail: str = '',
    ) -> OwnWorkReplay:
        return OwnWorkReplay(
            outcome=outcome, branch=self.branch, worktree=self.worktree, onto=self.onto,
            base=self.base, old_tip=self.old_tip, new_tip=new_tip,
            conflicted_paths=conflicted, detail=detail,
        )


async def replay_own_work_onto_main(
    run: GitRunner, worktree: Path, *, ledger: StackBaseLedger, branch: str, main_ref: str,
) -> OwnWorkReplay:
    """Replay *branch*'s commits above its recorded base onto *main_ref*, in *worktree*."""
    record = await ledger.read(branch)
    if record.state is StackRecordState.ABSENT:
        return _not_started(ReplayOutcome.NOT_STACKED, branch, worktree)
    try:
        replay = await _range_to_replay(run, worktree, branch=branch, main_ref=main_ref, record=record)
    except (GitReadError, _Unmet) as exc:
        return _not_started(ReplayOutcome.REFUSED, branch, worktree, base=record.base, detail=str(exc))
    rebased = await run_rebase_reporting_drops(
        run, worktree, onto=replay.onto, upstream=replay.base,
    )
    if rebased.ok:
        return await _finish(run, ledger, replay)
    return await _stopped(run, replay, rebased.stderr)


def _not_started(
    outcome: ReplayOutcome, branch: str, worktree: Path, *, base: str | None = None,
    detail: str = '',
) -> OwnWorkReplay:
    return OwnWorkReplay(
        outcome=outcome, branch=branch, worktree=worktree, onto=None, base=base, old_tip=None,
        detail=detail,
    )


async def _range_to_replay(
    run: GitRunner, worktree: Path, *, branch: str, main_ref: str, record: StackBaseRead,
) -> _Range:
    """The range a replay may start on; raises naming the first refusal."""
    if record.base is None:
        raise _Unmet(f'the stack-base record of {branch} is unreadable: {record.detail}')
    if await asyncio.to_thread(operation_still_in_progress, worktree):
        raise _Unmet(f'a git operation is already in progress in {worktree}')
    old_tip = await _head(run, worktree)
    await _require_head_on(run, worktree, branch)
    onto = (await git_out(run, worktree, 'rev-parse', '--verify', f'{main_ref}^{{commit}}')).strip()
    if not await _is_ancestor(run, worktree, record.base, old_tip):
        raise _Unmet(f'the recorded base {record.base} is not below {branch} at {old_tip}')
    return _Range(branch=branch, worktree=worktree, onto=onto, base=record.base, old_tip=old_tip)


async def _stopped(run: GitRunner, replay: _Range, stderr: str) -> OwnWorkReplay:
    """A replay git did not finish: PAUSED while its rebase is in progress, never aborted."""
    if not await asyncio.to_thread(operation_still_in_progress, replay.worktree):
        return replay.result(ReplayOutcome.REFUSED, detail=f'git refused the replay: {stderr.strip()}')
    return replay.result(
        ReplayOutcome.PAUSED, conflicted=await conflicted_paths(run, replay.worktree),
        detail=stderr.strip(),
    )


async def _finish(run: GitRunner, ledger: StackBaseLedger, replay: _Range) -> OwnWorkReplay:
    """COMPLETED once the replay is checked complete and its record dropped;
    otherwise CHECK_FAILED naming the first check that failed, record kept."""
    try:
        new_tip = await _completed_tip(run, replay)
        await _drop_record(ledger, replay)
    except (GitReadError, _Unmet) as exc:
        return replay.result(ReplayOutcome.CHECK_FAILED, detail=str(exc))
    return replay.result(ReplayOutcome.COMPLETED, new_tip=new_tip)


async def _completed_tip(run: GitRunner, replay: _Range) -> str:
    if await asyncio.to_thread(operation_still_in_progress, replay.worktree):
        raise _Unmet(f'a git operation is still in progress in {replay.worktree}')
    await _require_head_on(run, replay.worktree, replay.branch)
    new_tip = await _head(run, replay.worktree)
    if not await _is_ancestor(run, replay.worktree, replay.onto, new_tip):
        raise _Unmet(f'{replay.branch} at {new_tip} does not start at main {replay.onto}')
    return new_tip


async def _drop_record(ledger: StackBaseLedger, replay: _Range) -> None:
    ref = ledger.ref_for(replay.branch)
    before = await ledger.read(replay.branch)
    if not before.names(replay.base):
        raise _Unmet(
            f'the stack-base record {ref} reads {before.state} {before.base}, '
            f'not the base {replay.base} the replay started from',
        )
    await ledger.forget(replay.branch)
    after = await ledger.read(replay.branch)
    if after.state is not StackRecordState.ABSENT:
        raise _Unmet(f'the stack-base record {ref} still reads {after.state} after the drop')


async def _head(run: GitRunner, worktree: Path) -> str:
    return (await git_out(run, worktree, 'rev-parse', '--verify', 'HEAD')).strip()


async def _require_head_on(run: GitRunner, worktree: Path, branch: str) -> None:
    rc, out, err = await run(['git', 'symbolic-ref', '--quiet', 'HEAD'], cwd=worktree)
    if rc != 0 or out.strip() != f'refs/heads/{branch}':
        found = out.strip() or err.strip() or 'a detached HEAD'
        raise _Unmet(f'HEAD of {worktree} is {found}, not {branch}')


async def _is_ancestor(run: GitRunner, worktree: Path, ancestor: str, descendant: str) -> bool:
    command = ('git', 'merge-base', '--is-ancestor', ancestor, descendant)
    rc, _, err = await run(list(command), cwd=worktree)
    if rc not in (0, 1):
        raise GitReadError(command, err)
    return rc == 0
