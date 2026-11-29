"""When to promote the persistent merge-verify lane's build into the warm-lane base.

The policy is task 6696's ruling 2, promote by need: a landing's build is
promoted only when the base is more than N first-parent commits behind main,
or at once when a build input (Cargo.lock, the toolchain file, cargo config)
differs between the base's stamp and the offered build. The only caller is
``orchestrator/src/orchestrator/git_ops.py::GitOps::promote_warm_base_if_due``.

:data:`MERGE_VERIFY_BUILT_AT_REF` names the commit whose own passing verify
last built the persistent merge-verify lane's target, and exists only until
that lane is next reset. The project's ``refresh-warm-base.sh`` reads it as
the built-at stamp of the base it promotes.
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from shared.git_async import run_git

logger = logging.getLogger(__name__)

MERGE_VERIFY_BUILT_AT_REF = 'refs/dark-factory/warm-base/merge-verify-built-at'


class PromoteReason(StrEnum):
    STAMP_UNREADABLE = 'stamp_unreadable'
    STAMP_UNRESOLVABLE = 'stamp_unresolvable'
    BUILD_INPUTS_CHANGED = 'build_inputs_changed'
    BEHIND = 'behind'
    WITHIN_LAG = 'within_lag'
    PIN_FAILED = 'pin_failed'


_DUE_REASONS = frozenset({
    PromoteReason.STAMP_UNREADABLE,
    PromoteReason.STAMP_UNRESOLVABLE,
    PromoteReason.BUILD_INPUTS_CHANGED,
    PromoteReason.BEHIND,
})


@dataclass(frozen=True)
class BaseLag:
    """How far the base's stamp is from main and from the offered build; None is unmeasured."""

    stamp: str | None
    landings_behind: int | None
    build_inputs_changed: bool | None


@dataclass(frozen=True)
class PromotePolicy:
    max_landings_behind: int
    on_change_paths: tuple[str, ...]


@dataclass(frozen=True)
class PromoteDecision:
    reason: PromoteReason
    lag: BaseLag | None

    @property
    def due(self) -> bool:
        return self.reason in _DUE_REASONS


def decide_promote(lag: BaseLag, policy: PromotePolicy) -> PromoteDecision:
    """Unknown stamps fail toward freshness; changed build inputs beat a small lag."""
    if lag.stamp is None:
        return PromoteDecision(PromoteReason.STAMP_UNREADABLE, lag)
    if lag.landings_behind is None or lag.build_inputs_changed is None:
        return PromoteDecision(PromoteReason.STAMP_UNRESOLVABLE, lag)
    if lag.build_inputs_changed:
        return PromoteDecision(PromoteReason.BUILD_INPUTS_CHANGED, lag)
    if lag.landings_behind > policy.max_landings_behind:
        return PromoteDecision(PromoteReason.BEHIND, lag)
    return PromoteDecision(PromoteReason.WITHIN_LAG, lag)


def read_base_stamp(base_target: Path) -> str | None:
    """The commit the base's current gen was stamped with, or None when the layout has none.

    The gen resolves as a relative sibling, as
    ``orchestrator/src/orchestrator/git_ops.py::GitOps::_seed_warm_lane`` does (D8).
    """
    try:
        if not base_target.is_symlink():
            return None
        gen = base_target.parent / base_target.readlink()
        stamp = gen.with_name(gen.name + '.basecommit').read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return stamp or None


async def measure_base_lag(
    repo: Path,
    *,
    stamp: str,
    built_commit: str,
    main_ref: str,
    on_change_paths: Sequence[str],
) -> BaseLag:
    """Count main's first-parent landings since *stamp* and diff its build inputs with *built_commit*.

    A truthful stamp is often a pre-rebase commit off main, so the count is a
    range, never an ancestry test.
    """
    count = await run_git(['git', 'rev-list', '--count', '--first-parent', f'{stamp}..{main_ref}'], cwd=repo)
    return BaseLag(
        stamp=stamp,
        landings_behind=int(count.stdout) if count.ok and count.stdout.isdigit() else None,
        build_inputs_changed=await _build_inputs_changed(repo, stamp, built_commit, on_change_paths),
    )


async def _build_inputs_changed(
    repo: Path, stamp: str, built_commit: str, on_change_paths: Sequence[str],
) -> bool | None:
    if not on_change_paths:
        return False
    diff = await run_git(['git', 'diff', '--quiet', stamp, built_commit, '--', *on_change_paths], cwd=repo)
    if diff.returncode == 0:
        return False
    if diff.returncode == 1:
        return True
    return None


async def pin_built_commit(repo: Path, sha: str) -> bool:
    """Point :data:`MERGE_VERIFY_BUILT_AT_REF` at commit *sha*; anything that is not a commit is refused."""
    return await _update_ref(repo, MERGE_VERIFY_BUILT_AT_REF, f'{sha}^{{commit}}')


async def unpin_built_commit(repo: Path) -> bool:
    """Delete :data:`MERGE_VERIFY_BUILT_AT_REF`; an absent ref is already unpinned."""
    return await _update_ref(repo, '-d', MERGE_VERIFY_BUILT_AT_REF)


async def _update_ref(repo: Path, *args: str) -> bool:
    try:
        result = await run_git(['git', 'update-ref', *args], cwd=repo)
    except OSError:
        logger.warning('git update-ref %s failed to spawn in %s', ' '.join(args), repo, exc_info=True)
        return False
    return result.ok


async def promote_if_due(
    repo: Path,
    *,
    base_target: Path,
    built_commit: str,
    main_ref: str,
    policy: PromotePolicy,
    refresh: Callable[[], Awaitable[bool]],
) -> PromoteDecision:
    """Pin *built_commit*, then run *refresh* only when the base is due for a promote.

    Never raises: a git that cannot answer is an unmeasured lag, which is due.
    """
    if not await pin_built_commit(repo, built_commit):
        logger.warning('warm-base promote: could not pin %s at %s; not promoting', built_commit, MERGE_VERIFY_BUILT_AT_REF)
        return PromoteDecision(PromoteReason.PIN_FAILED, None)
    decision = decide_promote(await _measure_from_disk(repo, base_target, built_commit, main_ref, policy), policy)
    if not decision.due:
        logger.debug('warm-base promote: not due for %s (%s, lag=%s)', built_commit, decision.reason, decision.lag)
        return decision
    refreshed = await refresh()
    logger.info(
        'warm-base promote: %s due (%s, lag=%s); refresh %s',
        built_commit, decision.reason, decision.lag, 'succeeded' if refreshed else 'failed',
    )
    return decision


async def _measure_from_disk(
    repo: Path, base_target: Path, built_commit: str, main_ref: str, policy: PromotePolicy,
) -> BaseLag:
    stamp = read_base_stamp(base_target)
    if stamp is None:
        return BaseLag(stamp=None, landings_behind=None, build_inputs_changed=None)
    try:
        return await measure_base_lag(
            repo, stamp=stamp, built_commit=built_commit,
            main_ref=main_ref, on_change_paths=policy.on_change_paths,
        )
    except OSError:
        logger.warning('warm-base promote: git could not measure stamp %s in %s', stamp, repo, exc_info=True)
        return BaseLag(stamp=stamp, landings_behind=None, build_inputs_changed=None)
