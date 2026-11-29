"""When to promote the persistent merge-verify lane's build into the warm-lane base.

The policy is task 6696's ruling 2, promote by need: a landing's build is
promoted only when the base is more than N first-parent commits behind main,
or at once when a build input (Cargo.lock, the toolchain file, cargo config)
differs between the base's stamp and the offered build. The only caller is
``orchestrator/src/orchestrator/git_ops.py::GitOps::promote_warm_base_if_due``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from shared.git_async import run_git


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
    except OSError:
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
        landings_behind=int(count.stdout) if count.ok else None,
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
