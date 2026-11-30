"""Every teardown gives the `_spec-` lane a verify ran in back to the pool (task 11485)."""
from __future__ import annotations

from pathlib import Path

from orchestrator.merge_lane.types import VerifyWorktreeHandle


class TestVerifyWorktreeHandleTake:
    """``take()`` hands the held worktree's release to exactly one taker.

    Take-once is load-bearing: ``WarmLanePool.release`` is not owner-keyed, so
    a second release of a lane another verify has re-acquired would free it
    under that verify.
    """

    def test_take_returns_the_held_worktree_and_clears_the_handle(self) -> None:
        lane = Path('/wt/_spec-0')
        handle = VerifyWorktreeHandle(merge_wt=lane, spec_warm=True)

        held = handle.take()

        assert held is not None
        assert held.merge_wt == lane
        assert held.spec_warm is True
        assert handle.merge_wt is None

    def test_second_take_returns_none(self) -> None:
        handle = VerifyWorktreeHandle(merge_wt=Path('/wt/_spec-0'), spec_warm=True)
        handle.take()

        assert handle.take() is None

    def test_take_on_an_empty_handle_returns_none(self) -> None:
        assert VerifyWorktreeHandle().take() is None
