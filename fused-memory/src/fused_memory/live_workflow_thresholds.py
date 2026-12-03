"""The live-workflow detector's stale-worktree default (task 3947), as a dependency-free leaf.

``services/live_workflow_detector.py`` and ``config/schema.py`` both import it from here, so the
config layer never imports the service it configures.
"""

from __future__ import annotations

from typing import Final

__all__ = ['DEFAULT_MAX_WORKTREE_AGE_HOURS']

# 28x the detector's 6 h recent-commit window. It defaults ON: a lingering
# worktree registration resolves into a stale verdict with no caller wiring.
DEFAULT_MAX_WORKTREE_AGE_HOURS: Final = 168.0  # 7 days
