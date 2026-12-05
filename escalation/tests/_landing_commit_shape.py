"""A merge marker's ``net_diff_is_empty`` answer for the git-authority stub tests.

The marker arm of ``escalation/src/escalation/git_authority.py`` judges the
marker through
``orchestrator/src/orchestrator/merge_lane/landing_evidence.py::validate_attributed_landing``
(task 12742), whose no-op guard reads the judged commit's shape from the
``net_diff_head_parents`` probe key that the real ``GitOps.net_diff_is_empty``
writes.  A merge marker has two parents, and a stub that leaves the key out
reaches the right verdict only by accident.  The orchestrator suites use
``orchestrator/tests/_landing_evidence_helpers.py::stub_landing_commit_check``,
which escalation tests cannot import.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

_MERGE_PARENTS = ('p' * 40, 'q' * 40)


def merge_marker_net_diff(net_diff_empty: bool | None = False) -> AsyncMock:
    """A ``net_diff_is_empty`` stub for a merge marker whose own change is *net_diff_empty*.

    An answered call writes the marker's two parents into the probe, as the
    real port does; ``None`` is git failing to answer and writes nothing.
    """
    async def _net_diff_is_empty(
        upstream: str, head: str, probe: dict[str, Any] | None = None,
    ) -> bool | None:
        if net_diff_empty is not None and probe is not None:
            probe['net_diff_head_parents'] = list(_MERGE_PARENTS)
        return net_diff_empty

    return AsyncMock(side_effect=_net_diff_is_empty)
