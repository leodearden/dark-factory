"""Drive the REAL ``orchestrator.verify.run_verification`` on the virtual clock.

``shared/src/shared/testing_virtual_clock.py``'s loop refuses executor and
thread work, and a verify leg does two pieces of such I/O around its command:
``orchestrator/pytest_temp_root.py::private_pytest_temp_root`` allocates and
removes the leg's pytest temp root on an executor, and
``verify.py::_report_ruff_config_escape`` probes ruff's config on a thread.
``virtual_clock_leg_io`` stands in for both with in-loop doubles. Neither
sits inside a leg's timed window, so neither stub moves a leg's
``duration_secs``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from unittest.mock import patch

from orchestrator.pytest_temp_root import PytestTempRoot

EscapeProbe = Callable[[Path], Awaitable[None]]


@contextlib.asynccontextmanager
async def _unallocated_temp_root():
    yield PytestTempRoot(None)


async def _no_escape_probe(worktree: Path) -> None:
    return None


@contextlib.contextmanager
def virtual_clock_leg_io(escape_probe: EscapeProbe | None = None) -> Iterator[None]:
    """Patch a leg's off-loop I/O with in-loop doubles; *escape_probe* replaces the ruff probe.

    The temp root double yields ``PytestTempRoot(None)``, the type's own
    "allocation failed" shape, whose ``export_into`` passes the env through.
    """
    with (
        patch('orchestrator.verify.private_pytest_temp_root', _unallocated_temp_root),
        patch(
            'orchestrator.verify._report_ruff_config_escape',
            side_effect=escape_probe or _no_escape_probe,
        ),
    ):
        yield
