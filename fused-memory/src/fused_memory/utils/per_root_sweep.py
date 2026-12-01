"""The periodic loop a startup sweep runs over every project root, so each such sweep's loop has one home."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable


async def run_per_root_sweep(
    sweep: Callable[[str], Awaitable[object]],
    project_roots: Iterable[str],
    *,
    interval_secs: float,
    log: logging.Logger,
    failure_label: str,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Sweep every root in order, then sleep *interval_secs*, until cancelled.

    A root whose sweep raises is logged on *log* as ``<failure_label>: project_root=<root>``,
    with its traceback, and the other roots are still swept.
    """
    roots = tuple(project_roots)
    while True:
        for root in roots:
            try:
                await sweep(root)
            except Exception:
                log.exception('%s: project_root=%s', failure_label, root)
        await sleep(interval_secs)
