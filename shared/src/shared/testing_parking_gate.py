"""A usage-gate double whose slot entry parks forever, as the cap wait does.

One copy for every suite that cancels a call while it waits for a slot. It
lives in the shipped ``shared`` package, beside :mod:`shared.testing`'s
``make_gate_mock`` that it builds on, because ``shared.tests`` is not
importable from the orchestrator pytest rootdir and both suites drive it.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from shared.testing import make_gate_mock

__all__ = ['make_parking_gate_mock']


def make_parking_gate_mock(**overrides: Any) -> tuple[MagicMock, asyncio.Event]:
    """``make_gate_mock(**overrides)`` whose ``before_invoke`` never returns.

    The returned event is set once a call has parked, so a test can cancel a
    call that never got a slot.
    """
    parked = asyncio.Event()

    async def _park(**_kwargs: Any) -> str:
        parked.set()
        await asyncio.Event().wait()
        raise AssertionError('unreachable')

    return make_gate_mock(before_invoke=AsyncMock(side_effect=_park), **overrides), parked
