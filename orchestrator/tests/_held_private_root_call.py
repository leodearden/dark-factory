"""Holds a filesystem call aimed directly inside private_roots_dir() in its worker thread
until the test releases it, so a test can cancel a leg mid-call (task 12088)."""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest import mock

from orchestrator.pytest_temp_root import private_roots_dir

HOLD_TIMEOUT_SECS = 30.0


@dataclass(frozen=True)
class Hold:
    entered: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)


@contextlib.contextmanager
def held_under_private_roots(module: ModuleType, name: str) -> Iterator[Hold]:
    """Patch ``module.name`` so a call whose first argument lies directly in the
    roots dir waits for ``release``; every other call passes straight through."""
    real = getattr(module, name)
    roots = private_roots_dir()
    hold = Hold()

    def held(target: Any, *args: Any, **kwargs: Any) -> Any:
        if not (isinstance(target, (str, os.PathLike)) and Path(target).parent == roots):
            return real(target, *args, **kwargs)
        hold.entered.set()
        try:
            hold.release.wait(HOLD_TIMEOUT_SECS)
            return real(target, *args, **kwargs)
        finally:
            hold.finished.set()

    with mock.patch.object(module, name, held):
        try:
            yield hold
        finally:
            hold.release.set()
