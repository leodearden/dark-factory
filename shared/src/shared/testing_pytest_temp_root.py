"""A stand-in pytest temp root seeded with a dead session's leftovers, for contracts that a nested pytest session leaves the root it inherits untouched.

A pytest session that creates its basetemp under a root registers pytest's exit
sweep there (``_pytest/pathlib.py::cleanup_numbered_dir``). At exit that sweep
deletes every numbered dir at least ``tmp_path_retention_count`` (default 3)
numbers behind the newest whose ``.lock`` is gone or older than pytest's 3-day
LOCK_TIMEOUT, and every ``garbage-*`` dir. :func:`seed_dead_session_dirs` seeds
both kinds, so a child that sweeps the root changes its :func:`listing`.

It is a testing module, so it is never re-exported from ``shared/__init__.py``
and no src module imports it. Pure stdlib.
"""

from __future__ import annotations

import getpass
import os
import time
from pathlib import Path

#: Older than pytest's 3-day LOCK_TIMEOUT, so pytest treats the lock as dead.
DEAD_LOCK_AGE_SECS = 5 * 24 * 60 * 60


def listing(root: Path) -> list[str]:
    """Every path under *root*, relative to it, sorted."""
    return sorted(str(path.relative_to(root)) for path in root.rglob('*'))


def seed_dead_session_dirs(root: Path) -> None:
    """``pytest-0`` holds a dead session's leftovers and lock; ``pytest-1..3``
    make it a cleanup candidate as soon as a new session adds ``pytest-4``, and
    ``garbage-seeded`` is swept unconditionally."""
    user_root = root / f'pytest-of-{getpass.getuser()}'
    (user_root / 'pytest-0' / 'leftover').mkdir(parents=True)
    lock = user_root / 'pytest-0' / '.lock'
    lock.write_text('')
    dead = time.time() - DEAD_LOCK_AGE_SECS
    os.utime(lock, (dead, dead))
    for n in (1, 2, 3):
        (user_root / f'pytest-{n}').mkdir()
    (user_root / 'garbage-seeded' / 'leftover').mkdir(parents=True)
