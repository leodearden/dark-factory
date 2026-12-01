"""Keeping a test that drives the T3 lane against :mod:`_fake_t3_server` off the workstation's real T3.

Two things can reach the real one: a ``t3`` binary on PATH, which a self-pair
runs, and ``$T3CODE_HOME/userdata/server-runtime.json``, whose origin every
connect reads. :func:`path_without_t3` removes the first;
:func:`write_server_runtime` writes the second, naming the fake server or
:data:`_fake_t3_server.DEAD_ORIGIN`. It lives beside ``_fake_t3_server.py`` in
``cross_suite_helpers/`` for the reason that module's docstring gives.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from _fake_t3_server import DEAD_ORIGIN

SERVER_RUNTIME_JSON: dict[str, Any] = {
    'version': 1,
    'pid': 881190,
    'port': 1,
    'origin': DEAD_ORIGIN,
    'startedAt': '2026-10-23T09:09:43.139Z',
    'serviceManaged': True,
    'serverVersion': '0.1.6',
}
"""``server-runtime.json`` as the live server writes it, but naming an origin
nothing answers: a test that never points it at its fake fails as
descriptor-unreachable instead of reaching the workstation's real T3 on :3773."""


def path_without_t3() -> str:
    """PATH minus every directory holding a ``t3``, so a self-pair never reaches the workstation's real one."""
    dirs = os.environ.get('PATH', '').split(os.pathsep)
    return os.pathsep.join(d for d in dirs if d and not (Path(d) / 't3').exists())


def write_server_runtime(t3_home: Path, **fields: object) -> None:
    """Write ``<t3_home>/userdata/server-runtime.json``: :data:`SERVER_RUNTIME_JSON` with *fields* overriding it."""
    userdata = t3_home / 'userdata'
    userdata.mkdir(parents=True, exist_ok=True)
    (userdata / 'server-runtime.json').write_text(json.dumps({**SERVER_RUNTIME_JSON, **fields}))
