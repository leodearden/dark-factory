"""The autouse ``scrub_secret_env`` fixture: every test in a binding root starts with no secret-named variable.

Test fakes dump ``os.environ`` into the pytest basetemp, which
scripts/transcript_secret_sweep.py sweeps (task 10987), so a real credential
inherited by the test process ends up on disk. A test that needs a credential
sets a synthetic one in its own body.

The deletions are recorded on the test's own ``monkeypatch``, so its teardown
restores them in order after the test's own ``setenv`` calls. The cost is that
a test calling ``monkeypatch.undo()`` gets the inherited credentials back for
the rest of its body.

A root binds the fixture with
``from shared.pytest_secret_env import scrub_secret_env as scrub_secret_env``
in its tests/conftest.py. Which test roots must bind it, and which are exempt
and why, is enforced by
``tests/repo_guards/test_secret_env_scrub_coverage.py::EXEMPT_ROOTS``.
"""

from __future__ import annotations

import os

import pytest

from shared.secret_env import is_secret_env_name

__all__ = ['scrub_secret_env']


@pytest.fixture(autouse=True)
def scrub_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [name for name in os.environ if is_secret_env_name(name)]:
        monkeypatch.delenv(name)
