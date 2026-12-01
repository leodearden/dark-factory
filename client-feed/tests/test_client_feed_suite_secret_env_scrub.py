"""client-feed/tests binds ``shared.pytest_secret_env``: a test here sees no secret-named variable.

The behaviour itself is pinned in shared/tests/test_pytest_secret_env.py; this
file proves only that this root's conftest binding is live.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

PLANTED_SECRET = 'CLIENT_FEED_SUITE_SCRUB_PROBE_API_KEY'


@pytest.fixture(scope='module')
def planted_secret() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(PLANTED_SECRET, 'planted')
        yield


def test_a_secret_named_variable_set_before_a_client_feed_test_is_absent_inside_it(planted_secret: None) -> None:
    assert PLANTED_SECRET not in os.environ
