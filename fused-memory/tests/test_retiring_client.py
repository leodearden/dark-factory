"""A RetiringClient closes its client once retired and no holder still uses it."""

from __future__ import annotations

import pytest

from fused_memory.backends.retiring_client import RetiringClient


class _Closeable:
    def __init__(self, *, close_raises: bool = False) -> None:
        self.closes = 0
        self._close_raises = close_raises

    def close(self) -> None:
        self.closes += 1
        if self._close_raises:
            raise OSError('close failed')


def test_held_yields_the_wrapped_client_itself():
    client = _Closeable()
    with RetiringClient(client).held() as held:
        assert held is client


def test_retiring_an_unheld_client_closes_it_at_once():
    client = _Closeable()
    retiring = RetiringClient(client)
    retiring.retire()
    assert client.closes == 1
    assert retiring.retired
    retiring.retire()
    assert client.closes == 1


def test_retiring_a_held_client_closes_it_when_the_last_holder_lets_go():
    client = _Closeable()
    retiring = RetiringClient(client)
    with retiring.held():
        with retiring.held():
            retiring.retire()
            assert client.closes == 0
        assert client.closes == 0
    assert client.closes == 1


def test_a_holder_that_raises_still_lets_go():
    client = _Closeable()
    retiring = RetiringClient(client)
    failure = ValueError('the build failed')
    with pytest.raises(ValueError) as raised, retiring.held():
        raise failure
    assert raised.value is failure
    retiring.retire()
    assert client.closes == 1


def test_a_retired_client_is_never_held_again():
    retiring = RetiringClient(_Closeable())
    retiring.retire()
    with pytest.raises(RuntimeError, match='retired'), retiring.held():
        pass


def test_a_failing_close_does_not_escape_the_last_holder():
    client = _Closeable(close_raises=True)
    retiring = RetiringClient(client)
    with retiring.held():
        retiring.retire()
    assert client.closes == 1
