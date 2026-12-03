"""A client that, once retired, is closed only when its last holder lets go.

Closing a client while another thread is blocked on one of its sockets can
stall that thread until its socket timeout (task 12517,
fused-memory/tests/test_mem0_vector_store_client.py). It is used only on the
thread that wrapped the client, and refuses any other, so no lock is needed.
"""

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Generic, Protocol, TypeVar

logger = logging.getLogger(__name__)


class SupportsClose(Protocol):
    def close(self) -> None: ...


C = TypeVar('C', bound=SupportsClose)


class RetiringClient(Generic[C]):
    """Wraps *client* so :meth:`retire` defers its close until no :meth:`held` block still uses it."""

    def __init__(self, client: C) -> None:
        self._client = client
        self._holders = 0
        self._retired = False
        self._owner_thread = threading.get_ident()

    @property
    def retired(self) -> bool:
        return self._retired

    @contextmanager
    def held(self) -> Iterator[C]:
        """Yield the client, keeping it open until this block exits; refused once retired."""
        self._require_owner_thread()
        if self._retired:
            raise RuntimeError(f'{self._client!r} is retired and may not be held again')
        self._holders += 1
        try:
            yield self._client
        finally:
            self._holders -= 1
            if self._retired and self._holders == 0:
                self._close()

    def retire(self) -> None:
        """Refuse new holders, and close the client now if none still holds it."""
        self._require_owner_thread()
        if self._retired:
            return
        self._retired = True
        if self._holders == 0:
            self._close()

    def _require_owner_thread(self) -> None:
        caller = threading.get_ident()
        if caller != self._owner_thread:
            raise RuntimeError(
                f'{self._client!r} is used only on thread {self._owner_thread}, '
                f'the one that wrapped it; refused on thread {caller}'
            )

    def _close(self) -> None:
        try:
            self._client.close()
        except Exception as exc:
            logger.warning('Closing retired client %r failed: %r', self._client, exc)
