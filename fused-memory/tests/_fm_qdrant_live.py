"""What a test needs to reach a live Qdrant: URL, reachability gate, and
collection (re)create/read barriers.

Lives outside conftest.py, imported by name, under the convention stated in
_fm_helpers' module docstring.
"""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _fm_polling import poll_until, poll_until_sync

if TYPE_CHECKING:
    from qdrant_client.http.exceptions import ResponseHandlingException

# ---------------------------------------------------------------------------
# Shared Qdrant test scaffolding (task 2277)
# ---------------------------------------------------------------------------
#
# De-duplicates the _qdrant_available()/QDRANT_URL/skip-marker trio that was
# previously copy-pasted verbatim in test_recon_dedup_premise.py and
# test_mem0_qdrant_integration.py (flagged by esc-2221-26).
# ---------------------------------------------------------------------------

QDRANT_URL = 'http://localhost:6333'

#: The mem0 collection_prefix whose collections scripts/cleanup_test_collections.py reaps.
#: Its PREFIX is this value plus Scope.mem0_collection_name's '_' separator, so check names with assert_reapable.
EPHEMERAL_COLLECTION_PREFIX = '_test_mem0_qdrant_integration'

_COLLECTION_REAPER_SCRIPT = (
    Path(__file__).resolve().parent.parent / 'scripts' / 'cleanup_test_collections.py'
)

#: Seconds an abandoned collection meta-op may take to show its effect (task 10599).
META_OP_SETTLE_TIMEOUT_S = 15.0


def _qdrant_available() -> bool:
    """Probe whether a Qdrant instance is reachable at QDRANT_URL.

    Imports QdrantClient lazily (rather than at module scope) so that
    importing this module never charges its importer for qdrant_client, and
    so tests can deterministically patch ``qdrant_client.QdrantClient``.
    """
    from qdrant_client import QdrantClient

    try:
        client = QdrantClient(url=QDRANT_URL, timeout=2)
    except Exception:
        return False

    try:
        client.get_collections()
        return True
    except Exception:
        return False
    finally:
        with contextlib.suppress(Exception):
            client.close()


def qdrant_skipif(reason: str = 'Qdrant not reachable'):
    """Return a ``pytest.mark.skipif`` marker gated on `_qdrant_available()`.

    A factory rather than a module-level marker constant: a constant would
    freeze whatever the probe reported when this module was first imported.
    Calling this from a module's ``pytestmark`` instead defers the probe to
    that module's own collection time — identical timing to each file's
    previous local copy.
    """
    return pytest.mark.skipif(not _qdrant_available(), reason=reason)


def assert_reapable(collection_name: str) -> None:
    """Fail unless scripts/cleanup_test_collections.py would delete *collection_name*.

    Loads the reaper under the sys.modules key conftest.py's lease fixture
    uses. ``_fm_helpers`` is imported lazily, so importing this module never
    charges its importer for that module's dependencies.
    """
    from _fm_helpers import load_script_module

    reaper = load_script_module(_COLLECTION_REAPER_SCRIPT, mod_name='cleanup_test_collections')
    assert collection_name.startswith(reaper.PREFIXES), (
        f'{collection_name!r} is not reapable by scripts/cleanup_test_collections.py '
        f'(PREFIXES={reaper.PREFIXES!r})'
    )


@dataclass(frozen=True)
class _SettleCheck:
    """One read of a collection after an abandoned meta-op: whether its effect shows, and what was seen."""

    settled: bool
    seen: str


def _unanswered(exc: 'ResponseHandlingException') -> bool:
    """Whether the server has the request *exc* abandoned and left it unanswered past the client's timeout."""
    import httpx

    return isinstance(exc.source, httpx.ReadTimeout)


def _cause(exc: 'ResponseHandlingException') -> str:
    """The transport failure underneath *exc*, as 'Type: message'."""
    return f'{type(exc.source).__name__}: {exc.source}'


def _run_meta_op(
    request: Callable[[], Any],
    *,
    check: Callable[[], _SettleCheck],
    describe: str,
    expected: str,
    timeout: float,
) -> None:
    """Send one collection meta-op; if its answer is abandoned on a read timeout, wait for *check* to settle.

    A read timeout means the server has the request and may still be applying
    it, so the outcome is judged by the observed state, never by re-sending.
    A state read the server leaves unanswered past the client's timeout is no
    evidence about that state, so it counts as not yet settled; nothing is
    re-sent. A wait that times out names the state its last check saw. Every
    other failure propagates unchanged.
    """
    from qdrant_client.http.exceptions import ResponseHandlingException

    try:
        request()
    except ResponseHandlingException as exc:
        if not _unanswered(exc):
            raise
        last_seen = ''

        def settled() -> bool:
            nonlocal last_seen
            try:
                observed = check()
            except ResponseHandlingException as err:
                if not _unanswered(err):
                    raise
                observed = _SettleCheck(settled=False, seen=f'no answer to the state read ({_cause(err)})')
            last_seen = observed.seen
            return observed.settled

        try:
            poll_until_sync(settled, timeout=timeout, interval=0.05)
        except AssertionError:
            raise AssertionError(
                f'{describe}: the client stopped waiting for the answer ({_cause(exc)}), and the '
                f'collection was not {expected} {timeout}s later; last seen: {last_seen}'
            ) from exc


def _check_writable_and_empty(client: Any, collection_name: str) -> _SettleCheck:
    """Settled once every local shard of *collection_name* is Active and it holds no points; a 404 reads as not yet.

    Qdrant lists and counts a collection whose create is still running while
    its shard is Initializing, and a write then answers 500.
    """
    from qdrant_client.http.exceptions import UnexpectedResponse
    from qdrant_client.models import ReplicaState

    try:
        shards = client.collection_cluster_info(collection_name).local_shards
        if not shards:
            return _SettleCheck(settled=False, seen='no local shards')
        if any(shard.state != ReplicaState.ACTIVE for shard in shards):
            states = ', '.join(shard.state.value for shard in shards)
            return _SettleCheck(settled=False, seen=f'local shard states [{states}]')
        points = client.count(collection_name, exact=True).count
        return _SettleCheck(settled=points == 0, seen=f'every local shard Active, {points} points')
    except UnexpectedResponse as exc:
        if getattr(exc, 'status_code', None) != 404:
            raise
        return _SettleCheck(settled=False, seen='absent')


def _check_absent(client: Any, collection_name: str) -> _SettleCheck:
    present = client.collection_exists(collection_name)
    return _SettleCheck(settled=not present, seen='present' if present else 'absent')


def _may_exist(client: Any, collection_name: str) -> bool:
    """False only when the server answers that *collection_name* is absent; a check it leaves unanswered may hide a present one."""
    from qdrant_client.http.exceptions import ResponseHandlingException

    try:
        return client.collection_exists(collection_name)
    except ResponseHandlingException as exc:
        if not _unanswered(exc):
            raise
        return True


def _create_collection(
    client: Any, collection_name: str, vectors_config: Any, *, settle_timeout: float,
) -> None:
    _run_meta_op(
        lambda: client.create_collection(
            collection_name=collection_name, vectors_config=vectors_config,
        ),
        check=lambda: _check_writable_and_empty(client, collection_name),
        describe=f'create of collection {collection_name!r}',
        expected='present, with every local shard Active, and empty',
        timeout=settle_timeout,
    )


def _delete_collection(client: Any, collection_name: str, *, settle_timeout: float) -> None:
    _run_meta_op(
        lambda: client.delete_collection(collection_name),
        check=lambda: _check_absent(client, collection_name),
        describe=f'delete of collection {collection_name!r}',
        expected='absent',
        timeout=settle_timeout,
    )


def ensure_fresh_collection(
    client: Any,
    collection_name: str,
    *,
    size: int,
    distance: Any = None,
    settle_timeout: float = META_OP_SETTLE_TIMEOUT_S,
) -> None:
    """Idempotently (re)create *collection_name* as an empty size-*size* collection.

    Replaces the fragile ``delete_collection(suppressed) + create_collection``
    pair each integration fixture rolled by hand. Under ``-n auto`` xdist load,
    a prior run's teardown can be swallowed (or a concurrent worker can win the
    create race), leaving a stale collection behind that ``collection_exists()``
    may still report absent — so a naive create then 409-conflicts and fails the
    next run. This helper self-heals that case: if the create raises a 409
    ``UnexpectedResponse`` it deletes the stale collection and creates once more.
    Any other ``UnexpectedResponse`` (e.g. a genuine 500) is re-raised — fail
    loud, no retry. A create or delete whose answer the client abandons on a
    read timeout is judged by whether the collection appears with every local
    shard Active and empty, or disappears, within *settle_timeout*; a state
    read left unanswered the same way reads as not yet. An existence check left
    unanswered the same way is no evidence the collection is absent, so it is
    deleted first; deleting an absent collection is a no-op. An abandoned create cannot tell its
    own collection from a stale one whose 409 it never read, so one that
    appears holding points fails rather than passing as fresh.

    Imports ``VectorParams``/``Distance``/``UnexpectedResponse`` lazily inside
    the body, mirroring ``_qdrant_available``'s convention (see its docstring):
    a module-scope qdrant import would charge every importing module for
    qdrant_client and break tests that monkeypatch ``qdrant_client.QdrantClient``.

    Args:
        client: A ``qdrant_client.QdrantClient`` (or test double) exposing
            ``collection_exists`` / ``delete_collection`` / ``create_collection``
            / ``collection_cluster_info`` / ``count``.
        collection_name: The collection to (re)create.
        size: Vector dimensionality for the new collection.
        distance: Optional ``qdrant_client.models.Distance``; defaults to
            ``Distance.COSINE`` when None.
        settle_timeout: Seconds to wait for an abandoned meta-op's effect.
    """
    from qdrant_client.http.exceptions import UnexpectedResponse
    from qdrant_client.models import Distance, VectorParams

    vectors_config = VectorParams(size=size, distance=distance or Distance.COSINE)

    if _may_exist(client, collection_name):
        _delete_collection(client, collection_name, settle_timeout=settle_timeout)
    try:
        _create_collection(
            client, collection_name, vectors_config, settle_timeout=settle_timeout,
        )
    except UnexpectedResponse as exc:
        if getattr(exc, 'status_code', None) != 409:
            raise
        # Stale collection survived a swallowed teardown / lost create race:
        # delete it and create once more rather than propagating the conflict.
        _delete_collection(client, collection_name, settle_timeout=settle_timeout)
        _create_collection(
            client, collection_name, vectors_config, settle_timeout=settle_timeout,
        )


async def collection_vector_size(
    client: Any,
    collection: str,
    *,
    timeout: float = 15.0,
    interval: float = 0.05,
) -> int:
    """Read *collection*'s vector dimension, tolerating the transient-404 read race.

    Under ``-n auto`` xdist load a collection created moments earlier can
    transiently 404 (or the HTTP layer can raise ``ResponseHandlingException``)
    before it is durably readable, so a single naive ``get_collection`` flakes.
    This wraps the read in the shared :func:`poll_until` engine so the
    transient window becomes a bounded retry: a 404 ``UnexpectedResponse`` or a
    ``ResponseHandlingException`` maps to "keep polling", while any other
    ``UnexpectedResponse`` (e.g. a genuine 500) is re-raised immediately —
    fail loud, no retry. A collection that never becomes readable surfaces as
    the usual :func:`poll_until` ``AssertionError`` at the deadline.

    Imports the qdrant symbols lazily inside the body, mirroring
    :func:`_qdrant_available` / :func:`ensure_fresh_collection` (see their
    docstrings) so importing this module never pulls in qdrant_client.

    Args:
        client: A ``qdrant_client.QdrantClient`` (or test double) exposing
            ``get_collection``.
        collection: The collection to read.
        timeout: Seconds to keep retrying the transient-404 window before
            raising. Defaults to 15s — generous enough to absorb host CPU
            oversubscription while still catching a genuinely-missing collection.
        interval: Seconds to sleep between probes. Defaults to 0.05s.

    Returns:
        The collection's single-vector dimensionality.

    Raises:
        AssertionError: the collection never became readable within *timeout*.
        qdrant_client.http.exceptions.UnexpectedResponse: a non-404 server
            error on the read (surfaced immediately, not retried).
    """
    from qdrant_client.http.exceptions import (
        ResponseHandlingException,
        UnexpectedResponse,
    )
    from qdrant_client.models import VectorParams

    def _probe():
        try:
            return client.get_collection(collection)
        except UnexpectedResponse as exc:
            if getattr(exc, 'status_code', None) == 404:
                return None  # transient: not yet durably visible — keep polling
            raise  # genuine server error — fail loud, no retry
        except ResponseHandlingException:
            return None  # transient HTTP-layer hiccup — keep polling

    info = await poll_until(
        _probe,
        timeout=timeout,
        interval=interval,
        message=f'collection {collection!r} not readable within {timeout}s',
    )
    vectors = info.config.params.vectors
    assert isinstance(vectors, VectorParams), (
        f'collection {collection!r} vectors config is not a single VectorParams: {vectors!r}'
    )
    return vectors.size
