"""The read-only INFO server read that names the running FalkorDB server process (task 7797).

No FalkorDB I/O: the client is a fake whose connection answers ``info`` and
records every call. It has no ``config_set`` or other command, so anything but
the one read raises rather than passing unnoticed.
"""

import dataclasses
from unittest.mock import MagicMock

import pytest
from redis.exceptions import BusyLoadingError

from fused_memory.backends.falkor_server_identity import (
    FalkorServerIdentity,
    read_falkor_server_identity,
)
from fused_memory.backends.graphiti_client import GraphitiBackend

_SERVER_INFO = {'run_id': 'abc123', 'uptime_in_seconds': 42, 'redis_version': '7.4.2'}


class _FakeInfoConnection:
    def __init__(self, calls: list[tuple[str, str]], error: Exception | None):
        self._calls = calls
        self._error = error

    async def info(self, section: str) -> dict[str, object]:
        self._calls.append(('INFO', section))
        if self._error is not None:
            raise self._error
        return dict(_SERVER_INFO)


class _FakeFalkorClient:
    def __init__(self, *, error: Exception | None = None):
        self.calls: list[tuple[str, str]] = []
        self.connection = _FakeInfoConnection(self.calls, error)


@pytest.mark.asyncio
async def test_the_identity_is_the_servers_run_id_and_uptime():
    identity = await read_falkor_server_identity(_FakeFalkorClient())

    assert identity == FalkorServerIdentity(run_id='abc123', uptime_seconds=42)


@pytest.mark.asyncio
async def test_the_only_command_sent_is_info_server():
    client = _FakeFalkorClient()

    await read_falkor_server_identity(client)

    assert client.calls == [('INFO', 'server')]


@pytest.mark.asyncio
async def test_a_failed_read_propagates_unchanged():
    loading = BusyLoadingError('Redis is loading the dataset in memory')

    with pytest.raises(BusyLoadingError) as raised:
        await read_falkor_server_identity(_FakeFalkorClient(error=loading))

    assert raised.value is loading


def test_the_identity_is_frozen():
    identity = FalkorServerIdentity(run_id='abc123', uptime_seconds=42)

    for field in dataclasses.fields(identity):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(identity, field.name, None)


@pytest.mark.asyncio
async def test_the_backend_reads_the_identity_over_its_driver_client(mock_config):
    client = _FakeFalkorClient()
    driver = MagicMock()
    driver.client = client
    backend = GraphitiBackend.with_driver(mock_config, driver, registered_graph_ids=())

    identity = await backend.read_server_identity()

    assert identity == FalkorServerIdentity(run_id='abc123', uptime_seconds=42)
    assert client.calls == [('INFO', 'server')]


@pytest.mark.asyncio
async def test_the_backend_refuses_before_a_driver_is_attached(mock_config):
    backend = GraphitiBackend(mock_config, registered_graph_ids=())

    with pytest.raises(RuntimeError):
        await backend.read_server_identity()
