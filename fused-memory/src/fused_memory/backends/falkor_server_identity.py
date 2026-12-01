"""Which FalkorDB server process is running, read live from INFO server and never set (task 7797)."""

from dataclasses import dataclass
from typing import Any, Protocol


class _RedisInfoReads(Protocol):
    def info(self, section: str) -> Any: ...


class FalkorInfoReads(Protocol):
    """The one read this module issues: INFO server on the client's connection."""

    @property
    def connection(self) -> _RedisInfoReads: ...


@dataclass(frozen=True)
class FalkorServerIdentity:
    run_id: str
    uptime_seconds: int


async def read_falkor_server_identity(client: FalkorInfoReads) -> FalkorServerIdentity:
    info = await client.connection.info('server')
    return FalkorServerIdentity(str(info['run_id']), int(info['uptime_in_seconds']))
