"""What the fused-memory FalkorDB soak scripts share (task 12459).

falkordb_soak_census.py, falkordb_soak_shapes.py and falkordb_soak_workload.py
each import this module and never one another: the production refusal every
entry point applies before it connects, the client it then connects with, the
server's versions, and the operator listing of an EXPLAIN plan.

A script imports this module beside itself::

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _falkordb_soak_common import ...
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from falkordb.asyncio import FalkorDB

from fused_memory.config.falkordb_endpoints import (
    FalkorEndpoint,
    ProductionFalkorDBTarget,
    is_production_falkordb,
)

EXIT_REFUSED = 2
GRAPH_MODULE_NAME = 'graph'
COUNT_READ_TIMEOUT_MS = 300_000


def require_soak_endpoint(host: str, port: int) -> FalkorEndpoint:
    endpoint = FalkorEndpoint(host, port)
    if is_production_falkordb(endpoint):
        raise ProductionFalkorDBTarget(
            f'{endpoint.uri} is the production FalkorDB; the soak tools act only on private soak containers'
        )
    return endpoint


def open_client(endpoint: FalkorEndpoint) -> FalkorDB:
    return FalkorDB(host=endpoint.host, port=endpoint.port)


@dataclass(frozen=True)
class ServerVersions:
    redis_version: str
    graph_module_version: int | None


async def read_server_versions(client: Any) -> ServerVersions:
    """The Redis version from INFO server and the graph module's from MODULE LIST (None when it is not loaded)."""
    info = await client.connection.info('server')
    modules = await client.connection.module_list()
    graph_module = next((module for module in modules if text(module['name']) == GRAPH_MODULE_NAME), None)
    return ServerVersions(text(info['redis_version']),
                          int(graph_module['ver']) if graph_module is not None else None)


def plan_operators(plan: Any) -> tuple[str, ...]:
    """The plan's operators, depth first, each as ``name`` or ``name | args`` as FalkorDB printed it."""
    names: list[str] = []
    pending = [plan.structured_plan]
    while pending:
        operation = pending.pop()
        names.append(operation.name if not operation.args else f'{operation.name} | {operation.args}')
        pending.extend(reversed(operation.children))
    return tuple(names)


def text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)
