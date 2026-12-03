"""fused-memory/scripts/_falkordb_soak_common.py: what the FalkorDB soak scripts share (task 12459).

Unit tests only: the production refusal, the server-version read over a
connection double answering in the reply shapes measured on private 4.18.0 and
6.2.1-redis containers on 2026-12-02, and the plan-operator listing.
"""

from pathlib import Path

import pytest
from _fm_helpers import load_script_module
from falkordb.execution_plan import ExecutionPlan

from fused_memory.config.falkordb_endpoints import ProductionFalkorDBTarget

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / '_falkordb_soak_common.py'
_mod = load_script_module(SCRIPT_PATH, mod_name='_falkordb_soak_common')


class TestRequireSoakEndpoint:
    @pytest.mark.parametrize('host', ['localhost', '127.0.0.1', '::1'])
    def test_production_raises_the_shared_production_error(self, host: str) -> None:
        with pytest.raises(ProductionFalkorDBTarget, match='private soak containers'):
            _mod.require_soak_endpoint(host, 6379)

    def test_a_private_loopback_port_is_accepted(self) -> None:
        endpoint = _mod.require_soak_endpoint('127.0.0.1', 32771)

        assert (endpoint.host, endpoint.port) == ('127.0.0.1', 32771)


class FakeConnection:
    def __init__(self, modules: list[dict]) -> None:
        self.modules = modules

    async def info(self, section: str) -> dict:
        assert section == 'server'
        return {'redis_version': b'8.10.2', 'run_id': 'bcda7998822c', 'uptime_in_seconds': 10}

    async def module_list(self) -> list[dict]:
        return self.modules


class FakeClient:
    def __init__(self, modules: list[dict]) -> None:
        self.connection = FakeConnection(modules)


class TestReadServerVersions:
    @pytest.mark.asyncio
    async def test_redis_and_graph_module_versions(self) -> None:
        client = FakeClient([{'name': b'vectorset', 'ver': 1}, {'name': b'graph', 'ver': 60201}])

        versions = await _mod.read_server_versions(client)

        assert (versions.redis_version, versions.graph_module_version) == ('8.10.2', 60201)

    @pytest.mark.asyncio
    async def test_a_server_without_the_graph_module_has_no_module_version(self) -> None:
        versions = await _mod.read_server_versions(FakeClient([{'name': 'vectorset', 'ver': 1}]))

        assert versions.graph_module_version is None


class TestPlanOperators:
    def test_operators_are_listed_depth_first_with_their_arguments(self) -> None:
        plan = ExecutionPlan([
            'Results',
            '    Project',
            '        Apply',
            '            Node By Index Scan | (n:Entity)',
            '            Conditional Traverse | (n)-[e:RELATES_TO]->(m)',
            '                Argument',
        ])

        assert _mod.plan_operators(plan) == (
            'Results',
            'Project',
            'Apply',
            'Node By Index Scan | (n:Entity)',
            'Conditional Traverse | (n)-[e:RELATES_TO]->(m)',
            'Argument',
        )
