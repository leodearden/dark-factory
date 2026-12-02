"""Every fused-memory-package MCP server's instructions reach the agent whole.

Claude Code keeps only the first ``CLIENT_INSTRUCTIONS_CAP`` characters of a
server's ``instructions``; anything past that is silently cut. So the length
that matters is the length a connecting client is SERVED, and these tests read
it off a real in-memory MCP handshake rather than off a Python constant. A
server built with different instructions from the ones a test greps is then
still measured by what it actually sends.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import AsyncMock

import pytest
from fastmcp import Client
from mcp.server.fastmcp import FastMCP
from shared.mcp_server_instructions import CLIENT_INSTRUCTIONS_CAP

from fused_memory.server.recon_report import ReconReportState, create_recon_report_server
from fused_memory.server.tools import create_mcp_server


def _recon_report_server() -> FastMCP:
    return create_recon_report_server(ReconReportState(ttl_seconds=300, clock=lambda: 0.0))


def _fused_memory_server() -> FastMCP:
    return create_mcp_server(AsyncMock())


async def served_instructions(build_server: Callable[[], FastMCP]) -> str | None:
    """The instructions a client receives at initialize."""
    async with Client(build_server()) as client:
        assert client.initialize_result is not None, 'the MCP handshake did not complete'
        return client.initialize_result.instructions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('server_name', 'build_server'),
    [
        pytest.param('recon-report', _recon_report_server, id='recon-report'),
        pytest.param('fused-memory', _fused_memory_server, id='fused-memory'),
    ],
)
async def test_served_instructions_fit_the_client_cap(server_name, build_server):
    instructions = await served_instructions(build_server)

    assert isinstance(instructions, str) and instructions, (
        f'the {server_name} server sends no MCP instructions'
    )
    assert len(instructions) <= CLIENT_INSTRUCTIONS_CAP, (
        f'the {server_name} server serves {len(instructions)} chars of '
        f'instructions, over the client cap of {CLIENT_INSTRUCTIONS_CAP}; text '
        'past the cap never reaches the agent. Per-tool detail belongs in the '
        "tool's own description or in the stage prompt."
    )
