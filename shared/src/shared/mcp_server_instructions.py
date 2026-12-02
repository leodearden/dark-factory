"""How much of an MCP server's ``instructions`` Claude Code delivers to the agent.

The CLI keeps only the first ``CLIENT_INSTRUCTIONS_CAP`` characters of a
server's ``instructions`` and appends ``… [truncated]``. Measured on CLI
2.1.333 (2026-12-02): it computes
``CLAUDE_CODE_MAX_MCP_DESCRIPTION_LENGTH ?? 4096``, and a dispatched session's
fused-memory block was cut at exactly char 4096.

This is the one home of the figure. On a CLI upgrade, re-measure by comparing
a session's MCP-instructions block with the text the server serves.
"""

from __future__ import annotations

CLIENT_INSTRUCTIONS_CAP = 4096
