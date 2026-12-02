"""Probe-shaped ZCode values, shared by the zcode backend and invoke tests.

The shapes follow plans/zcode-harness-probe-2026-11.md. Each builder returns
a fresh value, so no test can mutate another's copy.
"""

from __future__ import annotations

from typing import Any

BASE_URL = 'https://api.z.ai/api/anthropic'


def measured_output() -> dict[str, Any]:
    """The ``--output-format json`` object of one successful run."""
    return {
        'sessionId': 'sess-123',
        'traceId': 'trace-1',
        'turnId': 'turn-1',
        'response': 'probe complete',
        'usage': {
            'source': 'provider',
            'modelRequestCount': 2,
            'inputTokens': 1000,
            'outputTokens': 50,
            'totalTokens': 1050,
            'cacheReadTokens': 300,
            'cacheWriteTokens': 100,
            'reasoningTokens': 0,
        },
        'eventCount': 12,
        'projection': {'status': 'completed', 'turnCount': 1},
    }


def refused_stderr(status: int = 429) -> str:
    """The stderr tail of a run the provider refused (exit 1, empty stdout).

    An excerpt of the measured Z.ai dump in
    /tmp/gate-8939/cell-zcode-20261113-retry.log, with its status swappable.
    """
    return (
        "    'request-id': '2026111318183197e9e68bf57f4d46',\n"
        "    'retry-after': '9827',\n"
        "    server: 'ESA',\n"
        "    'x-site-cache-status': 'DYNAMIC'\n"
        '  },\n'
        f'  responseStatus: {status},\n'
        '  statusCode: undefined\n'
        '}\n'
        'Error: Turn execution failed (traceId: 0d7110fd-887e-4e63-837a-7efac0dcb30e)\n'
    )
