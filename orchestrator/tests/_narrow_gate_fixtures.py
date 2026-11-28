"""A registered module whose whole-tree guard family gives the narrow merge gate a command to run (task 5411)."""
from __future__ import annotations

from typing import Any

import yaml

from orchestrator.narrow_gate_plan import NarrowGateDecision
from orchestrator.verify import VerifyResult

GUARD = 'pkg/tests/test_guard.py'
SOURCE = 'pkg/src/pkg/mod.py'
GUARD_SOURCE = (
    'import pytest\n'
    'from _orch_helpers import WHOLE_TREE_SCAN_TEST_TIMEOUT\n'
    'pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)\n'
)
REGISTERED_MODULE: dict[str, str] = {
    'pkg/orchestrator.yaml': yaml.safe_dump({
        'test_command': 'cd pkg && uv run pytest',
        'lint_command': 'cd pkg && uv run ruff check',
        'type_check_command': 'cd pkg && uv run pyright',
    }),
    SOURCE: '"""Module."""\nx = 1\n',
    GUARD: GUARD_SOURCE,
    'pkg/tests/test_plain.py': 'def test_plain():\n    pass\n',
}


class NarrowGateRecorder:
    """A scoped verify that records the narrow decision it was handed and answers as the executor would.

    A workspace-forced verify runs the full gate before any narrow plan is reached.
    The verdict is *passed* with *summary*, so a test can make the narrow check red.
    """

    def __init__(self, *, passed: bool = True, summary: str = 'ok') -> None:
        self.decisions: list[NarrowGateDecision | None] = []
        self.trivial = False
        self.passed = passed
        self.summary = summary

    async def __call__(self, *_args: Any, **options: Any) -> VerifyResult:
        decision = options.get('narrow_gate')
        self.decisions.append(decision)
        ran = None if decision is None or options.get('force_workspace') else decision.resolution
        return VerifyResult(
            passed=self.passed, test_output='', lint_output='', type_output='', summary=self.summary,
            failing_test_ids=[], skipped_test_ids=[], trivial=self.trivial, narrow_gate=ran,
        )
