"""server/background_loops.py sits below server/main.py: importing it never loads main."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from shared.testing_own_time import run_on_own_time
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

_IMPORT_PROBE_BUDGET_S = 120.0


def test_background_loops_imports_nothing_from_the_composition_root():
    """Importing background_loops must leave ``fused_memory.server.main`` unloaded.

    Probed in a FRESH interpreter, because this test process may already have
    imported main, so an in-process ``sys.modules`` check would pass vacuously.
    The ``collect_checkpoint_targets`` round trip keeps the probe from passing
    if the import ever stops resolving. Prepending this tree's ``src`` to
    PYTHONPATH pins the probe to it, as in
    ``tests/reconciliation/test_status_snapshot_extraction.py::test_extraction_module_imports_nothing_from_the_sweep``.
    """
    tree_under_test_src = Path(__file__).resolve().parents[1] / 'src'
    probe = (
        'import sys; '
        'import fused_memory.server.background_loops as loops; '
        "assert 'fused_memory.server.main' not in sys.modules; "
        'assert loops.collect_checkpoint_targets('
        'taskmaster=None, recon_journal=None, event_buffer=None, '
        'ticket_store=None, write_journal=None, memory_service=None) == []'
    )
    result = run_on_own_time(
        [sys.executable, '-c', probe],
        budget=_IMPORT_PROBE_BUDGET_S,
        env={
            **os.environ,
            'PYTHONPATH': f'{tree_under_test_src}{os.pathsep}'
            + os.environ.get('PYTHONPATH', ''),
        },
    )
    assert result.returncode == 0, result.stderr
