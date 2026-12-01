"""Load fused-memory's private test helpers into a scripts/tests suite.

fused-memory/tests is not on this suite's sys.path, so a helper there (say
``_auto_consolidation_fakes``) is loaded from its file. It is registered in
``sys.modules`` under its bare name, because the helpers import one another by
that name; a helper already registered from the same file is reused rather
than executed twice.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

FUSED_MEMORY_TESTS = Path(__file__).resolve().parents[2] / 'fused-memory' / 'tests'


def load_fused_memory_test_helper(name: str) -> ModuleType:
    """The module ``fused-memory/tests/<name>.py``, registered as *name*."""
    path = FUSED_MEMORY_TESTS / f'{name}.py'
    loaded = sys.modules.get(name)
    if loaded is not None and getattr(loaded, '__file__', None) == str(path):
        return loaded
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
