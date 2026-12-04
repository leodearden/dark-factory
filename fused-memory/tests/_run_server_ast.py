"""The parsed ``run_server`` of ``fused_memory.server.main``, for the wiring tests that assert over it.

Several tests check how ``run_server`` spawns, awaits and tears down its
collaborators. They read the function from the source file the import system
resolves, without importing ``server.main``. Locating it lives here once, so
moving ``run_server`` touches one file.

Lives outside conftest.py for the reason ``_ast_guard`` does: a uniquely
named module avoids the ``sys.modules['conftest']`` collision between
subprojects.
"""

import ast
import importlib.util
import pathlib

from _ast_guard import parse_python_module

_MAIN_MODULE = 'fused_memory.server.main'


def run_server_ast() -> ast.AsyncFunctionDef:
    """Return the one ``async def run_server`` in ``fused_memory.server.main``'s source."""
    spec = importlib.util.find_spec(_MAIN_MODULE)
    assert spec is not None and spec.origin is not None, f'{_MAIN_MODULE} not found'
    path = pathlib.Path(spec.origin).resolve()
    found = [
        node for node in ast.walk(parse_python_module(path))
        if isinstance(node, ast.AsyncFunctionDef) and node.name == 'run_server'
    ]
    assert len(found) == 1, f'expected one async run_server in {path}, found {len(found)}'
    return found[0]
