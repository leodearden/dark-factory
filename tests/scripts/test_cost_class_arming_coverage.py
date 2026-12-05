"""Every test root arms the cost-class plugin, and every pytest config registers its markers.

The test roots are DISCOVERED with the definition
``test_basetemp_git_isolation.py::_test_root_conftests`` uses, so a new member
cannot silently opt out. Each marker registration is a pointer to
``df_pytest_cost_class.py``, where the definition lives once.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from df_pytest_cost_class import COST_CLASS_MARKERS

REPO_ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.medium, pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)]

_ARMING = 'arm_cost_class_enforcement'
_PLUGIN_MODULE = 'df_pytest_cost_class'
_DEFINITION_POINTER = f'{_PLUGIN_MODULE}.py'


def _test_root_conftests() -> list[Path]:
    return sorted([REPO_ROOT / 'conftest.py', *REPO_ROOT.glob('*/tests/conftest.py')])


def _arming_defects(source: str) -> list[str]:
    tree = ast.parse(source)
    defects: list[str] = []
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == _PLUGIN_MODULE
        for alias in node.names
    }
    if _ARMING not in imported:
        defects.append(f'does not import {_ARMING} from {_PLUGIN_MODULE}')
    configures = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'pytest_configure'
    ]
    armed = any(
        isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == _ARMING
        and [ast.unparse(arg) for arg in call.args] == ['config']
        for configure in configures for call in ast.walk(configure)
    )
    if not armed:
        defects.append(f'pytest_configure does not call {_ARMING}(config)')
    return defects


def test_the_test_root_discovery_is_not_vacuous() -> None:
    roots = {path.relative_to(REPO_ROOT).as_posix() for path in _test_root_conftests()}
    assert {'conftest.py', 'orchestrator/tests/conftest.py', 'scripts/tests/conftest.py'} <= roots
    assert len(roots) >= 10


@pytest.mark.parametrize('conftest', _test_root_conftests(), ids=lambda path: path.relative_to(REPO_ROOT).as_posix())
def test_every_test_root_arms_cost_class_enforcement(conftest: Path) -> None:
    assert _arming_defects(conftest.read_text(encoding='utf-8')) == []


def test_a_mention_in_a_comment_does_not_count_as_arming() -> None:
    source = (
        f'# from {_PLUGIN_MODULE} import {_ARMING}\n'
        'def pytest_configure(config):\n'
        f'    pass  # {_ARMING}(config)\n'
    )
    assert _arming_defects(source) == [
        f'does not import {_ARMING} from {_PLUGIN_MODULE}',
        f'pytest_configure does not call {_ARMING}(config)',
    ]


def test_a_correctly_armed_conftest_has_no_defects() -> None:
    source = (
        f'from {_PLUGIN_MODULE} import {_ARMING}\n\n\n'
        'def pytest_configure(config):\n'
        f'    {_ARMING}(config)\n'
    )
    assert _arming_defects(source) == []


def _toml_list(path: Path, *keys: str) -> list[str]:
    found: object = tomllib.loads(path.read_text(encoding='utf-8'))
    for key in keys:
        found = found.get(key) if isinstance(found, dict) else None
    return [entry for entry in found if isinstance(entry, str)] if isinstance(found, list) else []


def _workspace_members() -> list[str]:
    return _toml_list(REPO_ROOT / 'pyproject.toml', 'tool', 'uv', 'workspace', 'members')


def _pytest_configs() -> list[Path]:
    return [REPO_ROOT / 'pyproject.toml', *(REPO_ROOT / member / 'pyproject.toml' for member in _workspace_members())]


def _marker_lines(pyproject: Path) -> dict[str, str]:
    lines = _toml_list(pyproject, 'tool', 'pytest', 'ini_options', 'markers')
    return {line.split(':', 1)[0].split('(', 1)[0].strip(): line for line in lines}


def test_the_member_list_is_not_vacuous() -> None:
    assert {'orchestrator', 'fused-memory', 'shared', 'client-feed'} <= set(_workspace_members())


@pytest.mark.parametrize('pyproject', _pytest_configs(), ids=lambda path: path.relative_to(REPO_ROOT).as_posix())
def test_every_pytest_config_registers_each_cost_class_marker_as_a_pointer(pyproject: Path) -> None:
    lines = _marker_lines(pyproject)
    missing = sorted(set(COST_CLASS_MARKERS) - set(lines))
    assert missing == [], f'{pyproject} does not register {missing}'
    not_pointers = sorted(name for name in COST_CLASS_MARKERS if _DEFINITION_POINTER not in lines[name])
    assert not_pointers == [], f'{pyproject}: these entries do not point at {_DEFINITION_POINTER}: {not_pointers}'
