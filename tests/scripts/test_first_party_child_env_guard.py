"""Every test that spawns ``sys.executable`` to run a workspace package, or code the guard cannot read in full, passes an explicit env.

A fresh interpreter gets none of the conftest ``sys.path`` inserts. From a
repo-root cwd it can bind a member directory as a namespace package, and on
another checkout's venv it imports THAT checkout's code. Task 6932 closes the
class with ``df_pytest_child_env.workspace_child_env``; this guard keeps new
first-party children from inheriting the ambient resolution without anyone
deciding it.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from textwrap import dedent

import pytest
from pytest_config_discovery import workspace_members
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from df_pytest_child_env import workspace_package_names

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

REPO_ROOT = Path(__file__).resolve().parents[2]
SPAWN_CALLEES = frozenset(
    {'run', 'Popen', 'call', 'check_call', 'check_output', 'create_subprocess_exec'},
)
_OPTION_CLUSTER = re.compile(r'-(?P<flags>[bBdEhiIOPqRsSuvVx]*)(?:(?P<option>[cm])(?P<inline>.*))?', re.DOTALL)
_ENV_BLIND_FLAGS = frozenset('IE')
_VENDORED_PARTS = frozenset({'graphiti', 'mem0', 'taskmaster-ai'})
MIN_FIRST_PARTY_CHILDREN = 30
_UNIT_PACKAGES = frozenset({'escalation', 'shared', 'orchestrator'})

_DYNAMIC_IMPORT = re.compile(r'\b(?:import_module|__import__|find_spec|run_module|run_path)\s*\(')

Bindings = Mapping[str, list[ast.expr | None]]
"""Each name's bound values in a module; ``None`` is a binding whose value is unread."""


@dataclass(frozen=True)
class FirstPartyChild:
    relpath: str
    lineno: int
    kind: str
    import_seen: bool
    passes_env: bool

    def __str__(self) -> str:
        unread = '' if self.import_seen else '?'
        return f'{self.relpath}:{self.lineno} [{self.kind}{unread}]'


@dataclass(frozen=True)
class Spelled:
    text: str
    complete: bool


_UNREAD = Spelled('', complete=False)


def _terminal_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _unread_binding(node: ast.AST, assigned_targets: set[int]) -> str | None:
    """The name *node* binds to a value no readable assignment spells, if it binds one."""
    match node:
        case ast.Name(id=name, ctx=ast.Store()) if id(node) not in assigned_targets:
            return name
        case ast.arg(arg=name):
            return name
        case (
            ast.ExceptHandler(name=str() as name)
            | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name)
            | ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name)
            | ast.MatchMapping(rest=str() as name)
        ):
            return name
        case ast.alias(name=imported, asname=asname) if imported != '*':
            return asname or imported.partition('.')[0]
        case _:
            return None


def _name_bindings(tree: ast.Module) -> dict[str, list[ast.expr | None]]:
    bindings: dict[str, list[ast.expr | None]] = {}
    assigned_targets: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                assigned_targets.add(id(target))
                if value is not None:
                    bindings.setdefault(target.id, []).append(value)
    for node in ast.walk(tree):
        if (name := _unread_binding(node, assigned_targets)) is not None:
            bindings.setdefault(name, []).append(None)
    return bindings


def _spelled(node: ast.expr, bindings: Bindings, resolving: frozenset[str] = frozenset()) -> Spelled:
    """The text *node* spells, as far as this module's literals and bindings show it."""
    match node:
        case ast.Constant(value=str() as value):
            return Spelled(value, complete=True)
        case ast.JoinedStr(values=parts):
            return Spelled(
                ''.join(
                    part.value for part in parts
                    if isinstance(part, ast.Constant) and isinstance(part.value, str)
                ),
                complete=not any(isinstance(part, ast.FormattedValue) for part in parts),
            )
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            sides = [_spelled(side, bindings, resolving) for side in (left, right)]
            return Spelled(''.join(side.text for side in sides), all(side.complete for side in sides))
        case ast.Name(id=name) if name in bindings and name not in resolving:
            values = [
                _UNREAD if value is None else _spelled(value, bindings, resolving | {name})
                for value in bindings[name]
            ]
            return Spelled(
                '\n'.join(value.text for value in values if value.text),
                all(value.complete for value in values),
            )
        case ast.Call(func=func, args=[argument]) if _terminal_name(func) == 'dedent':
            return _spelled(argument, bindings, resolving)
        case _:
            return _UNREAD


def _argv(call: ast.Call) -> list[ast.expr] | None:
    callee = _terminal_name(call.func)
    if callee == 'create_subprocess_exec':
        return list(call.args)
    if callee in SPAWN_CALLEES and call.args and isinstance(call.args[0], ast.List | ast.Tuple):
        return list(call.args[0].elts)
    return None


def _is_sys_executable(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Attribute) and node.attr == 'executable'
        and isinstance(node.value, ast.Name) and node.value.id == 'sys'
    )


@cache
def _import_pattern(packages: frozenset[str]) -> re.Pattern[str]:
    alternation = '|'.join(re.escape(package) for package in sorted(packages))
    return re.compile(
        rf'(?:^|;)\s*(?:from\s+(?:{alternation})\b'
        rf'|import\s+(?:[\w.]+(?:\s+as\s+\w+)?\s*,\s*)*(?:{alternation})\b)',
        re.MULTILINE,
    )


def _operand_kind(
    option: str, operand: Spelled, packages: frozenset[str],
) -> tuple[str, bool] | None:
    if option == '-m':
        if not operand.complete:
            return '-m', False
        return ('-m', True) if operand.text.split('.')[0] in packages else None
    if _import_pattern(packages).search(operand.text):
        return '-c', True
    if not operand.complete or _DYNAMIC_IMPORT.search(operand.text):
        return '-c', False
    return None


def _first_party_kind(
    argv: list[ast.expr], bindings: Bindings, packages: frozenset[str],
) -> tuple[str, bool] | None:
    """``(option, import_seen)`` when *argv* may run a workspace package on an env-reading interpreter.

    *option* is ``'-m'`` or ``'-c'``. *import_seen* is False when the operand
    is counted only because it is not readable in full or imports dynamically.
    """
    if not argv or not _is_sys_executable(argv[0]):
        return None
    arguments = iter(argv[1:])
    for argument in arguments:
        spelled = _spelled(argument, bindings)
        cluster = _OPTION_CLUSTER.fullmatch(spelled.text) if spelled.complete else None
        if cluster is None:
            continue
        if _ENV_BLIND_FLAGS & set(cluster['flags']):
            return None
        if cluster['option'] is None:
            continue
        if cluster['inline']:
            operand = Spelled(cluster['inline'], complete=True)
        elif (operand_node := next(arguments, None)) is not None:
            operand = _spelled(operand_node, bindings)
        else:
            return None
        return _operand_kind(f"-{cluster['option']}", operand, packages)
    return None


def first_party_children(
    source: str, relpath: str, packages: frozenset[str],
) -> list[FirstPartyChild]:
    """The ``sys.executable -m/-c`` spawns in *source* that run one of *packages*, or may."""
    tree = ast.parse(source, filename=relpath)
    bindings = _name_bindings(tree)
    children = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        argv = _argv(node)
        found = None if argv is None else _first_party_kind(argv, bindings, packages)
        if found is not None:
            kind, import_seen = found
            passes_env = any(keyword.arg == 'env' for keyword in node.keywords)
            children.append(FirstPartyChild(relpath, node.lineno, kind, import_seen, passes_env))
    return sorted(children, key=lambda child: child.lineno)


def _unit_scan(source: str) -> list[FirstPartyChild]:
    return first_party_children(dedent(source), 'unit.py', _UNIT_PACKAGES)


@pytest.mark.parametrize(
    ('source', 'kind', 'import_seen', 'passes_env'),
    [
        pytest.param(
            "subprocess.run([sys.executable, '-m', 'escalation.archive'])",
            '-m', True, False,
            id='dash-m',
        ),
        pytest.param(
            """
            probe = 'import shared.x'
            subprocess.run([sys.executable, '-c', probe])
            """,
            '-c', True, False,
            id='named-probe',
        ),
        pytest.param(
            """
            probe = ('import sys; import orchestrator.y as y; ' 'print(y)')
            subprocess.run([sys.executable, '-c', probe], capture_output=True)
            """,
            '-c', True, False,
            id='implicit-concat-after-semicolon',
        ),
        pytest.param(
            '''
            PROBE = """import json
            import os
            import shared.z
            """
            def spawn():
                return subprocess.run([sys.executable, '-c', PROBE])
            ''',
            '-c', True, False,
            id='module-triple-quoted',
        ),
        pytest.param(
            """
            async def spawn(e):
                await asyncio.create_subprocess_exec(
                    sys.executable, '-c', 'from orchestrator.cli import main', env=e,
                )
            """,
            '-c', True, True,
            id='create-subprocess-exec-with-env',
        ),
        pytest.param(
            """
            def spawn(src):
                probe = textwrap.dedent('''
                    import json
                    from escalation import queue
                ''')
                return subprocess.check_output([sys.executable, '-S', '-c', probe])
            """,
            '-c', True, False,
            id='dedent-probe',
        ),
        pytest.param(
            "subprocess.Popen((sys.executable, '-c', f'import sys; {x}; import shared.q'))",
            '-c', True, False,
            id='f-string-parts',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import os; ' + 'import shared.p'])",
            '-c', True, False,
            id='plus-concat',
        ),
        pytest.param(
            """
            def spawn(code):
                return subprocess.run([sys.executable, '-c', code])
            """,
            '-c', False, False,
            id='parameter-operand',
        ),
        pytest.param(
            """
            def spawn(module):
                return subprocess.run([sys.executable, '-m', module])
            """,
            '-m', False, False,
            id='parameter-module',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-c', f'import {name}'])",
            '-c', False, False,
            id='formatted-module-name',
        ),
        pytest.param(
            """
            probe = '\\n'.join(('import json', 'print(1)'))
            subprocess.run([sys.executable, '-c', probe])
            """,
            '-c', False, False,
            id='unread-call',
        ),
        pytest.param(
            """
            CODE = 'import json'
            def spawn(CODE):
                subprocess.run([sys.executable, '-c', CODE])
            """,
            '-c', False, False,
            id='shadowed-by-parameter',
        ),
        pytest.param(
            """
            probe = 'import json'
            probe += '; import shared'
            subprocess.run([sys.executable, '-c', probe])
            """,
            '-c', False, False,
            id='augmented',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import sys, shared.x; print(1)'])",
            '-c', True, False,
            id='comma-list',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import json as j, orchestrator.y'])",
            '-c', True, False,
            id='comma-list-alias',
        ),
        pytest.param(
            '''
            PROBE = """import importlib, sys
            for n in sys.argv[1:]:
                importlib.import_module(n)
            """
            subprocess.run([sys.executable, '-c', PROBE])
            ''',
            '-c', False, False,
            id='dynamic-import',
        ),
        pytest.param(
            """
            def spawn(code, e):
                subprocess.run([sys.executable, '-c', code], env=e)
            """,
            '-c', False, True,
            id='parameter-with-env',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-Sc', 'import shared'])",
            '-c', True, False,
            id='flag-cluster-c',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-uRm', 'escalation.archive'])",
            '-m', True, False,
            id='flag-cluster-m',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-Scimport shared.x'])",
            '-c', True, False,
            id='inline-operand-c',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-morchestrator.cli'])",
            '-m', True, False,
            id='inline-operand-m',
        ),
    ],
)
def test_scanner_finds_first_party_children(
    source: str, kind: str, import_seen: bool, passes_env: bool,
) -> None:
    found = _unit_scan(source)

    assert [(child.kind, child.import_seen, child.passes_env) for child in found] == [
        (kind, import_seen, passes_env),
    ]


@pytest.mark.parametrize(
    'source',
    [
        pytest.param("subprocess.run([sys.executable, '-c', 'import json'])", id='stdlib'),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import sys; print(1)'])",
            id='stdlib-after-semicolon',
        ),
        pytest.param("subprocess.run([sys.executable, '-m', 'pytest'])", id='third-party-m'),
        pytest.param(
            "subprocess.run([sys.executable, '-I', '-c', 'import shared'])", id='isolated',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import shared_helpers'])",
            id='word-boundary',
        ),
        pytest.param("subprocess.run([python, '-c', 'import shared'])", id='not-sys-executable'),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import sys, json; print(1)'])",
            id='stdlib-comma-list',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-c', 'import json, shared_helpers'])",
            id='comma-list-word-boundary',
        ),
        pytest.param(
            """
            def spawn(code):
                subprocess.run([sys.executable, '-I', '-c', code])
            """,
            id='isolated-parameter',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-sE', '-c', 'import shared'])",
            id='env-blind-cluster',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-IS', '-m', 'shared.x'])",
            id='isolated-cluster',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-Ic', 'import shared'])",
            id='isolated-cluster-c',
        ),
        pytest.param(
            "subprocess.run([sys.executable, '-cimport json'])",
            id='inline-stdlib',
        ),
        pytest.param(
            """
            probe = 'import json'
            subprocess.run([sys.executable, '-c', probe])
            """,
            id='named-stdlib',
        ),
    ],
)
def test_scanner_ignores_children_that_run_no_workspace_package(source: str) -> None:
    assert _unit_scan(source) == []


@pytest.mark.parametrize(
    'binding',
    [
        pytest.param(
            """
            try:
                pass
            except ValueError as probe:
                pass
            """,
            id='except-as',
        ),
        pytest.param('from helpers import probe', id='from-import'),
        pytest.param('import helpers.x as probe', id='import-as'),
        pytest.param('import probe.x', id='dotted-import'),
        pytest.param(
            """
            match spec:
                case {'code': probe}:
                    pass
            """,
            id='match-capture',
        ),
        pytest.param(
            """
            match spec:
                case [*probe]:
                    pass
            """,
            id='match-star',
        ),
        pytest.param(
            """
            match spec:
                case {**probe}:
                    pass
            """,
            id='match-mapping-rest',
        ),
        pytest.param('def probe(): pass', id='function'),
        pytest.param('class probe: pass', id='class'),
    ],
)
def test_a_name_bound_beyond_a_readable_assignment_is_unread(binding: str) -> None:
    found = _unit_scan(
        dedent(binding)
        + "\nprobe = 'import json'\n"
        + "subprocess.run([sys.executable, '-c', probe])\n",
    )

    assert [(child.kind, child.import_seen, child.passes_env) for child in found] == [
        ('-c', False, False),
    ]


def test_a_child_names_its_site_and_marks_an_unread_operand() -> None:
    found = _unit_scan(
        """
        def spawn(code):
            subprocess.run([sys.executable, '-c', code])
        subprocess.run([sys.executable, '-m', 'shared.x'])
        """,
    )

    assert [str(child) for child in found] == ['unit.py:3 [-c?]', 'unit.py:4 [-m]']


def _scanned_test_dirs() -> list[Path]:
    member_dirs = [REPO_ROOT / member / 'tests' for member in workspace_members()]
    return [*member_dirs, REPO_ROOT / 'tests', REPO_ROOT / 'scripts' / 'tests']


@cache
def _live_children() -> tuple[FirstPartyChild, ...]:
    packages = workspace_package_names()
    children: list[FirstPartyChild] = []
    for test_dir in _scanned_test_dirs():
        for path in sorted(test_dir.rglob('*.py')):
            relpath = path.relative_to(REPO_ROOT)
            if _VENDORED_PARTS & set(relpath.parts):
                continue
            source = path.read_text(encoding='utf-8')
            if 'sys.executable' in source:
                children.extend(first_party_children(source, relpath.as_posix(), packages))
    return tuple(children)


def test_the_live_scan_finds_the_first_party_children() -> None:
    found = _live_children()

    assert len(found) >= MIN_FIRST_PARTY_CHILDREN, (
        f'only {len(found)} first-party sys.executable children found under '
        f'{[str(d.relative_to(REPO_ROOT)) for d in _scanned_test_dirs()]}; at least '
        f'{MIN_FIRST_PARTY_CHILDREN} existed when this guard was written, so the scanner '
        'or the directory walk has most likely stopped seeing them.'
    )


def test_every_first_party_child_passes_an_explicit_env() -> None:
    offenders = [child for child in _live_children() if not child.passes_env]

    assert not offenders, (
        f'{len(offenders)} test child interpreter(s) run a workspace package, or code this '
        'guard cannot read in full, without env=:\n'
        + ''.join(f'  {child}\n' for child in offenders)
        + '\nA fresh interpreter gets none of the conftest sys.path inserts. From a '
        'repo-root cwd it can bind a member directory as a namespace package; on another '
        "checkout's venv it imports THAT checkout's code.\n"
        'A `?` after the option means the operand was not readable in full (a parameter, a '
        'formatted value, a re-bound name, a call) or imports dynamically, so the guard counts '
        'the child as first-party rather than assume it is stdlib-only.\n'
        'Remedy: `from df_pytest_child_env import workspace_child_env` and pass '
        '`env=workspace_child_env()`, or `env=workspace_child_env(<base mapping>)` when the '
        'child needs other env changes. A child that must deliberately resolve through the '
        "interpreter's own installs records that with an explicit `env=dict(os.environ)`.\n"
        'Limit: this guard reads literal argv at spawn calls only. It does not check '
        'script-path children, argv built elsewhere (e.g. a starred or helper-built list), '
        "or the env's actual contents."
    )
