"""Every pytest root the verify lane runs binds shared.pytest_secret_env's scrub, or is exempt.

A root binds it in its conftest.py, or is listed in EXEMPT_ROOTS with a reason.
The roots come from the verify module configs and the workspace members, so a
new root cannot opt out by omission.
"""

from __future__ import annotations

import ast
import functools
import posixpath
import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import pytest
from orchestrator.config import _discover_module_configs
from orchestrator.verify_cmd import ToolKind, parse_config_command
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

REPO_ROOT = Path(__file__).resolve().parents[2]

EXEMPT_ROOTS: Mapping[str, str] = MappingProxyType({
    'fused-memory/tests': 'its live tests skip without a real OPENAI_API_KEY, which the scrub would delete',
})

BINDING_LINE = 'from shared.pytest_secret_env import scrub_secret_env as scrub_secret_env'

#: Set below the 11 roots measured on 2026-12-01.
_ROOT_FLOOR = 10

_SCRUB_MODULE = 'shared.pytest_secret_env'
_SCRUB_FIXTURE = 'scrub_secret_env'


def _imports_scrub_under_its_own_name(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.ImportFrom)
        and statement.level == 0
        and statement.module == _SCRUB_MODULE
        and any(
            alias.name == _SCRUB_FIXTURE and (alias.asname or alias.name) == _SCRUB_FIXTURE
            for alias in statement.names
        )
    )


def binds_scrub(source: str) -> bool:
    """True iff a top-level statement of *source* imports the scrub fixture under its own name."""
    return any(_imports_scrub_under_its_own_name(s) for s in ast.parse(source).body)


def _pytest_roots(prefix: str, test_command: str) -> set[str]:
    cmd = parse_config_command(test_command)
    if cmd.tool not in (ToolKind.PYTEST, ToolKind.OPAQUE):
        return set()
    if cmd.tool is ToolKind.PYTEST and cmd.raw is None and cmd.targets:
        return {posixpath.normpath(posixpath.join(cmd.cwd_rel or '.', t)) for t in cmd.targets}
    raise AssertionError(
        f'module {prefix!r}: cannot derive the pytest roots of its test_command '
        f'{test_command!r} (it parses as {cmd.tool.value}, raw retained: '
        f'{cmd.raw is not None}, targets: {cmd.targets!r}), so this guard cannot '
        'tell whether they bind the secret-env scrub'
    )


def _verify_leg_roots() -> set[str]:
    return {
        root
        for mc in _discover_module_configs(REPO_ROOT).values()
        if mc.test_command
        for root in _pytest_roots(mc.prefix, mc.test_command)
    }


def _workspace_member_roots(repo_root: Path) -> set[str]:
    pyproject = tomllib.loads((repo_root / 'pyproject.toml').read_text(encoding='utf-8'))
    member_patterns = pyproject['tool']['uv']['workspace']['members']
    return {
        (member / 'tests').relative_to(repo_root).as_posix()
        for pattern in member_patterns
        for member in repo_root.glob(pattern)
        if (member / 'tests').is_dir()
    }


@functools.cache
def verify_test_roots() -> frozenset[str]:
    return frozenset(_verify_leg_roots() | _workspace_member_roots(REPO_ROOT))


def _binding_defect(root: str) -> str | None:
    """Why *root*'s conftest.py does not bind the scrub, or None when it does."""
    conftest = REPO_ROOT / root / 'conftest.py'
    if not conftest.is_file():
        return 'no conftest.py'
    if not binds_scrub(conftest.read_text(encoding='utf-8')):
        return 'its conftest.py does not bind scrub_secret_env'
    return None


def test_every_verify_test_root_binds_the_scrub_or_is_exempt() -> None:
    offenders = {
        root: defect
        for root in sorted(verify_test_roots())
        if root not in EXEMPT_ROOTS and (defect := _binding_defect(root))
    }

    assert not offenders, (
        f'Verify test root(s) running without the secret-env scrub: {offenders}. '
        'A test there inherits the runner\'s credentials, so a test fake that '
        'dumps os.environ into the basetemp writes them to disk (task 10987). '
        f'Add to the root\'s conftest.py:\n    {BINDING_LINE}\n'
        'or list the root in EXEMPT_ROOTS with the reason it must not bind.'
    )


def test_no_exempt_root_binds_the_scrub() -> None:
    contradictions = {
        root: reason for root, reason in EXEMPT_ROOTS.items() if _binding_defect(root) is None
    }

    assert not contradictions, (
        f'Exempt root(s) whose conftest.py binds the secret-env scrub anyway: {contradictions}. '
        'Remove the binding, or remove the exemption if its reason no longer holds.'
    )


def test_every_exemption_names_a_verify_test_root() -> None:
    stale = sorted(set(EXEMPT_ROOTS) - verify_test_roots())

    assert not stale, (
        f'EXEMPT_ROOTS names root(s) the verify lane no longer runs: {stale}. '
        'Delete the stale exemption.'
    )


def test_the_root_derivation_is_not_vacuous() -> None:
    assert len(verify_test_roots()) >= _ROOT_FLOOR, sorted(verify_test_roots())
    assert 'tests/repo_guards' in _verify_leg_roots(), sorted(_verify_leg_roots())


@pytest.mark.parametrize(
    ('test_command', 'roots'),
    [
        ('uv run --directory x pytest tests/', {'x/tests'}),
        ('uv run --project shared pytest tests/a/ b/tests/', {'tests/a', 'b/tests'}),
        ('uv run --directory x pytest tests/ -n auto --timeout=300', {'x/tests'}),
        ('uv run --directory x ruff check .', set()),
    ],
    ids=['leg-cwd-joined', 'repo-relative-targets', 'options-ignored', 'not-pytest'],
)
def test_the_root_deriver_maps_a_legible_leg_to_its_roots(test_command: str, roots: set[str]) -> None:
    assert _pytest_roots('m', test_command) == roots


@pytest.mark.parametrize(
    'test_command',
    ['cd x && uv run pytest tests/ && echo', 'make test', 'uv run pytest'],
    ids=['chained', 'opaque', 'no-targets'],
)
def test_the_root_deriver_fails_loudly_on_a_leg_it_cannot_read(test_command: str) -> None:
    with pytest.raises(AssertionError, match='cannot derive'):
        _pytest_roots('m', test_command)


def test_workspace_member_globs_expand_to_each_member_with_tests(tmp_path: Path) -> None:
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.uv.workspace]\nmembers = ["solo", "packages/*", "untested"]\n', encoding='utf-8'
    )
    for tests_dir in ('solo/tests', 'packages/a/tests', 'packages/b/tests'):
        (tmp_path / tests_dir).mkdir(parents=True)
    (tmp_path / 'packages/c').mkdir()
    (tmp_path / 'untested').mkdir()

    assert _workspace_member_roots(tmp_path) == {'solo/tests', 'packages/a/tests', 'packages/b/tests'}


_SUPPRESSED_BLOCK = (
    'from shared.pytest_secret_env import (  # noqa: E402  # debt: ticket tkt_<ticket id>\n'
    '    scrub_secret_env as scrub_secret_env,\n'
    ')\n'
)


@pytest.mark.parametrize('source', [BINDING_LINE, _SUPPRESSED_BLOCK])
def test_the_detector_accepts_a_binding(source: str) -> None:
    assert binds_scrub(source)


@pytest.mark.parametrize(
    'source',
    [
        '',
        'import shared.pytest_secret_env\n',
        'from shared.pytest_secret_env import scrub_secret_env as _scrub\n',
        f'from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    {BINDING_LINE}\n',
        f'def _bind():\n    {BINDING_LINE}\n',
        'from shared.pytest_fake_clock import fake_clock as fake_clock\n',
    ],
    ids=['empty', 'plain-import', 'renamed', 'type-checking-only', 'in-a-function', 'other-fixture'],
)
def test_the_detector_rejects_a_non_binding(source: str) -> None:
    assert not binds_scrub(source)
