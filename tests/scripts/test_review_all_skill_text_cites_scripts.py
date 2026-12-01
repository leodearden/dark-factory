"""The /review-all skill text names only program scripts, and script symbols, that exist.

A ``<name>.py`` in a code span of the skill's three prose files is a citation of
a script under ``skills/review-all/scripts/program/``, and ``<name>.py::<symbol>``
also cites a top-level definition in that script. A name preceded by ``/`` is a
path-qualified citation of another script and is out of scope.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import NamedTuple

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / 'skills' / 'review-all'
PROGRAM_SCRIPTS = SKILL_DIR / 'scripts' / 'program'
SKILL_TEXT_FILES = (
    SKILL_DIR / 'SKILL.md',
    SKILL_DIR / 'references' / 'deliberation.md',
    SKILL_DIR / 'references' / 'report-format.md',
)

_CODE_SPAN = re.compile(r'(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)')
_CITATION = re.compile(r'(?<![\w./-])([A-Za-z0-9_][A-Za-z0-9_-]*\.py)\b(?:::([A-Za-z_]\w*))?')


class Citation(NamedTuple):
    script: str
    symbol: str | None = None


def _citations(text: str) -> set[Citation]:
    return {
        Citation(script, symbol or None)
        for span in _CODE_SPAN.finditer(text)
        for script, symbol in _CITATION.findall(span.group(2))
    }


def _assigned_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Tuple):
        return [name for element in target.elts for name in _assigned_names(element)]
    return []


def _top_level_names(script: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(script.read_text(encoding='utf-8')).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(name for target in node.targets for name in _assigned_names(target))
        elif isinstance(node, ast.AnnAssign):
            names.update(_assigned_names(node.target))
    return names


def _unresolved(citation: Citation) -> str | None:
    script = PROGRAM_SCRIPTS / citation.script
    if not script.is_file():
        return f'{citation.script}: no such program script'
    if citation.symbol is not None and citation.symbol not in _top_level_names(script):
        return f'{citation.script}::{citation.symbol}: no such top-level name'
    return None


def test_the_walk_sees_the_files_and_the_scripts_it_judges() -> None:
    assert all(path.is_file() for path in SKILL_TEXT_FILES)
    assert (PROGRAM_SCRIPTS / 'state.py').is_file()
    citeless = [path.name for path in SKILL_TEXT_FILES if not _citations(path.read_text(encoding='utf-8'))]
    assert not citeless, f'the walk found no citation in {citeless}'


@pytest.mark.parametrize(('text', 'cited'), [
    ('run `gate_check.py --run x` or `scripts/other.py`', {Citation('gate_check.py')}),
    ('`python3 scripts/other.py && state.py`', {Citation('state.py')}),
    ('`gen-brief.py --run x`', {Citation('gen-brief.py')}),
    ('a fenced ```yaml block, then `nosuch.py`', {Citation('nosuch.py')}),
    ('``a `nosuch.py` b``', {Citation('nosuch.py')}),
    ('`state.py::RETURN_SCHEMA` and `record.py rule`', {Citation('state.py', 'RETURN_SCHEMA'), Citation('record.py')}),
])
def test_the_walk_reads_each_citation_in_a_code_span(text: str, cited: set[Citation]) -> None:
    assert _citations(text) == cited


@pytest.mark.parametrize(('citation', 'resolved'), [
    (Citation('state.py'), True),
    (Citation('state.py', 'validate_return'), True),
    (Citation('state.py', 'NO_SUCH_NAME'), False),
    (Citation('nosuch.py'), False),
])
def test_a_citation_resolves_only_to_what_the_program_scripts_define(citation: Citation, resolved: bool) -> None:
    assert (_unresolved(citation) is None) is resolved


def test_every_citation_resolves_to_a_program_script_and_its_symbol() -> None:
    unresolved = {
        f'{path.relative_to(REPO_ROOT)}: {problem}'
        for path in SKILL_TEXT_FILES
        for citation in _citations(path.read_text(encoding='utf-8'))
        if (problem := _unresolved(citation)) is not None
    }
    assert not unresolved, f'cited but not under {PROGRAM_SCRIPTS.relative_to(REPO_ROOT)}: {sorted(unresolved)}'
