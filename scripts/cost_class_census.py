"""Summarise a test cost-class census, and mark the tests it found as their class requires.

A census is the JSONL rows df_pytest_cost_class.py writes under
DF_COST_CLASS_CENSUS; docs/test-cost-classes.md says how to take one. Marks are
text splices at AST-located spans, so nothing outside a splice changes.

Run as ``uv run --project shared python scripts/cost_class_census.py ...``: shared's
environment carries shared.pytest_mark_grammar.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# scripts/, this file's own directory, is the only path entry Python adds; the vocabulary is at the root.
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from shared.pytest_mark_grammar import (  # noqa: E402
    marker_name,
    pytestmark_elements,
    pytestmark_value,
)

from df_pytest_cost_class import CostClass, declared_cost_class  # noqa: E402

_TWO_PART_PACKAGES = frozenset({'tests/scripts', 'tests/repo_guards', 'scripts/tests'})
Row = Mapping[str, object]
Summary = dict[str, dict[str, dict[str, int]]]


def read_rows(census_dir: Path) -> list[Row]:
    return [
        json.loads(line)
        for sink in sorted(census_dir.rglob('*.jsonl'))
        for line in sink.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def _cost_class(label: object) -> CostClass:
    return CostClass[str(label).upper()]


def _item_classes(rows: Iterable[Row]) -> dict[tuple[Path, str], CostClass]:
    """Each item's class, the MAX of what it declared and required, over every row naming it."""
    classes: dict[tuple[Path, str], CostClass] = {}
    for row in rows:
        key = (Path(str(row['path'])), _without_xdist_group(str(row['nodeid'])).split('::', 1)[-1])
        cost_class = max(_cost_class(row['declared']), _cost_class(row['required']))
        classes[key] = max(classes.get(key, CostClass.SMALL), cost_class)
    return classes


def _without_xdist_group(nodeid: str) -> str:
    """*nodeid* without the ``@<group>`` suffix ``--dist loadgroup`` appends to an xdist_group item."""
    head, at, group = nodeid.rpartition('@')
    return head if at and group and not any(char in group for char in '[]:/') else nodeid


def package_of(path: Path, repo_root: Path) -> str:
    parts = path.resolve().relative_to(repo_root.resolve()).parts
    two = '/'.join(parts[:2])
    return two if two in _TWO_PART_PACKAGES else parts[0]


def summarize(rows: Iterable[Row], *, repo_root: Path = REPO_ROOT) -> Summary:
    """Per package, how many items and files fall in each class (a file's class is its items' MAX)."""
    items = _item_classes(rows)
    files: dict[Path, CostClass] = {}
    for (path, _), cost_class in items.items():
        files[path] = max(files.get(path, CostClass.SMALL), cost_class)
    summary: Summary = {}
    for unit, counted in (('items', [path for path, _ in items]), ('files', list(files))):
        classes = list(items.values()) if unit == 'items' else list(files.values())
        for path, cost_class in zip(counted, classes, strict=True):
            package = summary.setdefault(package_of(path, repo_root), _empty_counts())
            package[cost_class.label][unit] += 1
    return summary


def _empty_counts() -> dict[str, dict[str, int]]:
    return {cost_class.label: {'items': 0, 'files': 0} for cost_class in CostClass}


def render_table(summary: Summary) -> str:
    labels = [cost_class.label for cost_class in CostClass]
    lines = ['package'.ljust(20) + ''.join(f'{label} items/files'.rjust(22) for label in labels)]
    for package in sorted(summary):
        cells = (f"{summary[package][label]['items']}/{summary[package][label]['files']}" for label in labels)
        lines.append(package.ljust(20) + ''.join(cell.rjust(22) for cell in cells))
    return '\n'.join(lines)


def needs_by_file(rows: Iterable[Row]) -> dict[Path, dict[str, CostClass]]:
    """Per file, the class each test function needs: parametrized cases fold into their function."""
    needs: dict[Path, dict[str, CostClass]] = {}
    for (path, name), cost_class in _item_classes(rows).items():
        function = name.split('[', 1)[0]
        file_needs = needs.setdefault(path, {})
        file_needs[function] = max(file_needs.get(function, CostClass.SMALL), cost_class)
    return needs


@dataclass(frozen=True)
class Edit:
    """Replace *length* characters at *offset* with *text*."""

    offset: int
    length: int
    text: str


@dataclass(frozen=True)
class MarkPlan:
    edits: tuple[Edit, ...]
    unlocated: tuple[str, ...]


def apply_edits(source: str, edits: Iterable[Edit]) -> str:
    """Splice every edit into *source*; edits at one offset land in list order."""
    for _, edit in sorted(enumerate(edits), key=lambda pair: (pair[1].offset, pair[0]), reverse=True):
        source = source[:edit.offset] + edit.text + source[edit.offset + edit.length:]
    return source


class _Source:
    """A module's text and tree, with AST positions turned into character offsets."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.tree = ast.parse(text)
        self.lines = text.splitlines(keepends=True)
        self.line_starts = [0]
        for line in self.lines:
            self.line_starts.append(self.line_starts[-1] + len(line))

    def offset(self, lineno: int, col: int) -> int:
        line = self.lines[lineno - 1] if lineno <= len(self.lines) else ''
        return self.line_starts[lineno - 1] + len(line.encode('utf-8')[:col].decode('utf-8', 'ignore'))

    def start(self, node: ast.expr | ast.stmt) -> int:
        return self.offset(node.lineno, node.col_offset)

    def end(self, node: ast.expr | ast.stmt) -> int:
        return self.offset(node.end_lineno or node.lineno, node.end_col_offset or 0)

    def indent(self, lineno: int) -> str:
        line = self.lines[lineno - 1]
        return line[:len(line) - len(line.lstrip())]


def _mark_names(elements: Iterable[ast.expr]) -> list[str]:
    return [name for name in map(marker_name, elements) if name is not None]


Owner = ast.ClassDef
Function = ast.FunctionDef | ast.AsyncFunctionDef


def _locate(tree: ast.Module, name: str) -> tuple[list[Owner], Function] | None:
    *class_names, function_name = name.split('::')
    body: list[ast.stmt] = tree.body
    owners: list[Owner] = []
    for class_name in class_names:
        owner = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
        if owner is None:
            return None
        owners.append(owner)
        body = owner.body
    function = next(
        (n for n in body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == function_name),
        None,
    )
    return None if function is None else (owners, function)


def _item_marks(owners: list[Owner], function: Function) -> list[str]:
    names = [name for owner in owners for name in _mark_names([*owner.decorator_list, *pytestmark_elements(owner.body)])]
    return names + _mark_names(function.decorator_list)


def _module_class(needs: Mapping[str, CostClass]) -> CostClass:
    """Off-gate at module level only when EVERY item is; otherwise medium when any item needs exactly medium."""
    lowest = min(needs.values(), default=CostClass.SMALL)
    if lowest >= CostClass.LARGE:
        return lowest
    return CostClass.MEDIUM if CostClass.MEDIUM in needs.values() else CostClass.SMALL


def plan_marks(text: str, needs: Mapping[str, CostClass]) -> MarkPlan:
    """The edits that give each test function in *text* at least the class *needs* names for it."""
    source = _Source(text)
    module_declared = declared_cost_class(_mark_names(pytestmark_elements(source.tree.body)))
    located = {name: _locate(source.tree, name) for name in needs}
    unlocated = sorted(name for name, found in located.items() if found is None)
    declared = {
        name: max(module_declared, declared_cost_class(_item_marks(*found))) for name, found in located.items()
        if found is not None
    }
    if all(need <= declared.get(name, module_declared) for name, need in needs.items()):
        return MarkPlan((), tuple(unlocated))
    module_target = max(module_declared, _module_class(needs))
    edits = _module_mark_edits(source, module_target) if module_target > module_declared else []
    for name, need in needs.items():
        found = located[name]
        if found is not None and need > max(module_target, declared[name]):
            edits.append(_decorator_edit(source, found[1], need))
    if edits and not _imports_pytest(source.tree):
        edits.insert(0, Edit(_import_insertion_offset(source), 0, 'import pytest\n'))
    return MarkPlan(tuple(edits), tuple(unlocated))


def _mark(cost_class: CostClass) -> str:
    return f'pytest.mark.{cost_class.label}'


def _decorator_edit(source: _Source, function: Function, cost_class: CostClass) -> Edit:
    first_line = function.decorator_list[0].lineno if function.decorator_list else function.lineno
    return Edit(source.line_starts[first_line - 1], 0, f'{source.indent(function.lineno)}@{_mark(cost_class)}\n')


def _module_mark_edits(source: _Source, cost_class: CostClass) -> list[Edit]:
    value = next(
        (value for value in map(pytestmark_value, reversed(source.tree.body)) if value is not None), None,
    )
    if value is None:
        return [Edit(_import_insertion_offset(source), 0, f'\npytestmark = {_mark(cost_class)}\n')]
    if isinstance(value, ast.List | ast.Tuple):
        return _appended_element(source, value, _mark(cost_class))
    original = source.text[source.start(value):source.end(value)]
    return [Edit(source.start(value), len(original), f'[{original}, {_mark(cost_class)}]')]


def _appended_element(source: _Source, literal: ast.List | ast.Tuple, element: str) -> list[Edit]:
    """Edits adding *element* last in *literal*, keeping its one-line or one-per-line layout."""
    closing = source.end(literal) - 1
    if not literal.elts:
        return [Edit(closing, 0, element)]
    last = literal.elts[-1]
    between = source.text[source.end(last):closing]
    if '\n' in between:
        own_line = Edit(source.text.rfind('\n', 0, closing) + 1, 0, f'{source.indent(last.lineno)}{element},\n')
        return [own_line] if ',' in between else [Edit(source.end(last), 0, ','), own_line]
    if between.strip().endswith(','):
        return [Edit(closing, 0, f' {element}')]
    return [Edit(source.end(last), 0, f', {element}')]


def _imports_pytest(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.Import) and any(alias.name == 'pytest' and alias.asname is None for alias in node.names)
        for node in tree.body
    )


def _import_insertion_offset(source: _Source) -> int:
    """The start of the line after the module's leading imports (or its docstring, or the top)."""
    anchor: ast.stmt | None = None
    for node in source.tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            break
        if isinstance(node, ast.Import | ast.ImportFrom):
            anchor = node
    if anchor is None and source.tree.body and isinstance(source.tree.body[0], ast.Expr):
        anchor = source.tree.body[0]
    return 0 if anchor is None else source.line_starts[anchor.end_lineno or anchor.lineno]


def _apply_census(census_dir: Path, *, dry_run: bool) -> int:
    unlocated = 0
    for path, needs in sorted(needs_by_file(read_rows(census_dir)).items()):
        if not path.is_file():
            print(f'missing: {path}')
            unlocated += 1
            continue
        text = path.read_text(encoding='utf-8')
        plan = plan_marks(text, needs)
        if plan.edits:
            print(f'{"would mark" if dry_run else "marked"}: {path} ({len(plan.edits)} edits)')
            if not dry_run:
                path.write_text(apply_edits(text, plan.edits), encoding='utf-8')
        for name in plan.unlocated:
            print(f'unlocated: {path}::{name}')
        unlocated += len(plan.unlocated)
    return 1 if unlocated else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    summary = commands.add_parser('summarize', help='per-package item and file counts by class')
    summary.add_argument('census_dir', type=Path)
    summary.add_argument('--json', action='store_true')
    summary.add_argument('--repo-root', type=Path, default=REPO_ROOT)
    apply = commands.add_parser('apply', help='mark every censused test with the class it needs')
    apply.add_argument('census_dir', type=Path)
    apply.add_argument('--dry-run', action='store_true')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == 'apply':
        return _apply_census(args.census_dir, dry_run=args.dry_run)
    summary = summarize(read_rows(args.census_dir), repo_root=args.repo_root)
    print(json.dumps(summary, indent=2, sort_keys=True) if args.json else render_table(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
