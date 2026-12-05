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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import _repo_root as _repo_root
from shared.pytest_mark_grammar import (
    marker_name,
    pytestmark_elements,
    pytestmark_value,
)

from df_pytest_cost_class import CostClass, declared_cost_class

REPO_ROOT = _repo_root.REPO_ROOT
_TWO_PART_PACKAGES = frozenset({'tests/scripts', 'tests/repo_guards', 'scripts/tests'})
UNMEASURED = 'unmeasured'
Row = Mapping[str, Any]
Summary = dict[str, dict[str, dict[str, int]]]


@dataclass(frozen=True, order=True)
class FunctionRef:
    """A test function in its file: the classes enclosing it, outermost first, and its name."""

    classes: tuple[str, ...]
    name: str

    def __str__(self) -> str:
        return '::'.join((*self.classes, self.name))


@dataclass(frozen=True)
class ItemRef:
    """One censused item: its file, its function, and its parametrize id when it has one."""

    path: Path
    function: FunctionRef
    callspec: str | None

    @classmethod
    def of(cls, row: Row) -> ItemRef:
        return cls(Path(row['path']), FunctionRef(tuple(row['classes']), row['function']), row['callspec'])

    def __str__(self) -> str:
        suffix = '' if self.callspec is None else f'[{self.callspec}]'
        return f'{self.path}::{self.function}{suffix}'


@dataclass(frozen=True)
class Seen:
    """What the census saw of one item over every row naming it: its class, and whether any run measured it."""

    cost_class: CostClass
    measured: bool


def read_rows(census_dir: Path) -> list[Row]:
    return [
        json.loads(line)
        for sink in sorted(census_dir.rglob('*.jsonl'))
        for line in sink.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def _cost_class(label: object) -> CostClass:
    return CostClass[str(label).upper()]


def seen_items(rows: Iterable[Row]) -> dict[ItemRef, Seen]:
    """Each item's class (the MAX of what it declared and required) and whether a run that did not skip it saw it."""
    items: dict[ItemRef, Seen] = {}
    for row in rows:
        item = ItemRef.of(row)
        now = Seen(max(_cost_class(row['declared']), _cost_class(row['required'])), row['outcome'] != 'skipped')
        before = items.get(item)
        items[item] = now if before is None else Seen(
            max(before.cost_class, now.cost_class), before.measured or now.measured,
        )
    return items


def package_of(path: Path, repo_root: Path) -> str:
    parts = path.resolve().relative_to(repo_root.resolve()).parts
    two = '/'.join(parts[:2])
    return two if two in _TWO_PART_PACKAGES else parts[0]


def summarize(rows: Iterable[Row], *, repo_root: Path = REPO_ROOT) -> Summary:
    """Per package, how many items and files fall in each class, and how many skipped in every run.

    A skipped item measured nothing, so it counts as unmeasured, never as small.
    A file's class is the MAX over its measured items; a file with none is unmeasured.
    """
    items = seen_items(rows)
    files: dict[Path, CostClass | None] = {}
    for item, seen in items.items():
        before = files.get(item.path)
        if seen.measured:
            files[item.path] = seen.cost_class if before is None else max(before, seen.cost_class)
        else:
            files.setdefault(item.path, None)
    summary: Summary = {}
    for item, seen in items.items():
        column = seen.cost_class.label if seen.measured else UNMEASURED
        summary.setdefault(package_of(item.path, repo_root), _empty_counts())[column]['items'] += 1
    for path, cost_class in files.items():
        column = UNMEASURED if cost_class is None else cost_class.label
        summary.setdefault(package_of(path, repo_root), _empty_counts())[column]['files'] += 1
    return summary


def _columns() -> list[str]:
    return [*(cost_class.label for cost_class in CostClass), UNMEASURED]


def _empty_counts() -> dict[str, dict[str, int]]:
    return {column: {'items': 0, 'files': 0} for column in _columns()}


def render_table(summary: Summary) -> str:
    labels = _columns()
    lines = ['package'.ljust(20) + ''.join(f'{label} items/files'.rjust(22) for label in labels)]
    for package in sorted(summary):
        cells = (f"{summary[package][label]['items']}/{summary[package][label]['files']}" for label in labels)
        lines.append(package.ljust(20) + ''.join(cell.rjust(22) for cell in cells))
    return '\n'.join(lines)


def needs_by_file(items: Mapping[ItemRef, Seen]) -> dict[Path, dict[FunctionRef, CostClass]]:
    """Per file, the class each test function needs: parametrized cases fold into their function."""
    needs: dict[Path, dict[FunctionRef, CostClass]] = {}
    for item, seen in items.items():
        file_needs = needs.setdefault(item.path, {})
        file_needs[item.function] = max(file_needs.get(item.function, CostClass.SMALL), seen.cost_class)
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
    unlocated: tuple[FunctionRef, ...]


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


def _locate(tree: ast.Module, function_ref: FunctionRef) -> tuple[list[Owner], Function] | None:
    body: list[ast.stmt] = tree.body
    owners: list[Owner] = []
    for class_name in function_ref.classes:
        owner = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
        if owner is None:
            return None
        owners.append(owner)
        body = owner.body
    function = next(
        (n for n in body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == function_ref.name),
        None,
    )
    return None if function is None else (owners, function)


def _item_marks(owners: list[Owner], function: Function) -> list[str]:
    names = [name for owner in owners for name in _mark_names([*owner.decorator_list, *pytestmark_elements(owner.body)])]
    return names + _mark_names(function.decorator_list)


def _module_class(needs: Mapping[FunctionRef, CostClass]) -> CostClass:
    """Off-gate at module level only when EVERY item is; otherwise medium when any item needs exactly medium."""
    lowest = min(needs.values(), default=CostClass.SMALL)
    if lowest >= CostClass.LARGE:
        return lowest
    return CostClass.MEDIUM if CostClass.MEDIUM in needs.values() else CostClass.SMALL


Located = Mapping[FunctionRef, tuple[list[Owner], Function] | None]


def _module_declared(source: _Source) -> CostClass:
    return declared_cost_class(_mark_names(pytestmark_elements(source.tree.body)))


def _declared(source: _Source, located: Located) -> dict[FunctionRef, CostClass]:
    """MAX(module pytestmark, enclosing classes' and the function's own marks); the module's class when unlocated."""
    module_declared = _module_declared(source)
    return {
        name: module_declared if found is None else max(module_declared, declared_cost_class(_item_marks(*found)))
        for name, found in located.items()
    }


@dataclass(frozen=True)
class Declared:
    """Each named function's declared class, and the unlocated ones *text* does not define where they are named."""

    classes: MappingProxyType[FunctionRef, CostClass]
    unlocated: frozenset[FunctionRef]


def declared_classes(text: str, functions: Iterable[FunctionRef]) -> Declared:
    """The class *text* declares for each named test function, read statically from its marks.

    A function its named class's own body does not define (an inherited method, wherever its base
    is) is unlocated, and so is one *text* does not define at all. It takes the module's class
    alone: neither its own decorators nor its enclosing classes' marks are seen.
    """
    source = _Source(text)
    located = {name: _locate(source.tree, name) for name in functions}
    return Declared(
        classes=MappingProxyType(_declared(source, located)),
        unlocated=frozenset(name for name, found in located.items() if found is None),
    )


def plan_marks(text: str, needs: Mapping[FunctionRef, CostClass]) -> MarkPlan:
    """The edits that give each test function in *text* at least the class *needs* names for it."""
    source = _Source(text)
    module_declared = _module_declared(source)
    located = {name: _locate(source.tree, name) for name in needs}
    unlocated = sorted(name for name, found in located.items() if found is None)
    declared = _declared(source, located)
    if all(need <= declared[name] for name, need in needs.items()):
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
    """Mark every censused file; list each item no run measured, and fail on any test it cannot find."""
    items = seen_items(read_rows(census_dir))
    for item in sorted((item for item, seen in items.items() if not seen.measured), key=str):
        print(f'unmeasured: {item} skipped in every census run, so its class is unknown')
    unlocated = 0
    for path, needs in sorted(needs_by_file(items).items()):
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
