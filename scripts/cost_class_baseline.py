"""What each test cost class costs per verify module, priced from the retained verify junit archive.

A test FUNCTION's per-pass cost is the median, over the archived runs that timed
it, of the sum of its parametrized cases' junit seconds in each run. It belongs
to the verify module owning its file, and its class is what the measured tree's
marks declare (docs/test-cost-classes.md).
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import _checkout as _checkout
import _repo_root as _repo_root
from cost_class_census import FunctionRef, declared_classes
from suite_census_evidence import PytestFunction, archived_junit_evidence, verify_modules
from suite_census_outcomes import SourceTally, SourceWindow, TestCost, census_outcomes

from df_pytest_cost_class import CostClass

SOURCE = 'archived-junit'
TOP = 10


@dataclass(frozen=True)
class PassCost:
    """One test function: its per-pass case-seconds, the runs that timed it, and their window-wide sum."""

    test: str
    case_seconds: float
    runs: int
    total_s: float


@dataclass(frozen=True)
class ClassCell:
    """The tests of one class in one module: how many, their summed per-pass cost, and its spread."""

    tests: int
    case_seconds: float
    p50_s: float | None
    p90_s: float | None
    top: tuple[PassCost, ...]


@dataclass(frozen=True)
class Baseline:
    """Every verify module x every cost class, with the archive window that priced them."""

    window: SourceWindow
    runs: int
    unresolved: int
    unattributed: int
    cells: Mapping[str, Mapping[CostClass, ClassCell]]


@dataclass(frozen=True)
class _Priced:
    module: str
    cost_class: CostClass
    cost: PassCost


def _owner(path: str, modules: Sequence[str]) -> str | None:
    return max((module for module in modules if path.startswith(f'{module}/')), key=len, default=None)


def _ref(function: PytestFunction) -> FunctionRef:
    return FunctionRef(function.classes, function.function)


def _declared(tree_root: Path, functions: Iterable[PytestFunction]) -> dict[PytestFunction, CostClass]:
    """Each function's declared class, reading each file of *tree_root* once for all its functions."""
    by_path: defaultdict[str, list[PytestFunction]] = defaultdict(list)
    for function in functions:
        by_path[function.path].append(function)
    declared: dict[PytestFunction, CostClass] = {}
    for path, in_file in by_path.items():
        classes = declared_classes((tree_root / path).read_text(encoding='utf-8'), map(_ref, in_file))
        declared.update((function, classes[_ref(function)]) for function in in_file)
    return declared


def _pass_cost(cost: TestCost) -> PassCost:
    return PassCost(test=cost.test.name, case_seconds=cost.median_s, runs=cost.runs, total_s=cost.total_s)


def _p90(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return values[0] if values else None
    return statistics.quantiles(values, n=10, method='inclusive')[-1]


def _cell(costs: Sequence[PassCost]) -> ClassCell:
    medians = [cost.case_seconds for cost in costs]
    return ClassCell(
        tests=len(costs),
        case_seconds=math.fsum(medians),
        p50_s=statistics.median(medians) if medians else None,
        p90_s=_p90(medians),
        top=tuple(sorted(costs, key=lambda cost: (-cost.case_seconds, cost.test))[:TOP]),
    )


def _cells(
    modules: Sequence[str], priced: Iterable[_Priced],
) -> MappingProxyType[str, MappingProxyType[CostClass, ClassCell]]:
    """Fold priced tests into every module x every class; a class with no tests is a zero cell."""
    grouped: defaultdict[tuple[str, CostClass], list[PassCost]] = defaultdict(list)
    for test in priced:
        grouped[test.module, test.cost_class].append(test.cost)
    return MappingProxyType({
        module: MappingProxyType({cost_class: _cell(grouped[module, cost_class]) for cost_class in CostClass})
        for module in modules
    })


def _tally(sources: Iterable[SourceTally]) -> SourceTally:
    return next(tally for tally in sources if tally.source == SOURCE)


def _window(windows: Iterable[SourceWindow]) -> SourceWindow:
    return next(window for window in windows if window.source == SOURCE)


def measure(project_root: Path, tree_root: Path) -> Baseline:
    """Price *tree_root*'s tests by the junit archived under *project_root*."""
    census = census_outcomes(archived_junit_evidence(project_root, tree_root))
    modules = verify_modules(tree_root)
    located = [(PytestFunction.of(cost.test), cost) for cost in census.costs]
    owned = [
        (module, function, cost) for function, cost in located
        if (module := _owner(function.path, modules)) is not None
    ]
    declared = _declared(tree_root, (function for _, function, _ in owned))
    tally = _tally(census.sources)
    return Baseline(
        window=_window(census.windows),
        runs=tally.runs,
        unresolved=tally.unresolved,
        unattributed=len(located) - len(owned),
        cells=_cells(modules, (
            _Priced(module, declared[function], _pass_cost(cost)) for module, function, cost in owned
        )),
    )
