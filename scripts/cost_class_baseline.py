"""What each test cost class costs per verify module, priced from the retained verify junit archive.

A test FUNCTION's per-pass cost is the median, over the archived runs that timed
it, of the sum of its parametrized cases' junit seconds in each run. It belongs
to the verify module owning its file, and its class is what the measured tree's
marks declare (docs/test-cost-classes.md). BASELINE_README is the design note.

The JSON lives at orchestrator/tests/cost_class_baseline.json, beside
merge_lane_ratchet_baseline.json, the repo's committed ratchet baseline, whose
guards a future cost-class ratchet would extend. It is not under
plans/quality-metrics/, because the dashboard reads every *.json there as a
quality snapshot; only the dated markdown summary goes there.

No test compares the committed file with a fresh measurement: the archive
exists only in the main checkout's data/verify-logs and rotates in about six
days, so the file is regenerable from the archive and nothing else.
"""
from __future__ import annotations

import json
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
SCHEMA_VERSION = 1

BASELINE_README = (
    'This is a committed REPORT, not a gate: what each test cost class costs per verify module, '
    'priced from the retained verify junit archive. Nothing reads it to refuse a landing. Leo\'s '
    'ruling of 2026-11-04 (the test-selection follow-up of the 2026-11-01 portfolio review, '
    '§7.2 enforcement item 3 and §9 option 4) adopted the cost-class taxonomy and its '
    'runtime raiser and DEFERRED refusal power, so a rise here blocks nothing.\n'
    'HOW IT IS MEASURED: a test FUNCTION\'s per-run cost is the sum of its parametrized cases\' junit '
    'seconds in that run. Its per-pass cost, case_seconds, is the median of that over the archived '
    'runs that timed it; total_s is the window-wide sum. It counts once, under the verify module '
    'owning its FILE (the longest directory holding an orchestrator.yaml that prefixes its path), '
    'however many gate legs ran it. Its class is the MAX of the cost marks the MEASURED tree declares '
    'on its module, its enclosing classes and itself, read statically. A decorator on a method '
    'inherited from another file is not seen, so that class is a lower bound. A cell\'s case_seconds '
    'is the sum of its tests\' per-pass costs, one full pass of that module x class; p50_s and p90_s '
    'are the median and inclusive 90th percentile of those per-test costs, and top lists the '
    f'{TOP} costliest. A test the window never timed is absent. A junit case naming a function the '
    'measured tree does not define counts in evidence.unresolved_testcases, and a test under no '
    'verify module in evidence.unattributed_tests.\n'
    'THE SHAPE A RATCHET WOULD FREEZE: the ratchet block, {module: {class: case_seconds}}, written by '
    'the same renderer from the same cells as modules, never by hand. Every module carries all four '
    'classes, so a 0 -> N rise of large or host in a module is a changed value, not a new key.\n'
    'HOW A RAISE WOULD BE AUTHORIZED, if refusal is ever ruled in: the merge-lane ratchet\'s '
    'convention, reused. A raise is recorded with --write-baseline <path> --authorize-raise '
    '<task-id> --reason "<why>", which writes ONE append-only file per authorization into a sibling '
    'raises directory, as orchestrator/tests/merge_lane_ratchet_raises/_README.json describes. None '
    'of it is built: there is no --authorize-raise flag and no check mode.\n'
    'OPEN QUESTIONS such a ratchet needs ruled first. (1) scripts/merge_lane_ratchet.py ratchets '
    'integer counts, but case-seconds are noisy floats that move with host load and parallelism, so '
    'a refusal needs a tolerance, and choosing it is a decision. (2) large and host run off the gate '
    'since task 8398, so once this window rotates out their cells are priced only if the offline '
    'lane\'s junits, written under each pass\'s own directory, are read too.\n'
    'Written by scripts/cost_class_baseline.py (docs/test-cost-classes.md, "Measuring what each '
    'class costs"): regenerate it, never hand-edit it.'
)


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


def _rounded(seconds: float) -> float:
    return round(seconds, 3)


def _optional(seconds: float | None) -> float | None:
    return None if seconds is None else _rounded(seconds)


def _cell_json(cell: ClassCell) -> dict[str, object]:
    return {
        'tests': cell.tests,
        'case_seconds': _rounded(cell.case_seconds),
        'p50_s': _optional(cell.p50_s),
        'p90_s': _optional(cell.p90_s),
        'top': [
            {'test': cost.test, 'case_seconds': _rounded(cost.case_seconds), 'runs': cost.runs,
             'total_s': _rounded(cost.total_s)}
            for cost in cell.top
        ],
    }


def _evidence_json(baseline: Baseline, measured_on: str) -> dict[str, object]:
    window = baseline.window
    return {
        'pattern': window.pattern, 'artefacts': window.artefacts, 'first': window.first, 'last': window.last,
        'runs': baseline.runs, 'unresolved_testcases': baseline.unresolved,
        'unattributed_tests': baseline.unattributed, 'measured_on': measured_on,
    }


def render_json(baseline: Baseline, *, measured_on: str) -> str:
    """The committed baseline document: deterministic, with seconds rounded to 3 decimals."""
    modules = {
        module: {cost_class.label: _cell_json(cell) for cost_class, cell in classes.items()}
        for module, classes in baseline.cells.items()
    }
    document = {
        '_README': BASELINE_README,
        'schema_version': SCHEMA_VERSION,
        'evidence': _evidence_json(baseline, measured_on),
        'ratchet': {
            module: {label: cell['case_seconds'] for label, cell in classes.items()}
            for module, classes in modules.items()
        },
        'modules': modules,
    }
    return json.dumps(document, indent=2, sort_keys=True) + '\n'
