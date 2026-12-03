"""Rule D ``timing-dependence``: a test whose verdict depends on how fast the host runs.

Stance (task 8254): timing belongs in a test only as the BEHAVIOUR under test,
and then on an injected or virtual clock in-process, or against a real child by
that child's own time.  Sleeping until something is ready never belongs.

Legs, each one site:
  SLEEP: a ``time.sleep`` / ``asyncio.sleep`` call through the module.
  ELAPSED_ASSERT: an assert comparing a REAL elapsed time with a numeric literal.
    A real clock read is the ``time`` module's or an event loop's, never an
    injected clock's, so the sanctioned ``fake_clock`` path is never a site.
    Names resolve through bindings in the assert's own innermost function.
  LITERAL_DEADLINE: a non-zero numeric literal bound to a wall-clock DEADLINE
    PARAMETER: ``timeout=`` on any call but a constructor or a pytest mark,
    ``asyncio.wait_for``'s positional timeout, ``asyncio.timeout``'s delay (one
    site per block), or a real clock read plus a literal.  Keyed on the
    parameter, never on a callee list or a size threshold: a list or a
    threshold cannot catch what lies outside it (Rule C's ruling, task 2376).
    A node the caller already reported as Rule C's is not a second site here,
    nor is a clock-plus-literal written directly as one of its arguments
    (``asyncio.timeout_at(loop.time() + 5)``): one site, one code, one remedy.

Escape: ONLY ``@pytest.mark.timing(reason='<non-blank literal>')``, on any
enclosing def or class, a class-body ``pytestmark`` or the module ``pytestmark``.
A mark on a helper def or a fake class is inert at runtime, so it reaches
module-level helpers with no second mechanism.  Rule D has no per-site noqa
code: one suppression mechanism per rule.  A ``@virtual_clock_test`` span, or an
``async def`` that its own enclosing scope runs as
``run_on_virtual_clock(<name>(...))``, covers every kind except a real-thread
``time.sleep``, which is real time even on a virtual loop.

Budget: a shrink-only per-file baseline of uncovered violations,
``_timing_dependence_debt.py::TIMING_DEPENDENCE_DEBT``, applied after coverage.

Hang floor: a literal sleep of ``HANG_SIMULATOR_FLOOR_SECS`` or more, or inf,
simulates a hang.  A passing test never waits one out, it cancels it, so it
cannot make a verdict load-sensitive; the census found no literal sleep between
30 and 60 s, so the floor separates two populations rather than cutting one.

Residuals: a sleep whose duration is a named constant is not resolved, so it is
a site whatever its value.  An elapsed value read off code under test
(``result.duration_s``) is not seen.  A constructor storing a deadline
(``TimeoutExpired(cmd, timeout=5)``) is excluded, so a class that waits on its
own constructor argument is missed.  An event loop is recognised by name: a
receiver whose name ends in ``loop`` is taken for a real one, so a fake loop
named ``vloop`` reads as a real clock.

Per-node like Rules B and C, so the main checker folds it into its one walk.
Stdlib only, for the reason _lint_cli.py gives.
"""
from __future__ import annotations

import ast
import enum
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

# Sibling import that survives `python3 -I`: see _lint_cli.py's module docstring.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from _lint_cli import DebtAudit, DebtBaseline, DebtEntry, Violation, apply_debt_budget
    from _timing_dependence_debt import TIMING_DEPENDENCE_DEBT
finally:
    del sys.path[0]

_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]

# shared/src: shared/__init__.py is a PEP 562 lazy package, so this stays stdlib-only.
sys.path.insert(0, str(_CHECKOUT_ROOT / 'shared' / 'src'))
try:
    from shared.pytest_mark_grammar import marker_name, pytestmark_elements
finally:
    del sys.path[0]

RULE_CODE = 'timing-dependence'
HANG_SIMULATOR_FLOOR_SECS = 60
TIMING_DEPENDENCE_BUDGETS = DebtBaseline.from_mapping(TIMING_DEPENDENCE_DEBT)

_FAKE_CLOCK_REF = 'shared/src/shared/pytest_fake_clock.py::fake_clock'
_VIRTUAL_CLOCK_REF = 'shared/src/shared/testing_virtual_clock.py::virtual_clock_test'
_OWN_TIME_REF = 'shared/src/shared/testing_own_time.py'
_DEBT_HOME = 'fused-memory/scripts/_timing_dependence_debt.py'
_INV12_DECLARATION = 'fused-memory/tests/test_fused_memory_governed_lists.py::TIMING_DEPENDENCE_BASELINE'
_MARKER_CLAUSE = (
    " Mark the test @pytest.mark.timing(reason='<why>') only when a deadline is the"
    ' behaviour under test; the marker covers only with a non-empty literal reason=.'
)


class TimingKind(enum.Enum):
    SLEEP = 'sleep'
    ELAPSED_ASSERT = 'elapsed assert'
    LITERAL_DEADLINE = 'literal deadline'


class TimingSite(NamedTuple):
    lineno: int
    col_offset: int
    kind: TimingKind
    snippet: str
    is_real_thread_sleep: bool


class ScopeSpan(NamedTuple):
    """The lines of one function, the scope a binding or an assert belongs to."""

    first: int
    last: int


class ClockBinding(NamedTuple):
    """``name = <real clock read>``."""

    name: str
    lineno: int


class ElapsedBinding(NamedTuple):
    """``name = <left> - x``, optionally under a call; *left_name* None means a real read."""

    name: str
    lineno: int
    left_name: str | None


class ElapsedAssertCandidate(NamedTuple):
    """An assert comparing something with a numeric literal, before its names resolve."""

    lineno: int
    col_offset: int
    snippet: str
    direct: bool
    names: tuple[str, ...]
    left_names: tuple[str, ...]


class ClockSafeSpan(NamedTuple):
    """Lines a valid timing mark or a virtual clock covers."""

    first: int
    last: int
    covers_real_thread_sleep: bool


class VirtualClockRun(NamedTuple):
    """``run_on_virtual_clock(<coroutine>(...))``: that coroutine function runs on virtual time."""

    coroutine: str
    lineno: int


class CoroutineDef(NamedTuple):
    """An ``async def``, which a virtual clock run in its enclosing scope covers."""

    name: str
    span: ScopeSpan


class ReportedDeadlineArgument(NamedTuple):
    """Where an arithmetic argument of a node the caller reported as Rule C's starts."""

    lineno: int
    col_offset: int


TimingFact = (
    TimingSite
    | ScopeSpan
    | ClockBinding
    | ElapsedBinding
    | ElapsedAssertCandidate
    | ClockSafeSpan
    | VirtualClockRun
    | CoroutineDef
    | ReportedDeadlineArgument
)


def _numeric_literal(node: ast.expr) -> float | None:
    """The value of an int or float literal, optionally negated; a bool is not numeric."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
        return None
    value = node.value
    return sign * value if isinstance(value, int | float) else None


def _is_infinity(node: ast.expr) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr == 'inf' and isinstance(node.value, ast.Name) and node.value.id == 'math'
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'float'
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and str(node.args[0].value).strip().lower() in ('inf', 'infinity')
    )


_TIME_MODULE_READS = frozenset(
    {'time', 'monotonic', 'perf_counter', 'time_ns', 'monotonic_ns', 'perf_counter_ns'}
)


def _is_event_loop(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id.endswith('loop')
    if isinstance(node, ast.Attribute):
        return node.attr.endswith('loop')
    return (
        isinstance(node, ast.Call)
        and not node.args
        and _module_function(node, ('asyncio',), 'get_running_loop', 'get_event_loop') is not None
    )


def _is_real_clock_read(node: ast.expr) -> bool:
    """A zero-argument read of the ``time`` module's clock or an event loop's."""
    if not isinstance(node, ast.Call) or node.args or node.keywords:
        return False
    func = node.func
    if not isinstance(func, ast.Attribute):
        return False
    if isinstance(func.value, ast.Name) and func.value.id == 'time':
        return func.attr in _TIME_MODULE_READS
    return func.attr == 'time' and _is_event_loop(func.value)


def _module_function(call: ast.Call, modules: Iterable[str], *names: str) -> str | None:
    """The module *call* goes through, when it is ``<module>.<one of names>(...)``."""
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in names and isinstance(func.value, ast.Name):
        return func.value.id if func.value.id in modules else None
    return None


def _sleep_duration(call: ast.Call) -> ast.expr | None:
    if call.args:
        return call.args[0]
    return next((kw.value for kw in call.keywords if kw.arg in ('delay', 'secs')), None)


def _never_waits_real_time(duration: ast.expr) -> bool:
    """A zero sleep only yields; one at or past the floor is a hang simulator."""
    if _is_infinity(duration):
        return True
    value = _numeric_literal(duration)
    return value is not None and (value == 0 or value >= HANG_SIMULATOR_FLOOR_SECS)


def _sleep_site(call: ast.Call) -> TimingSite | None:
    module = _module_function(call, ('time', 'asyncio'), 'sleep')
    if module is None:
        return None
    duration = _sleep_duration(call)
    if duration is not None and _never_waits_real_time(duration):
        return None
    return TimingSite(
        call.lineno, call.col_offset, TimingKind.SLEEP, ast.unparse(call), module == 'time'
    )


def _subtraction_left(node: ast.expr) -> ast.expr | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return node.left
    return None


def _is_direct_elapsed(node: ast.expr) -> bool:
    left = _subtraction_left(node)
    return left is not None and _is_real_clock_read(left)


def _binding(node: ast.Assign | ast.AnnAssign) -> tuple[str, ast.expr] | None:
    """``(name, value)`` for a single-Name-target binding with a value, else None."""
    if isinstance(node, ast.AnnAssign):
        target, value = node.target, node.value
    elif len(node.targets) == 1:
        target, value = node.targets[0], node.value
    else:
        return None
    if not isinstance(target, ast.Name) or value is None:
        return None
    return target.id, value


def _elapsed_left(value: ast.expr) -> ast.expr | None:
    """The left operand of ``<left> - x``, or of one passed first to a call (``round``)."""
    if isinstance(value, ast.Call) and value.args:
        value = value.args[0]
    return _subtraction_left(value)


def _binding_facts(node: ast.Assign | ast.AnnAssign) -> tuple[TimingFact, ...]:
    bound = _binding(node)
    if bound is None:
        return ()
    name, value = bound
    if _is_real_clock_read(value):
        return (ClockBinding(name, node.lineno),)
    left = _elapsed_left(value)
    if left is not None and _is_real_clock_read(left):
        return (ElapsedBinding(name, node.lineno, None),)
    if isinstance(left, ast.Name):
        return (ElapsedBinding(name, node.lineno, left.id),)
    return ()


def _literal_comparisons(test: ast.expr) -> Iterable[list[ast.expr]]:
    for node in ast.walk(test):
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            if any(_numeric_literal(operand) is not None for operand in operands):
                yield operands


def _elapsed_assert_candidate(node: ast.Assert) -> ElapsedAssertCandidate | None:
    operands = [operand for found in _literal_comparisons(node.test) for operand in found]
    direct = any(_is_direct_elapsed(operand) for operand in operands)
    names = tuple(operand.id for operand in operands if isinstance(operand, ast.Name))
    lefts = (_subtraction_left(operand) for operand in operands)
    left_names = tuple(left.id for left in lefts if isinstance(left, ast.Name))
    if not (direct or names or left_names):
        return None
    return ElapsedAssertCandidate(
        node.lineno, node.col_offset, ast.unparse(node.test), direct, names, left_names
    )


def _is_deadline_literal(node: ast.expr) -> bool:
    value = _numeric_literal(node)
    return value is not None and value != 0


def _is_constructor(call: ast.Call) -> bool:
    """PEP 8 capitalises a class name, so a capitalised callee stores a deadline rather than waiting."""
    func = call.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ''
    return name.lstrip('_')[:1].isupper()


def _timeout_keyword_deadline(call: ast.Call) -> bool:
    """L1: a ``timeout=`` literal on any call but a constructor or a pytest mark."""
    if not any(kw.arg == 'timeout' and _is_deadline_literal(kw.value) for kw in call.keywords):
        return False
    return not _is_constructor(call) and marker_name(call) is None


def _wait_for_positional_deadline(call: ast.Call) -> bool:
    """L2: ``asyncio.wait_for``'s positional timeout literal."""
    return (
        len(call.args) >= 2
        and _module_function(call, ('asyncio',), 'wait_for') is not None
        and _is_deadline_literal(call.args[1])
    )


def _call_deadline(call: ast.Call) -> TimingSite | None:
    if not (_timeout_keyword_deadline(call) or _wait_for_positional_deadline(call)):
        return None
    return TimingSite(
        call.lineno, call.col_offset, TimingKind.LITERAL_DEADLINE, ast.unparse(call), False
    )


def _timeout_block_delay(item: ast.withitem) -> ast.expr | None:
    call = item.context_expr
    if not isinstance(call, ast.Call) or _module_function(call, ('asyncio',), 'timeout') is None:
        return None
    if call.args:
        return call.args[0]
    return next((kw.value for kw in call.keywords if kw.arg == 'delay'), None)


def _timeout_block_deadline(node: ast.AsyncWith) -> TimingSite | None:
    """L3: an ``async with asyncio.timeout(<literal>)`` block, one site at the block."""
    for item in node.items:
        delay = _timeout_block_delay(item)
        if delay is not None and _is_deadline_literal(delay):
            snippet = ast.unparse(item.context_expr)
            return TimingSite(
                node.lineno, node.col_offset, TimingKind.LITERAL_DEADLINE, snippet, False
            )
    return None


def _clock_plus_literal(node: ast.BinOp) -> TimingSite | None:
    """L4: a real clock read plus a literal, in either order."""
    if not isinstance(node.op, ast.Add):
        return None
    pair = (node.left, node.right)
    if not any(map(_is_real_clock_read, pair)) or not any(map(_is_deadline_literal, pair)):
        return None
    return TimingSite(
        node.lineno, node.col_offset, TimingKind.LITERAL_DEADLINE, ast.unparse(node), False
    )


def _reported_deadline_arguments(calls: Iterable[ast.expr]) -> tuple[TimingFact, ...]:
    """The arithmetic arguments of *calls*: a clock-plus-literal there is the caller's site."""
    return tuple(
        ReportedDeadlineArgument(argument.lineno, argument.col_offset)
        for call in calls
        if isinstance(call, ast.Call)
        for argument in (*call.args, *(keyword.value for keyword in call.keywords))
        if isinstance(argument, ast.BinOp)
    )


def _call_facts(call: ast.Call, *, deadline_already_reported: bool) -> tuple[TimingFact, ...]:
    sleep = _sleep_site(call)
    if sleep is not None:
        return (sleep,)
    if deadline_already_reported:
        return _reported_deadline_arguments((call,))
    run = _virtual_clock_run(call)
    if run is not None:
        return (run,)
    return _optional(_call_deadline(call))


def _async_with_facts(
    node: ast.AsyncWith, *, deadline_already_reported: bool
) -> tuple[TimingFact, ...]:
    if deadline_already_reported:
        return _reported_deadline_arguments(item.context_expr for item in node.items)
    return _optional(_timeout_block_deadline(node))


def _is_valid_timing_mark(element: ast.expr) -> bool:
    """``pytest.mark.timing(reason='<non-blank literal>')``, and nothing looser."""
    if not isinstance(element, ast.Call) or marker_name(element) != 'timing':
        return False
    reason = next((kw.value for kw in element.keywords if kw.arg == 'reason'), None)
    return (
        isinstance(reason, ast.Constant)
        and isinstance(reason.value, str)
        and bool(reason.value.strip())
    )


def _names_virtual_clock(node: ast.expr, name: str) -> bool:
    """*node* is testing_virtual_clock's *name*, bare or through a module attribute."""
    if isinstance(node, ast.Name):
        return node.id == name
    return isinstance(node, ast.Attribute) and node.attr == name


def _is_virtual_clock_decorator(decorator: ast.expr) -> bool:
    return _names_virtual_clock(decorator, 'virtual_clock_test')


def _virtual_clock_run(call: ast.Call) -> VirtualClockRun | None:
    if len(call.args) != 1 or not _names_virtual_clock(call.func, 'run_on_virtual_clock'):
        return None
    scenario = call.args[0]
    if not isinstance(scenario, ast.Call) or not isinstance(scenario.func, ast.Name):
        return None
    return VirtualClockRun(scenario.func.id, call.lineno)


def _span(node: ast.stmt, *, covers_real_thread_sleep: bool) -> ClockSafeSpan:
    return ClockSafeSpan(node.lineno, node.end_lineno or node.lineno, covers_real_thread_sleep)


def _definition_coverage(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> ClockSafeSpan | None:
    marks = list(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        marks += pytestmark_elements(node.body)
    if any(map(_is_valid_timing_mark, marks)):
        return _span(node, covers_real_thread_sleep=True)
    if not isinstance(node, ast.ClassDef) and any(
        map(_is_virtual_clock_decorator, node.decorator_list)
    ):
        return _span(node, covers_real_thread_sleep=False)
    return None


def _module_coverage(node: ast.Module) -> ClockSafeSpan | None:
    if not node.body or not any(map(_is_valid_timing_mark, pytestmark_elements(node.body))):
        return None
    return ClockSafeSpan(1, node.body[-1].end_lineno or node.body[-1].lineno, True)


def _function_facts(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[TimingFact, ...]:
    scope = ScopeSpan(node.lineno, node.end_lineno or node.lineno)
    coroutine = CoroutineDef(node.name, scope) if isinstance(node, ast.AsyncFunctionDef) else None
    return (scope, *_optional(coroutine), *_optional(_definition_coverage(node)))


def _optional(fact: TimingFact | None) -> tuple[TimingFact, ...]:
    return (fact,) if fact is not None else ()


# Every node type ``timing_facts`` reads.  An exact-type membership test turns away
# the great majority of a walk's nodes in one lookup, where the isinstance chain
# below would make eight checks for each.
_FACT_NODE_TYPES = frozenset({
    ast.Call,
    ast.BinOp,
    ast.AsyncWith,
    ast.Assign,
    ast.AnnAssign,
    ast.Assert,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Module,
})


def timing_facts(node: ast.AST, *, deadline_already_reported: bool) -> tuple[TimingFact, ...]:
    """Rule D's facts about ONE node of a walk; ``timing_violations`` resolves them per file."""
    if type(node) not in _FACT_NODE_TYPES:
        return ()
    if isinstance(node, ast.Call):
        return _call_facts(node, deadline_already_reported=deadline_already_reported)
    if isinstance(node, ast.BinOp):
        return _optional(_clock_plus_literal(node))
    if isinstance(node, ast.AsyncWith):
        return _async_with_facts(node, deadline_already_reported=deadline_already_reported)
    if isinstance(node, ast.Assign | ast.AnnAssign):
        return _binding_facts(node)
    if isinstance(node, ast.Assert):
        return _optional(_elapsed_assert_candidate(node))
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return _function_facts(node)
    if isinstance(node, ast.ClassDef):
        return _optional(_definition_coverage(node))
    if isinstance(node, ast.Module):
        return _optional(_module_coverage(node))
    return ()


def _innermost_scope(lineno: int, spans: Iterable[ScopeSpan]) -> ScopeSpan | None:
    """The smallest function span holding *lineno*; None is module scope."""
    holding = [span for span in spans if span.first <= lineno <= span.last]
    return min(holding, key=lambda span: (span.last - span.first, -span.first), default=None)


class _ScopedClockNames(NamedTuple):
    """A file's clock and elapsed bindings, each keyed by (innermost scope, name)."""

    clocks: frozenset[tuple[ScopeSpan | None, str]]
    elapsed_lefts: dict[tuple[ScopeSpan | None, str], tuple[str | None, ...]]

    def is_clock(self, scope: ScopeSpan | None, name: str) -> bool:
        return (scope, name) in self.clocks

    def is_real_elapsed(self, scope: ScopeSpan | None, name: str) -> bool:
        lefts = self.elapsed_lefts.get((scope, name), ())
        return any(left is None or self.is_clock(scope, left) for left in lefts)


def _scoped_clock_names(facts: Iterable[TimingFact], spans: list[ScopeSpan]) -> _ScopedClockNames:
    clocks: set[tuple[ScopeSpan | None, str]] = set()
    elapsed: dict[tuple[ScopeSpan | None, str], tuple[str | None, ...]] = {}
    for fact in facts:
        if isinstance(fact, ClockBinding):
            clocks.add((_innermost_scope(fact.lineno, spans), fact.name))
        elif isinstance(fact, ElapsedBinding):
            key = (_innermost_scope(fact.lineno, spans), fact.name)
            elapsed[key] = (*elapsed.get(key, ()), fact.left_name)
    return _ScopedClockNames(frozenset(clocks), elapsed)


def _is_elapsed_assert(
    candidate: ElapsedAssertCandidate, names: _ScopedClockNames, spans: list[ScopeSpan]
) -> bool:
    if candidate.direct:
        return True
    scope = _innermost_scope(candidate.lineno, spans)
    return any(
        names.is_real_elapsed(scope, name) for name in candidate.names + candidate.left_names
    ) or any(names.is_clock(scope, name) for name in candidate.left_names)


def _elapsed_assert_sites(facts: tuple[TimingFact, ...]) -> list[TimingSite]:
    candidates = [fact for fact in facts if isinstance(fact, ElapsedAssertCandidate)]
    if not candidates:
        return []
    spans = [fact for fact in facts if isinstance(fact, ScopeSpan)]
    names = _scoped_clock_names(facts, spans)
    return [
        TimingSite(c.lineno, c.col_offset, TimingKind.ELAPSED_ASSERT, c.snippet, False)
        for c in candidates
        if _is_elapsed_assert(c, names, spans)
    ]


def _virtual_clock_run_spans(facts: tuple[TimingFact, ...]) -> list[ClockSafeSpan]:
    """Each ``async def`` run on the virtual clock by name from its own enclosing scope."""
    runs = [fact for fact in facts if isinstance(fact, VirtualClockRun)]
    if not runs:
        return []
    spans = [fact for fact in facts if isinstance(fact, ScopeSpan)]
    run_keys = {(_innermost_scope(run.lineno, spans), run.coroutine) for run in runs}
    return [
        ClockSafeSpan(fact.span.first, fact.span.last, covers_real_thread_sleep=False)
        for fact in facts
        if isinstance(fact, CoroutineDef)
        and (_enclosing_scope(fact.span, spans), fact.name) in run_keys
    ]


def _enclosing_scope(span: ScopeSpan, spans: list[ScopeSpan]) -> ScopeSpan | None:
    return _innermost_scope(span.first, [other for other in spans if other != span])


def _is_covered(site: TimingSite, spans: Iterable[ClockSafeSpan]) -> bool:
    return any(
        span.first <= site.lineno <= span.last
        and (span.covers_real_thread_sleep or not site.is_real_thread_sleep)
        for span in spans
    )


def _is_reported_by_the_caller(site: TimingSite, reported: frozenset[tuple[int, int]]) -> bool:
    return site.kind is TimingKind.LITERAL_DEADLINE and (site.lineno, site.col_offset) in reported


def uncovered_timing_sites(facts: Iterable[TimingFact]) -> list[TimingSite]:
    """The sites among *facts*, a whole file's, that no coverage excuses."""
    facts = tuple(facts)
    sites = [fact for fact in facts if isinstance(fact, TimingSite)]
    sites += _elapsed_assert_sites(facts)
    safe = [fact for fact in facts if isinstance(fact, ClockSafeSpan)]
    safe += _virtual_clock_run_spans(facts)
    reported = frozenset(
        (fact.lineno, fact.col_offset) for fact in facts if isinstance(fact, ReportedDeadlineArgument)
    )
    return [
        site
        for site in sites
        if not _is_covered(site, safe) and not _is_reported_by_the_caller(site, reported)
    ]


def _sleep_msg(site: TimingSite) -> str:
    return (
        f'{RULE_CODE}: `{site.snippet}` sleeps in real time, so the verdict moves with'
        ' host load. Wait on the event, or a polled predicate, the code under test'
        ' signals instead of sleeping until it is ready; to advance time, take the'
        f' fake_clock fixture ({_FAKE_CLOCK_REF}) or run the scenario on'
        f' virtual_clock_test ({_VIRTUAL_CLOCK_REF}).'
        + _MARKER_CLAUSE
        + f' A literal sleep of {HANG_SIMULATOR_FLOOR_SECS} s or more, or inf, simulates'
        ' a hang and is not a site.'
    )


def _elapsed_assert_msg(site: TimingSite) -> str:
    return (
        f'{RULE_CODE}: `assert {site.snippet}` compares a real elapsed time with a'
        ' written number. A wall-clock performance assertion does not belong in a merge'
        ' gate: under load it fails a correct test. Measure time on the fake_clock'
        f' fixture ({_FAKE_CLOCK_REF}) or run the scenario on virtual_clock_test'
        f' ({_VIRTUAL_CLOCK_REF}), and assert the exact virtual elapsed time.'
        + _MARKER_CLAUSE
    )


def _literal_deadline_msg(site: TimingSite) -> str:
    return (
        f'{RULE_CODE}: `{site.snippet}` bounds a wait with a written number of'
        ' wall-clock seconds, so a loaded host expires it while the code under test is'
        ' still correct. Derive the bound from a load-tolerant named constant, or run'
        f' the scenario on virtual_clock_test ({_VIRTUAL_CLOCK_REF}). For a real child'
        f' process, bound it by its own time: {_OWN_TIME_REF}::run_on_own_time in place'
        ' of a subprocess.run timeout, or ::wait_on_own_time for a Popen.'
        + _MARKER_CLAUSE
    )


_MESSAGES = {
    TimingKind.SLEEP: _sleep_msg,
    TimingKind.ELAPSED_ASSERT: _elapsed_assert_msg,
    TimingKind.LITERAL_DEADLINE: _literal_deadline_msg,
}


def _overrun_msg(entry: DebtEntry, found: int) -> str:
    return (
        f'{RULE_CODE}: this file is on the SHRINK-ONLY timing-dependence debt baseline'
        f' with a recorded budget of {entry.budget} violation(s), but {found} were'
        f' found, {found - entry.budget} over budget. The reported sites are the LAST in'
        ' source order: the anchor is positional, not a claim that they are the new ones.'
        ' Fix one by waiting on the event or a polled predicate, the fake_clock fixture'
        f' ({_FAKE_CLOCK_REF}), virtual_clock_test ({_VIRTUAL_CLOCK_REF}) or a bound'
        f' derived from a named constant; for a real child, {_OWN_TIME_REF}.'
        + _MARKER_CLAUSE
        + f' Do NOT raise TIMING_DEPENDENCE_DEBT[{entry.key!r}] in {_DEBT_HOME}.'
    )


def _debt_key(entry: DebtEntry) -> str:
    return f'TIMING_DEPENDENCE_DEBT[{entry.key!r}]'


def _deletion_edit(entry: DebtEntry) -> str:
    return (
        f'delete {_debt_key(entry)} in {_DEBT_HOME}. While other entries remain, the'
        f' INV-12 declaration {_INV12_DECLARATION} is unaffected.'
    )


def _slack_msg(entry: DebtEntry, found: int) -> str:
    key = _debt_key(entry)
    if found == 0:
        edit = f'This file is fully migrated: {_deletion_edit(entry)}'
    else:
        edit = f'Fix: lower {key} from {entry.budget} to {found} in {_DEBT_HOME}.'
    return (
        f'{RULE_CODE}: this file is on the SHRINK-ONLY timing-dependence debt baseline'
        f' with a recorded budget of {entry.budget} violation(s), but only {found} were'
        ' found. A budget above the measurement lets that many NEW timing-dependent'
        f' sites land here silently. {edit}'
    )


def _stale_msg(entry: DebtEntry) -> str:
    return (
        f'{RULE_CODE}: this path is on the SHRINK-ONLY timing-dependence debt baseline'
        f' with a recorded budget of {entry.budget} violation(s), but this scan read no'
        ' file at it: the file was deleted or renamed, or is not one the lint scans. A row'
        f' for a missing path would grandfather {entry.budget} sites in a NEW file created'
        f' there. Fix: {_deletion_edit(entry)} If the file was renamed, its sites now'
        ' report under the new path, each with its own remedy.'
    )


TIMING_DEPENDENCE_AUDIT = DebtAudit(TIMING_DEPENDENCE_BUDGETS, _CHECKOUT_ROOT, _stale_msg)


def timing_violations(
    facts: Iterable[TimingFact], *, filename: str, budgets: DebtBaseline
) -> list[Violation]:
    """Rule D's violations for one file, from every fact its walk produced, after its budget."""
    found = [
        Violation(filename, site.lineno, site.col_offset, _MESSAGES[site.kind](site))
        for site in uncovered_timing_sites(facts)
    ]
    return apply_debt_budget(
        found,
        budgets.entry_for(filename),
        filename=filename,
        build_overrun_msg=_overrun_msg,
        build_slack_msg=_slack_msg,
    )
