"""Static guard: every pytest marker APPLIED under orchestrator/tests/ must be
REGISTERED, so a typo (e.g. ``@pytest.mark.slwo``) fails loudly at collection
instead of silently degrading to an unknown-marker warning forever (task 3532,
follow-up to task 3506 — escalation agent-followup-3506).

WHY NOT ``--strict-markers``. The task offered two options; this module is
option (b), and the choice was a MEASUREMENT, not a preference. On pytest
9.0.3 (the version this project resolves), ``--strict-markers`` placed in
``[tool.pytest.ini_options] addopts`` is INERT: a planted
``@pytest.mark.slwo`` test collects clean, emits only
``PytestUnknownMarkWarning``, and PASSES — exit 0 — even though
``pytestconfig.option.strict_markers`` reads True and ``getini('addopts')``
contains the flag, i.e. addopts IS parsed and the option IS set; it simply
does not gate collection. The identical flag on the COMMAND LINE does gate:
``Failed: 'slwo' not found in `markers` configuration option``, exit 2.
Reproduced in a bare, conftest-free project on pytest 9.0.3, in both the
addopts string form and the TOML-list form. Shipping ``--strict-markers`` in
addopts would therefore look like enforcement while enforcing nothing — worse
than doing nothing, since it would stop the next reader from looking. See
``orchestrator/pyproject.toml``'s comment above ``markers = [`` for the short
version of this note.

WHAT "REGISTERED" MEANS. The effective set from ``Config.getini('markers')``
— NOT a ``tomllib`` read of pyproject.toml's ``markers`` list.
``real_psi_reader`` is registered dynamically at ``tests/conftest.py:403``
(task 2418) via ``config.addinivalue_line('markers', ...)``, deliberately
outside pyproject.toml's locked scope; a TOML-only comparison would
false-fail on it. ``test_conftest_registered_markers_count_as_registered``
below pins this so the guard can't later be "simplified" back into a
TOML-only read.

WHY A STATIC DISK SWEEP, not a ``pytest_collection_modifyitems`` / live
``session.items`` walk. ``verify_plan.classify_file`` is purely path-based,
so a diff touching only THIS file produces a FILE_SCOPED run of exactly this
file; ``session.items`` would then hold only this module's own items, and the
guard would pass while checking nothing else — the exact silent-vacuity trap
this repo refuses (cf. ``test_warm_lane_bash_bucket_placement.py``). A disk
sweep of every ``*.py`` under the tests tree reads every file regardless of
what a given invocation happened to collect.

RESIDUAL GAPS, deliberately out of scope and recorded rather than silently
omitted:
* a typo inside an ``-m`` EXPRESSION (``-m 'not slwo'``) stays silent —
  pytest never validates marker EXPRESSIONS, under ``--strict-markers`` or
  here;
* ``pytest.param(marks=...)`` and ``item.add_marker(...)`` are not swept —
  zero uses under ``orchestrator/tests/`` today (grep-verified);
* an aliased pytest import (``import pytest as _pytest``) would not be
  recognised as a marker application — two such aliases exist today
  (test_overlap_footprint.py, test_multihost_verify_integration.py) but both
  use the alias only for ``.raises``, never ``.mark``, so this is a real but
  currently-inert gap;
* sibling packages (shared, fused-memory, escalation) have their own markers
  (e.g. ``integration``) and no equivalent guard, except for ``defect`` and
  ``criterion``: ``TestDefectMarkersRegisteredInEveryMember`` requires both in
  the root pyproject and in every ``[tool.uv.workspace]`` member's.

This module is built in two halves, in that order: unit tests of the pure
static helpers against synthetic strings/trees (``TestAppliedMarkerNames``,
``TestUnregisteredMarkers``), then the wired guard against the REAL tree and
the REAL pytest config (``TestMarkerRegistrationDrift``).
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from _orch_helpers import ORCH_DIR, ORCH_PYPROJECT
from _tree_scan import (
    ORCHESTRATOR_TESTS,
    TESTS_DIR,
    TREE_PASS_XDIST_GROUP,
    ParsedModule,
    TreeAnalysis,
    TreePass,
    python_files,
)
from shared.pytest_mark_grammar import mark_elements, marker_name, pytestmark_value
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

# The family mark and shared group: shared/src/shared/whole_tree_guard_family.py::WHOLE_TREE_SCAN_TEST_TIMEOUT, _tree_scan.py.
pytestmark = [
    pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT),
    pytest.mark.xdist_group(TREE_PASS_XDIST_GROUP),
    pytest.mark.medium,
]


def _applied_marker_names(source: str) -> frozenset[str]:
    """Every pytest marker name *source* APPLIES via a decorator or ``pytestmark``.

    An UPPER-BOUND sweep: walked with ``ast.walk`` (not just ``tree.body``),
    so class-level ``pytestmark`` and decorators on nested classes are
    reached — the deliberate difference from
    ``orchestrator.pytest_markers.module_level_marker_names``, which walks
    only ``tree.body`` because its contract is a module-wide LOWER bound.
    Collects from two node kinds: the ``decorator_list`` of every
    ``FunctionDef``/``AsyncFunctionDef``/``ClassDef``, and the value of any
    ``Assign``/``AnnAssign`` binding the name ``pytestmark`` (unpacking a
    ``List``/``Tuple`` value into its elements).

    KNOWN LIMITATIONS, acknowledged rather than silently omitted:
    ``pytest.param(marks=...)`` and ``item.add_marker(...)`` are not swept —
    zero uses under ``orchestrator/tests/`` today (grep-verified); nor is a
    marker applied through an aliased pytest import
    (``import pytest as _pytest``) — two such aliases exist today
    (test_overlap_footprint.py, test_multihost_verify_integration.py) but
    both use the alias only for ``.raises``, never ``.mark``, so this is a
    real but currently-inert gap.

    LOUD ON FAILURE — the OPPOSITE of ``pytest_markers``' fail-safe polarity:
    a ``SyntaxError`` from ``ast.parse`` is left to propagate rather than
    being swallowed into an empty set, because a silent empty set here would
    make a drift guard built on top of this silently vacuous.
    """
    return _applied_marker_names_in(ast.parse(source))


def _applied_marker_names_in(tree: ast.Module) -> frozenset[str]:
    """:func:`_applied_marker_names` over an already-parsed module."""
    elements: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            elements.extend(node.decorator_list)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            value = pytestmark_value(node)
            if value is not None:
                elements.extend(mark_elements(value))
    return frozenset(name for name in map(marker_name, elements) if name is not None)


def _registered_marker_names(ini_lines: Sequence[str]) -> frozenset[str]:
    """Normalises ``Config.getini('markers')`` entries exactly as pytest's own
    ``MarkGenerator`` does: ``line.split(':', 1)[0].split('(', 1)[0].strip()``.

    Needed because a custom entry arrives as ``'slow: marks heavyweight ...'``
    while a builtin arrives WITH a call signature, e.g. ``'parametrize(argnames,
    argvalues): call a test ...'`` — the second split strips that signature
    too. A bare name with neither shape is returned unchanged (stripped).
    """
    return frozenset(line.split(':', 1)[0].split('(', 1)[0].strip() for line in ini_lines)


def _module_applied_markers(module: ParsedModule) -> frozenset[str]:
    return _applied_marker_names_in(module.tree)


ANALYSIS = TreeAnalysis(
    name=Path(__file__).stem, files=ORCHESTRATOR_TESTS, extract=_module_applied_markers,
)
TREE_ANALYSES = (ANALYSIS,)


def _markers_by_file(facts: Mapping[Path, frozenset[str]], root: Path) -> dict[str, set[str]]:
    """``{marker_name: {paths relative to *root*}}`` folded from per-file facts."""
    applied: dict[str, set[str]] = {}
    for path, names in facts.items():
        relative = str(path.relative_to(root))
        for name in names:
            applied.setdefault(name, set()).add(relative)
    return applied


def _sweep_applied_markers(tests_dir: Path) -> dict[str, set[str]]:
    """``{marker_name: {relative file paths}}`` for EVERY marker applied
    anywhere under *tests_dir* — unfiltered by any notion of "registered".

    Runs this module's own :data:`ANALYSIS` over every ``*.py`` under
    *tests_dir* from DISK, never pytest's own collection, so the result does
    not depend on what any one invocation happened to collect (see the module
    docstring's rejected-alternative note). Reported paths are relative to
    *tests_dir*. A file that fails to read or parse fails the pass loudly,
    naming it — never swallowed, never silently skipped, the same
    loud-on-failure polarity as ``_applied_marker_names`` itself.
    """
    analysis = dataclasses.replace(ANALYSIS, files=functools.partial(python_files, tests_dir))
    return _markers_by_file(TreePass.run((analysis,)).facts(analysis), tests_dir.resolve())


def _unregistered_markers(tests_dir: Path, registered: frozenset[str]) -> dict[str, set[str]]:
    """``{marker_name: {relative file paths}}`` for every marker applied under
    *tests_dir* that is absent from *registered*.

    A thin filter over :func:`_sweep_applied_markers` — see that function for
    the sweep-and-loud-failure contract this delegates to. Returns ``{}``
    when every applied marker is registered.
    """
    swept = _sweep_applied_markers(tests_dir)
    return {name: files for name, files in swept.items() if name not in registered}


class TestAppliedMarkerNames:
    """``_applied_marker_names(source: str) -> frozenset[str]``.

    Every marker name a module APPLIES via a decorator (function or class) or
    a ``pytestmark`` assignment (module- or class-level). Pure: parses a
    source string, touches no filesystem. Unlike
    ``orchestrator.pytest_markers.module_level_marker_names`` — a LOWER-BOUND
    walk of ``tree.body`` only, by design, because it feeds a widen-only
    decision — this is an UPPER-BOUND sweep that also reaches class-level
    ``pytestmark`` and decorators on nested classes, because for a drift
    guard under-sweeping is the unsafe direction: a missed marker is missed
    drift.
    """

    # -- application forms that occur for real under orchestrator/tests/ ------

    def test_bare_function_decorator(self):
        """``@pytest.mark.slow`` — mirrors
        test_verify_plan_integration.py::test_scoped_pytest_producer_and_runner_agree_on_scope.
        """
        source = (
            'import pytest\n\n\n'
            '@pytest.mark.slow\n'
            'def test_scoped_pytest_producer_and_runner_agree_on_scope():\n'
            '    pass\n'
        )
        assert _applied_marker_names(source) == frozenset({'slow'})

    def test_call_form_function_decorator(self):
        """``@pytest.mark.timeout(120)`` — mirrors
        test_warm_lane_bash_bucket_placement.py:228."""
        source = (
            'import pytest\n\n\n'
            '@pytest.mark.timeout(120)\n'
            'def test_the_configured_lane_command_actually_collects_the_bucket():\n'
            '    pass\n'
        )
        assert _applied_marker_names(source) == frozenset({'timeout'})

    def test_class_decorator(self):
        """A marker decorator applied directly to a test class."""
        source = (
            'import pytest\n\n\n'
            "@pytest.mark.usefixtures('x')\n"
            'class TestThing:\n'
            '    def test_it(self):\n'
            '        pass\n'
        )
        assert _applied_marker_names(source) == frozenset({'usefixtures'})

    def test_module_level_pytestmark_bare(self):
        """``pytestmark = pytest.mark.asyncio`` — mirrors
        test_provenance_gate_integration.py:46."""
        source = 'import pytest\n\npytestmark = pytest.mark.asyncio\n'
        assert _applied_marker_names(source) == frozenset({'asyncio'})

    def test_module_level_pytestmark_list(self):
        """Verbatim shape of test_warm_lane_bash_suite.py:240-244."""
        source = (
            'import pytest\n\n'
            'pytestmark = [\n'
            '    pytest.mark.warm_lane_bash,\n'
            '    pytest.mark.timeout(120),\n'
            "    pytest.mark.xdist_group('warm_lane_bash'),\n"
            ']\n'
        )
        assert _applied_marker_names(source) == frozenset({
            'warm_lane_bash', 'timeout', 'xdist_group',
        })

    def test_module_level_pytestmark_tuple(self):
        source = 'import pytest\n\npytestmark = (pytest.mark.asyncio, pytest.mark.slow)\n'
        assert _applied_marker_names(source) == frozenset({'asyncio', 'slow'})

    def test_module_level_pytestmark_annotated_assignment(self):
        """``pytestmark: list = [...]`` — the ``AnnAssign``-with-value
        spelling ``shared.pytest_mark_grammar.pytestmark_value``'s docstring
        documents but which no prior case here exercised (reviewer finding,
        task 3532 amendment pass)."""
        source = 'import pytest\n\npytestmark: list = [pytest.mark.slow]\n'
        assert _applied_marker_names(source) == frozenset({'slow'})

    def test_module_level_pytestmark_bare_annotation_binds_nothing(self):
        """``pytestmark: list`` with NO value binds nothing — the other
        ``pytestmark_value``-documented ``AnnAssign`` case with no prior
        coverage (reviewer finding, task 3532 amendment pass). This is the
        branch that would silently under-sweep if it ever regressed to
        treating a bare annotation as an applied marker.
        """
        source = 'import pytest\n\npytestmark: list\n'
        assert _applied_marker_names(source) == frozenset()

    def test_class_level_pytestmark(self):
        """``pytestmark = pytest.mark.asyncio`` bound INSIDE a class body —
        mirrors test_stranded_verified_green.py:267
        (``class TestDetectVerifiedGreen: pytestmark = pytest.mark.asyncio``).
        This is precisely the form ``module_level_marker_names`` deliberately
        excludes (``tree.body``-only); this extractor must NOT exclude it.
        """
        source = (
            'import pytest\n\n\n'
            'class TestDetectVerifiedGreen:\n'
            '    pytestmark = pytest.mark.asyncio\n\n'
            '    async def test_positive_match(self):\n'
            '        pass\n'
        )
        assert _applied_marker_names(source) == frozenset({'asyncio'})

    def test_multiple_stacked_decorators(self):
        source = (
            'import pytest\n\n\n'
            '@pytest.mark.slow\n'
            '@pytest.mark.timeout(30)\n'
            'def test_thing():\n'
            '    pass\n'
        )
        assert _applied_marker_names(source) == frozenset({'slow', 'timeout'})

    # -- negative cases: must yield NO names -----------------------------------

    def test_marker_name_inside_a_string_literal_is_ignored(self):
        """The exact trap AST protects against. test_pytest_marker_deselection.py
        embeds real marker shapes as SYNTHETIC SOURCE STRING CONSTANTS at its
        lines 376/481/661 (e.g. ``_MARKED_SOURCE = 'import pytest\\npytestmark
        = pytest.mark.warm_lane_bash\\n...'``). A grep sweep would misread
        that line as an applied marker; ast sees an ``ast.Constant`` string
        and correctly ignores it — this is why AST is used instead of grep.
        """
        source = (
            "_MARKED_SOURCE = 'import pytest\\npytestmark = "
            "pytest.mark.warm_lane_bash\\n\\n\\ndef test_x():\\n    pass\\n'\n"
        )
        assert _applied_marker_names(source) == frozenset()

    def test_unrelated_attribute_chain_is_ignored(self):
        source = (
            'import other\n\n\n'
            '@other.mark.thing\n'
            'def test_thing():\n'
            '    pass\n'
        )
        assert _applied_marker_names(source) == frozenset()

    def test_functools_wraps_decorator_is_ignored(self):
        source = (
            'import functools\n\n\n'
            'def _identity(f):\n'
            '    return f\n\n\n'
            '@functools.wraps(_identity)\n'
            'def test_thing():\n'
            '    pass\n'
        )
        assert _applied_marker_names(source) == frozenset()

    def test_pytestmark_named_local_with_non_marker_value_is_ignored(self):
        """A ``pytestmark``-named local whose value is not a marker access."""
        source = (
            'def f():\n'
            "    pytestmark = 'not a real marker'\n"
            '    return pytestmark\n'
        )
        assert _applied_marker_names(source) == frozenset()

    # -- loud failure: the OPPOSITE of pytest_markers.py's swallow policy -----

    def test_syntax_error_raises_not_swallowed(self):
        """Opposite of ``orchestrator.pytest_markers``' fail-safe polarity: a
        silent empty set here would be a silently-vacuous drift guard, so an
        unparseable file must RAISE rather than resolve to "no markers".
        """
        with pytest.raises(SyntaxError):
            _applied_marker_names('def f(:\n    pass\n')


class TestUnregisteredMarkers:
    """``_registered_marker_names`` and ``_unregistered_markers`` — the
    drift-diff half, unit-tested against synthetic ini lines and synthetic
    ``tmp_path`` trees. This is the efficacy proof that the guard can
    actually FAIL: the real tree (wired in ``TestMarkerRegistrationDrift``
    below) is green on arrival by construction, since every marker in use
    today is already registered.
    """

    # -- _registered_marker_names: pytest's own MarkGenerator normalisation ---
    # Real shapes taken verbatim (as a prefix) from a live
    # ``pytestconfig.getini('markers')`` probe of this project.

    def test_colon_form_strips_the_description(self):
        line = (
            'slow: marks heavyweight tests that shell out to real subprocesses '
            '(uv run pytest, plan-tools MCP servers) rather than mocking them, '
            'so they run materially slower than the rest of the suite.'
        )
        assert _registered_marker_names([line]) == frozenset({'slow'})

    def test_paren_form_strips_the_call_signature_and_the_description(self):
        """Builtins arrive with a call signature, e.g. ``parametrize(argnames,
        argvalues): call a test ...`` — the second split exists for this."""
        line = (
            'parametrize(argnames, argvalues): call a test function multiple '
            'times passing in different arguments in turn.'
        )
        assert _registered_marker_names([line]) == frozenset({'parametrize'})

    def test_bare_name_with_no_description(self):
        assert _registered_marker_names(['anyio']) == frozenset({'anyio'})

    def test_whitespace_padded_input_is_stripped(self):
        assert _registered_marker_names(['  slow  ']) == frozenset({'slow'})

    def test_multiple_lines_all_normalised(self):
        assert _registered_marker_names(['slow: x', 'parametrize(a): y', 'anyio']) == frozenset({
            'slow', 'parametrize', 'anyio',
        })

    # -- _unregistered_markers: the sweep + diff, over a synthetic tree -------

    def test_a_clean_tree_yields_nothing(self, tmp_path: Path):
        (tmp_path / 'test_ok.py').write_text(
            'import pytest\n\n\n@pytest.mark.slow\ndef test_x():\n    pass\n'
        )
        assert _unregistered_markers(tmp_path, frozenset({'slow'})) == {}

    def test_a_planted_typo_is_reported_with_a_relative_path(self, tmp_path: Path):
        """The task description's own typo example."""
        (tmp_path / 'test_typo.py').write_text(
            'import pytest\n\n\n@pytest.mark.slwo\ndef test_x():\n    pass\n'
        )
        assert _unregistered_markers(tmp_path, frozenset({'slow'})) == {
            'slwo': {'test_typo.py'},
        }

    def test_the_typo_via_class_level_pytestmark_is_also_reported(self, tmp_path: Path):
        (tmp_path / 'test_typo.py').write_text(
            'import pytest\n\n\nclass TestX:\n    pytestmark = pytest.mark.slwo\n'
        )
        assert _unregistered_markers(tmp_path, frozenset({'slow'})) == {
            'slwo': {'test_typo.py'},
        }

    def test_the_same_typo_in_two_files_is_one_key_with_both_paths(self, tmp_path: Path):
        for name in ('test_a.py', 'test_b.py'):
            (tmp_path / name).write_text(
                'import pytest\n\n\n@pytest.mark.slwo\ndef test_x():\n    pass\n'
            )
        assert _unregistered_markers(tmp_path, frozenset({'slow'})) == {
            'slwo': {'test_a.py', 'test_b.py'},
        }

    def test_a_syntax_error_fails_loudly_naming_the_file(self, tmp_path: Path):
        """Never swallowed, never silently skipped — the opposite of
        ``orchestrator.pytest_markers``' fail-safe polarity, same as
        ``_applied_marker_names`` itself."""
        (tmp_path / 'test_broken.py').write_text('def f(:\n    pass\n')
        with pytest.raises(AssertionError, match='test_broken.py'):
            _unregistered_markers(tmp_path, frozenset({'slow'}))

    def test_an_unreadable_file_fails_loudly_naming_the_file(self, tmp_path: Path):
        """The ``OSError`` half of loud failure; the ``SyntaxError`` half is
        the case above (reviewer finding, task 3532 amendment pass). A
        dangling symlink triggers ``FileNotFoundError`` (an ``OSError``
        subclass) on read without being root-UID-dependent the way
        ``chmod(0o000)`` would be (a root process can still read a 0o000
        file, so that path wouldn't reliably raise here) — same technique as
        test_merge_liveness.py's
        ``test_unreadable_or_vanished_entry_does_not_raise``.
        """
        broken = tmp_path / 'test_dangling.py'
        broken.symlink_to(tmp_path / 'does-not-exist-target.py')
        with pytest.raises(AssertionError, match='test_dangling.py: FileNotFoundError'):
            _unregistered_markers(tmp_path, frozenset({'slow'}))

    def test_recurses_into_nested_subdirs_and_ignores_non_py_siblings(self, tmp_path: Path):
        nested = tmp_path / 'nested'
        nested.mkdir()
        (nested / 'test_nested.py').write_text(
            'import pytest\n\n\n@pytest.mark.slwo\ndef test_x():\n    pass\n'
        )
        (tmp_path / 'not_a_test.txt').write_text('pytest.mark.slwo')
        assert _unregistered_markers(tmp_path, frozenset({'slow'})) == {
            'slwo': {'nested/test_nested.py'},
        }


# ---------------------------------------------------------------------------
# The wired guard — REAL tests/ tree vs REAL pytest config
# ---------------------------------------------------------------------------

#: A floor, not an equality — 494 measured at authorship time — so adding
#: test files over time never breaks this guard.
_MIN_EXPECTED_TEST_FILES = 400

#: One witness marker per extraction path this module supports, so a broken
#: extractor that returns an empty/partial set cannot make the drift guard
#: below pass vacuously.
_WITNESS_MARKER_NAMES = frozenset({
    'slow',               # function decorator
    'warm_lane_bash',     # module-level pytestmark, list form
    'real_psi_reader',    # function decorator; registered via conftest.py:403
    'asyncio',            # module-level AND class-level pytestmark
    'timeout',
    'xdist_group',
    'parametrize',
    'exercise_merge_verify',
})

#: Markers CONTRIBUTED BY OPTIONAL PLUGINS, keyed by the plugin name
#: ``PluginManager.hasplugin`` recognises for it — verified live against this
#: project's ``pluginmanager.list_name_plugin()``: 'timeout', 'asyncio',
#: 'xdist', 'anyio' are the registered names, NOT the PyPI distribution names
#: ('pytest-timeout' etc., which ``hasplugin`` does not match). If the owning
#: plugin is disabled for a given invocation (e.g. a debugging ``-p
#: no:timeout`` run), its marker vanishes from ``getini('markers')`` even
#: though nothing in the repo regressed (reviewer finding, task 3532
#: amendment pass — reproduced live: ``uv run pytest
#: tests/test_marker_registration_drift.py -p no:timeout`` alone turns
#: 'timeout' into a reported "unregistered" marker across the 21 files that
#: apply it).
_PLUGIN_PROVIDED_MARKERS = {
    'timeout': 'timeout',
    'asyncio': 'asyncio',
    'xdist_group': 'xdist',
    'anyio': 'anyio',
}


@pytest.fixture(scope='module')
def _real_tree_sweep(tree_pass: TreePass) -> dict[str, set[str]]:
    """The applied-marker map of ``TESTS_DIR``, projected from the shared tree pass."""
    return _markers_by_file(tree_pass.facts(ANALYSIS), TESTS_DIR)


class TestMarkerRegistrationDrift:
    """The deliverable guard, wired to the REAL tests/ tree and REAL config.

    No test here currently fails — every marker applied under
    orchestrator/tests/ today is already registered (task 3532's premise) —
    so this class is green on arrival. Its value is entirely in failing on
    the NEXT typo; ``TestUnregisteredMarkers`` above already carries the
    burden of proving the underlying mechanism can actually fail.
    """

    def test_every_marker_applied_under_tests_is_registered(
        self, pytestconfig, _real_tree_sweep: dict[str, set[str]]
    ):
        """THE guard."""
        registered = _registered_marker_names(pytestconfig.getini('markers'))
        unregistered = {
            name: files for name, files in _real_tree_sweep.items() if name not in registered
        }
        if not unregistered:
            return

        # A marker can look "unregistered" purely because the plugin that
        # contributes it was disabled for THIS invocation (e.g. `-p
        # no:timeout`), not because anything in the repo regressed — that is
        # an invocation artifact, not drift (reviewer finding, task 3532
        # amendment pass).
        disabled_plugin_markers = {
            name: plugin
            for name, plugin in _PLUGIN_PROVIDED_MARKERS.items()
            if name in unregistered and not pytestconfig.pluginmanager.hasplugin(plugin)
        }
        if disabled_plugin_markers.keys() == unregistered.keys():
            pytest.skip(
                f'{sorted(disabled_plugin_markers)} are normally registered '
                f'by plugin(s) {sorted(set(disabled_plugin_markers.values()))}, '
                f"disabled in this invocation, so getini('markers') is "
                f'incomplete here — a `-p no:<plugin>` invocation artifact, '
                f'not evidence of an unregistered marker.'
            )
        note = (
            f' NOTE: {sorted(disabled_plugin_markers)} above may instead be '
            f'a `-p no:<plugin>` invocation artifact '
            f'({sorted(set(disabled_plugin_markers.values()))} disabled) '
            f'rather than a real gap — re-run with default plugin loading '
            f'before editing any source file.'
            if disabled_plugin_markers else ''
        )
        assert unregistered == {}, (
            f'The following pytest markers are applied under {TESTS_DIR} but '
            f'are not registered: {unregistered!r}. A name that looks like a '
            f'typo of an existing marker probably is one. Register it either '
            f"in orchestrator/pyproject.toml's [tool.pytest.ini_options] "
            f"markers list, or via config.addinivalue_line('markers', ...) "
            f'in tests/conftest.py.' + note
        )

    def test_the_sweep_is_not_vacuous(
        self, tree_pass: TreePass, _real_tree_sweep: dict[str, set[str]]
    ):
        """A broken extractor returning ``frozenset()`` would make the guard
        above pass forever. In the spirit of
        test_warm_lane_bash_bucket_placement.py's live ``--collect-only``
        probe, pin that the sweep actually visits the real tree and actually
        finds markers spanning every extraction path this module supports.
        """
        files = tree_pass.facts(ANALYSIS)
        assert len(files) >= _MIN_EXPECTED_TEST_FILES, (
            f'only found {len(files)} .py files under {TESTS_DIR}, expected '
            f'at least {_MIN_EXPECTED_TEST_FILES}. The sweep may be looking '
            f'in the wrong place.'
        )
        missing_witnesses = _WITNESS_MARKER_NAMES - _real_tree_sweep.keys()
        assert not missing_witnesses, (
            f'expected witness markers {sorted(missing_witnesses)} were not '
            f'found while sweeping {TESTS_DIR} — the extractor may be broken.'
        )

    def test_conftest_registered_markers_count_as_registered(self, pytestconfig):
        """Pins the second critical finding: "registered" means the
        EFFECTIVE ``getini('markers')`` set, not a bare ``tomllib`` read of
        pyproject.toml. ``real_psi_reader`` is registered dynamically at
        tests/conftest.py:403 (task 2418), deliberately outside
        pyproject.toml's locked scope.

        The first assertion is structural — ``effective`` is a strict
        superset of the TOML-declared set — rather than naming where any one
        marker lives, so it survives a harmless refactor (e.g. moving
        ``real_psi_reader``'s registration into pyproject.toml itself)
        without going stale. It replaces a prior ``'real_psi_reader' not in
        toml_markers`` assertion that pinned exactly that incidental
        placement detail and would have turned red on such a refactor
        (reviewer finding, task 3532 amendment pass). The second assertion
        still names the concrete marker, so a genuine regression in
        conftest's dynamic registration is still caught by name.
        """
        with ORCH_PYPROJECT.open('rb') as handle:
            toml_data = tomllib.load(handle)
        toml_markers = _registered_marker_names(
            toml_data['tool']['pytest']['ini_options'].get('markers', [])
        )
        effective = _registered_marker_names(pytestconfig.getini('markers'))
        assert effective > toml_markers, (
            "getini('markers') is not a strict superset of pyproject.toml's "
            "markers list — plugin-contributed and/or conftest-registered "
            'markers may have stopped being included in the effective set.'
        )
        assert 'real_psi_reader' in effective, (
            'real_psi_reader is absent from the effective getini(markers) '
            'set — tests/conftest.py may have stopped registering it '
            '(task 2418).'
        )


_ROOT_PYPROJECT = ORCH_DIR.parent / 'pyproject.toml'
_DEFECT_TEST_MARKERS = frozenset({'defect', 'criterion'})
_MEMBERS_NAMED_BY_THE_TASK = frozenset({
    'client-feed', 'cockpit', 'dashboard', 'escalation',
    'fused-memory', 'orchestrator', 'sampler', 'shared',
})


def _load_toml(path: Path) -> dict:
    with path.open('rb') as handle:
        return tomllib.load(handle)


def _workspace_members() -> list[str]:
    return _load_toml(_ROOT_PYPROJECT)['tool']['uv']['workspace']['members']


class TestDefectMarkersRegisteredInEveryMember:
    """``defect`` and ``criterion`` are registered in every pytest config of the workspace.

    The injected plugin registers both at run time, but a local run has no
    plugin, so each member registers them itself (plans/defect-tests-prd.md
    decision 19). The member list is read from the root pyproject's
    ``[tool.uv.workspace]`` table, never hard-coded.
    """

    def test_root_and_every_member_register_both_markers(self):
        pyprojects = [_ROOT_PYPROJECT] + [
            ORCH_DIR.parent / member / 'pyproject.toml' for member in _workspace_members()
        ]
        registered_by_file = {
            str(path.relative_to(ORCH_DIR.parent)): _registered_marker_names(
                _load_toml(path).get('tool', {}).get('pytest', {}).get('ini_options', {}).get('markers', []),
            )
            for path in pyprojects
        }
        missing = {
            name: sorted(_DEFECT_TEST_MARKERS - registered)
            for name, registered in registered_by_file.items()
            if _DEFECT_TEST_MARKERS - registered
        }
        assert missing == {}, (
            f'These pyprojects do not register the defect-test markers: {missing!r}. '
            'Add the missing entries to [tool.pytest.ini_options].markers.'
        )

    def test_the_member_list_is_not_vacuous(self):
        absent = _MEMBERS_NAMED_BY_THE_TASK - set(_workspace_members())
        assert not absent, f'workspace members {sorted(absent)} were not read from {_ROOT_PYPROJECT}'
