"""The single findable home for this suite's steward test-scaffolding invariants.

Consolidation lineage 3461 → 3514 → 3551 → 3647 → 4452.  Task 3461 merged the two
near-identical ``_make_steward`` copies from ``test_suggestion_triage.py`` and
``test_workflow_state_machine_boundary.py``; task 3514 folded in the two that
remained (``test_out_of_band_routing.py``'s, and ``test_steward.py``'s
five-fixture graph); task 3551 examined
``test_workflow_escalated_steward_stall.py``'s ``_make_steward_config`` and left
it standing, propagating only its sandboxed ``project_root`` recipe.

Each of those tasks recorded its findings in PROSE, and each subsequent task
re-litigated them from scratch — which is the evidence that prose alone is not a
durable record.  Task 3647 therefore turns the two standing rulings into
CHECKABLE invariants, matching the ethos the suite already states elsewhere
("Enforced, not merely documented" — ``test_out_of_band_routing.py``'s
``_REVIEW_PROJECT_ROOT`` block, ``conftest.py``'s ``make_steward`` worktree
guard).  Task 4389 extended the lineage one further, adjudicating the 17
absolute-``/tmp`` ``project_root`` literals task 3551's sweep had found and left
classified as "unknown", and turning that ruling into the fourth concern below.
Task 4452 folded the verdict-gate steward site onto ``make_steward``, retiring
its sanction.  Four concerns live here, deliberately in ONE module because the lineage's actual
failure mode is that they keep getting scattered and re-derived:

1. :class:`TestAssertSandboxedProjectRoot` — the contract of
   ``_orch_helpers.assert_sandboxed_project_root``, the shared assertion that
   replaced two drifted inline copies of the sandbox block.
2. ``TestNoInlineSandboxedProjectRootAsserts`` — an AST recurrence guard that no
   module re-implements that block inline (added in step-3).
3. ``TestStewardConstructionSitesAreCensused`` — an AST census guard pinning the
   sanctioned steward-construction sites, each with a recorded reason (step-5).
4. :class:`TestMockWorkflowProjectRootContract` and
   ``TestAbsoluteTmpProjectRootLiteralsAreCensused`` — the contract of the shared
   ``MOCK_WORKFLOW_PROJECT_ROOT`` placeholder, plus a second AST census pinning
   every absolute-``/tmp`` ``project_root`` literal in the tree against an
   allowlist carrying a reason per module (task 4389).  It lands HERE for
   COHESION alone: concerns 1 and 2 are already the ``project_root`` sandbox
   invariant, and a fourth address is exactly the scattering described above.
   NOT for cost, and the distinction matters in a module whose premise is that
   unchecked rationales rot — module membership buys nothing here.  Each
   census is a projection of the one shared tree pass (``_tree_scan.py``),
   wherever it is written.

Modelled on ``test_git_repo_isolation_guard.py``, which is exactly this shape for
the esc-3072-3 incident class: helper unit tests, plus an AST recurrence guard
with synthetic-source detector self-tests, plus a liveness assertion, all in one
module.
"""
from __future__ import annotations

import ast
import dataclasses
import functools
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import NamedTuple
from unittest.mock import MagicMock

import pytest
from _orch_helpers import (
    MOCK_WORKFLOW_PROJECT_ROOT,
    assert_sandboxed_project_root,
)
from _tree_scan import (
    ORCHESTRATOR_TESTS,
    TESTS_DIR,
    TREE_PASS_XDIST_GROUP,
    ParsedModule,
    TreeAnalysis,
    TreePass,
    python_files,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

# The family mark and shared group: shared/src/shared/whole_tree_guard_family.py::WHOLE_TREE_SCAN_TEST_TIMEOUT, _tree_scan.py.
pytestmark = [
    pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT),
    pytest.mark.xdist_group(TREE_PASS_XDIST_GROUP),
    pytest.mark.medium,
]


class TestAssertSandboxedProjectRoot:
    """The full contract of ``_orch_helpers.assert_sandboxed_project_root``.

    Four clauses, each pinned by at least one test below: the value must be a
    real ``Path``, it must be a CREATED directory, it must not be the sandbox
    root itself, and it must resolve strictly below that root.  Clause 2 is
    pinned BOTH ways ``is_dir()`` can fail (a path that does not exist, and one
    that exists as a regular file), and clause 4's ``.resolve()`` calls are
    pinned by the symlink case — without it, a regression that dropped them
    would leave every other test here green while a link under the sandbox
    pointing outside it sailed through.

    Clauses 2 and 3 are the DRIFT RECONCILIATION.  The copy in
    ``test_conftest_helpers.py`` never carried the ``.is_dir()`` clause, and
    NEITHER copy carried the ``!= tmp_path`` strictness clause — ``is_relative_to``
    returns ``True`` for a path against itself, so it alone does not mean
    "strictly below".  Folding the copies onto this helper therefore strengthens
    them rather than levelling them down to the laxest copy, which is the usual
    failure mode when deduplicating drifted assertions.

    Every rejection is an ``AssertionError`` specifically — a sandbox escape must
    read as a test FAILURE, not an error — and every message names the offending
    value, so a report identifies the bad root without a debugger.
    """

    def test_accepts_a_created_directory_strictly_below_the_sandbox(self, tmp_path):
        """The happy path: exactly what ``make_steward`` produces (``tmp_path / 'project'``).

        Returns ``None``; the helper is used for its raise, like its
        ``assert_isolated_git_repo`` sibling.
        """
        project_root = tmp_path / 'project'
        project_root.mkdir()

        assert assert_sandboxed_project_root(project_root, tmp_path) is None

    @pytest.mark.parametrize(
        ('bad', 'type_name'),
        [
            (MagicMock(), 'MagicMock'),
            ('/tmp/project', 'str'),
        ],
        ids=['magicmock', 'str'],
    )
    def test_rejects_a_non_path(self, bad, type_name, tmp_path):
        """Clause 1. A ``MagicMock`` child silently satisfies every ``/``-join the
        steward performs without ever producing a directory, so a mock root
        cannot be caught downstream — only here.  A ``str`` is rejected for the
        same reason in reverse: it has no ``.is_dir()`` / ``.is_relative_to`` to
        check the remaining clauses with.
        """
        with pytest.raises(AssertionError, match=type_name):
            assert_sandboxed_project_root(bad, tmp_path)

    def test_rejects_a_path_that_was_never_created(self, tmp_path):
        """Clause 2 — the one ``test_conftest_helpers.py``'s copy drifted away from.

        The retired ``Path('/tmp/fake-project')`` literal was never created by
        anything, and a dangling ``project_root`` is a latent ``cwd=`` failure the
        moment a test stops patching the invoke seam.
        """
        never_created = tmp_path / 'never-created'

        with pytest.raises(AssertionError, match='never-created'):
            assert_sandboxed_project_root(never_created, tmp_path)

    def test_rejects_a_regular_file(self, tmp_path):
        """Clause 2, the OTHER way ``is_dir()`` fails: the path exists, but is
        not a directory.

        Distinct from the never-created case above and just as plausible — a
        test that has already written ``tmp_path / 'project'`` as a file, then
        hands it over as a root.  ``exists()`` would accept it; ``is_dir()`` is
        what rejects it, so this pins the clause's actual spelling rather than
        the weaker one it could drift to.
        """
        regular_file = tmp_path / 'project'
        regular_file.write_text('not a directory', encoding='utf-8')

        with pytest.raises(AssertionError, match='CREATED directory'):
            assert_sandboxed_project_root(regular_file, tmp_path)

    def test_rejects_a_symlink_under_the_sandbox_pointing_outside_it(self, tmp_path):
        """Clause 4's ``.resolve()`` calls, on BOTH sides — the load-bearing part.

        A symlink created under the sandbox but pointing outside it is
        lexically contained (``link.is_relative_to(sandbox)`` is ``True``) and
        ``is_dir()`` follows it, so clauses 1-3 all pass.  Only resolving both
        sides catches it — and everything the steward writes through such a root
        lands outside the directory pytest's retention sweep reclaims, which is
        the exact escape this helper exists to stop.

        Without this case a regression that dropped ``.resolve()`` (say
        ``resolved = project_root``) would leave every other test in this class
        green.
        """
        sandbox = tmp_path / 'sandbox'
        sandbox.mkdir()
        outside = tmp_path / 'elsewhere'
        outside.mkdir()
        link = sandbox / 'project'
        link.symlink_to(outside, target_is_directory=True)

        # Clauses 1-3 genuinely pass: this is a real, existing, non-root Path.
        assert link.is_dir()
        assert link.is_relative_to(sandbox)

        with pytest.raises(AssertionError, match='elsewhere'):
            assert_sandboxed_project_root(link, sandbox)

    def test_rejects_the_sandbox_root_itself(self, tmp_path):
        """Clause 3 — the strictness clause NEITHER existing copy carried.

        ``Path.is_relative_to`` returns ``True`` for a path against itself, so
        the two folded copies would both have accepted the sandbox root.  This
        is the literal reading of "strictly below", and it matches the spelling
        ``conftest.py``'s ``make_steward`` worktree guard already uses
        (``resolved == root or not resolved.is_relative_to(root)``).
        """
        with pytest.raises(AssertionError, match='strictly below'):
            assert_sandboxed_project_root(tmp_path, tmp_path)

    def test_rejects_an_existing_directory_outside_the_sandbox(self, tmp_path):
        """Clause 4 — the retired ``/tmp/project`` and ``/tmp/fake-project`` failure mode.

        Those literals pointed OUTSIDE the test sandbox, so anything the steward
        wrote relative to ``config.project_root`` escaped pytest's ``tmp_path``
        retention sweep.  The sandbox root here is a SUB-directory of ``tmp_path``
        so the offending root is a real, existing directory (clauses 1-3 all
        pass) and this test can only be satisfied by clause 4 — and nothing is
        created outside the directory pytest reclaims.
        """
        sandbox = tmp_path / 'sandbox'
        sandbox.mkdir()
        outside = tmp_path / 'elsewhere'
        outside.mkdir()

        with pytest.raises(AssertionError, match='elsewhere'):
            assert_sandboxed_project_root(outside, sandbox)

    def test_rejection_message_names_the_sandbox_it_was_checked_against(self, tmp_path):
        """Every message names BOTH the offending value and the root it was
        checked against — a report saying only "not under tmp_path" does not say
        WHICH tmp_path, and the two folded call sites live in different modules.
        """
        outside = tmp_path / 'elsewhere'
        outside.mkdir()
        sandbox = tmp_path / 'sandbox'
        sandbox.mkdir()

        with pytest.raises(AssertionError) as excinfo:
            assert_sandboxed_project_root(outside, sandbox)

        message = str(excinfo.value)
        assert str(outside) in message, f'message must name the offending root: {message}'
        assert str(sandbox) in message, f'message must name the sandbox root: {message}'

    def test_a_non_path_rejection_is_an_assertion_error_not_an_attribute_error(
        self, tmp_path,
    ):
        """Clause ordering is load-bearing: the ``isinstance`` clause must run
        FIRST.  A helper that reached for ``.is_dir()`` on a ``str`` would raise
        ``AttributeError``, which pytest reports as an ERROR rather than a
        failure and buries the actual diagnosis.
        """
        with pytest.raises(AssertionError):
            assert_sandboxed_project_root('/tmp/project', tmp_path)


# ===========================================================================
# Recurrence guard: nobody re-implements the sandbox block inline (task 3647)
# ===========================================================================

_HELPER_NAME = 'assert_sandboxed_project_root'

# The canonical OWNER of the pattern, excluded from the sweep by construction:
# `_orch_helpers.py` is where the block is supposed to live, so matching it
# there would be the guard flagging the fix.  Same shape as
# `test_git_repo_isolation_guard.py`'s single `_TARGET_MODULE` scoping.
_CANONICAL_OWNER = '_orch_helpers.py'

# A sweep that silently parses nothing reads as "zero recurrences".  The tests
# tree holds 532 parseable modules as of task 3647, so this floor sits ~25%
# below the real count: close enough that dropping a meaningful fraction of the
# tree trips it, far enough that ordinary growth and pruning does not.  A floor
# several times below the real size (this was 100) is nearly as blind as no
# floor at all — it would have let a glob regression discard 80% of the tree
# while both liveness tests stayed green.  The tree only grows, so raise this
# when it drifts; do NOT lower it to silence a failure.
_MIN_MODULES_SWEPT = 400


def _mentions(node: ast.AST, name: str) -> bool:
    """True if *name* appears anywhere under *node* as a Name id or attribute."""
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id == name:
            return True
        if isinstance(n, ast.Attribute) and n.attr == name:
            return True
    return False


def _asserts_isinstance_path(func: ast.AST) -> bool:
    """Signal (ii): an ``assert isinstance(X, Path)`` somewhere in *func*.

    This is the DISCRIMINATING conjunct — see `_inline_sandbox_asserts`.
    """
    for node in ast.walk(func):
        if not isinstance(node, ast.Assert):
            continue
        for call in ast.walk(node.test):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == 'isinstance'
                and len(call.args) >= 2
                and isinstance(call.args[1], ast.Name)
                and call.args[1].id == 'Path'
            ):
                return True
    return False


_CONTAINMENT_METHOD = 'is_relative_to'


def _asserts_is_relative_to_tmp_path(func: ast.AST) -> bool:
    """Signal (iii): a NON-NEGATED ``assert ....is_relative_to(<...tmp_path...>)``.

    Both qualifiers are load-bearing, not incidental strictness:

    * non-negated — ``assert not x.is_relative_to(y)`` asserts the OPPOSITE
      invariant (that two paths are disjoint), which this helper does not own;
    * ``tmp_path`` inside the call — a containment assertion against some other
      root (``worktree_base``, ``xdg_home``, …) is a different invariant.
    """
    for node in ast.walk(func):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            continue
        for call in ast.walk(test):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == _CONTAINMENT_METHOD
                and _mentions(call, 'tmp_path')
            ):
                return True
    return False


def _inline_sandbox_asserts(tree: ast.Module) -> list[str]:
    """Functions in *tree* that re-implement the sandboxed-project-root block.

    A hit satisfies ALL THREE signals:

    (i)   mentions ``project_root``;
    (ii)  asserts ``isinstance(X, Path)``;
    (iii) has a non-negated ``is_relative_to(...tmp_path...)`` assert.

    The CONJUNCTION is the design, and signal (ii) is what discriminates.
    Measured over the whole tests tree at the time this guard landed:

    * all three signals → exactly 2 hits, both the real copies, zero false
      positives;
    * dropping signal (ii) → 3 hits, re-admitting
      ``test_scheduler_state.py::test_bare_config_project_root_isolated_to_tmp``,
      which asserts a DERIVED snapshot path is under ``tmp_path`` and checks
      ``project_root`` itself by ``==``, not containment.  It is a genuinely
      different assertion and must not be flagged.

    Two further near-misses are excluded by signal (iii) rather than (ii), and
    are recorded here so a future reader does not "simplify" that signal either:

    * ``test_mcp_lifecycle.py::test_neither_path_is_under_a_sample_project_root``
      — ``assert not queue_dir.is_relative_to(project_root)``: NEGATED, and
      against ``project_root`` / ``xdg_home`` rather than ``tmp_path``;
    * ``test_verify_preexisting_main_break.py::test_real_git_probe_lifecycle``
      — ``worktree_arg.is_relative_to(git_ops.worktree_base)``: a different
      containment root, no ``tmp_path`` in the call.

    A guard with false positives gets weakened or deleted by the next author, so
    every relaxation of this rule costs one of those exclusions.
    """
    offenders: list[str] = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not _mentions(func, 'project_root'):
            continue
        if not _asserts_isinstance_path(func):
            continue
        if not _asserts_is_relative_to_tmp_path(func):
            continue
        offenders.append(f'{func.name}:{func.lineno}')
    return offenders


_Detector = Callable[[ast.Module], list[str]]


class _Census(NamedTuple):
    """One detector's findings over a tree, plus what the pass could NOT parse.

    Findings only, never ``ast`` nodes, so nothing a census returns can keep a
    parsed tree alive.  ``unparseable`` exists so a module can never vanish from
    a guard silently: a swallowed ``SyntaxError`` shrinks the swept set, and a
    shrunken swept set is indistinguishable from "found nothing wrong".  The
    liveness assertions check it is empty rather than trusting the count alone.
    """

    parsed: tuple[str, ...]
    unparseable: tuple[str, ...]
    sites: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True)
class _Unparseable:
    """A module's census fact when it raised ``SyntaxError``, so it can be named rather than dropped."""

    error: str


_CensusFact = tuple[str, ...] | _Unparseable


def _census_analysis(
    detector: _Detector,
    files: Callable[[], Iterable[Path]],
    may_find: Callable[[ParsedModule], bool],
) -> TreeAnalysis[_CensusFact]:
    """*detector* as a tree-pass analysis over *files*.

    A ``SyntaxError`` becomes an :class:`_Unparseable` fact; a decode error
    propagates, which fails the pass loudly rather than shrinking the swept set.
    A module *may_find* rules out has no findings and is not walked; it is
    still parsed first, so an unparseable one is named all the same.
    """
    def extract(module: ParsedModule) -> _CensusFact:
        try:
            tree = module.tree
        except SyntaxError as exc:
            return _Unparseable(str(exc))
        if not may_find(module):
            return ()
        return tuple(detector(tree))

    return TreeAnalysis(name=f'{Path(__file__).stem}:{detector.__name__}', files=files, extract=extract)


def _census_from(facts: Mapping[Path, _CensusFact], root: Path) -> _Census:
    """Project per-file facts into a :class:`_Census` keyed by POSIX path relative to *root*.

    ``sites`` holds only modules with a finding.  No exclusion is applied here:
    that belongs to each consuming guard.
    """
    resolved_root = root.resolve()
    parsed: list[str] = []
    unparseable: list[str] = []
    sites: dict[str, tuple[str, ...]] = {}
    for path, fact in facts.items():
        module = path.relative_to(resolved_root).as_posix()
        if isinstance(fact, _Unparseable):
            unparseable.append(f'{module}: {fact.error}')
            continue
        parsed.append(module)
        if fact:
            sites[module] = fact
    return _Census(tuple(parsed), tuple(unparseable), MappingProxyType(sites))


def _census_tree(root: Path, detector: _Detector) -> _Census:
    """*detector*'s census of every ``*.py`` under *root*, through its own one-analysis pass."""
    analysis = dataclasses.replace(
        _CENSUS_ANALYSES[detector], files=functools.partial(python_files, root),
    )
    return _census_from(TreePass.run((analysis,)).facts(analysis), root)


def _tests_tree_census(tree_pass: TreePass, detector: _Detector) -> _Census:
    """*detector*'s census of this tests tree, projected from the shared pass (``_tree_scan.py``).

    Deliberately UNFILTERED, so each guard applies its own exclusions at use
    time.  The recurrence guard drops the canonical owner.  The tmp-literal
    census must keep it, because ``_orch_helpers.py`` OWNS the canonical
    literal.  Each detector's analysis is registered in ``_CENSUS_ANALYSES``.
    """
    return _census_from(tree_pass.facts(_CENSUS_ANALYSES[detector]), TESTS_DIR)


class TestCensusTree:
    """The seam every census below is built on, driven over a real ``tmp_path``
    tree so no test here triggers a full-tree scan.

    Synthetic sources stay inside string literals: the censuses parse THIS
    module too, and a real construction or assert block here would self-trip.
    """

    def test_it_maps_each_module_to_its_own_findings_and_names_what_did_not_parse(
        self, tmp_path,
    ) -> None:
        (tmp_path / 'a.py').write_text('steward = TaskSteward()\n', encoding='utf-8')
        (tmp_path / 'sub').mkdir()
        (tmp_path / 'sub' / 'b.py').write_text('x = 1\n', encoding='utf-8')
        (tmp_path / 'broken.py').write_text('def f(:\n', encoding='utf-8')

        census = _census_tree(tmp_path, _steward_construction_sites)

        assert census.parsed == ('a.py', 'sub/b.py')
        assert [entry.split(':', 1)[0] for entry in census.unparseable] == ['broken.py']
        assert dict(census.sites) == {'a.py': ('1 (constructs TaskSteward)',)}
        assert not isinstance(census.sites, MutableMapping), (
            'the census is projected from shared facts, so its sites must be read-only'
        )

    def test_it_applies_no_exclusion_of_its_own(self, tmp_path) -> None:
        """Exclusions belong to the consuming guard: the recurrence guard drops the canonical owner, while the tmp-literal census must keep it."""
        (tmp_path / '_orch_helpers.py').write_text(
            'def assert_sandboxed_project_root(project_root, tmp_path):\n'
            '    assert isinstance(project_root, Path)\n'
            '    assert project_root.resolve().is_relative_to(tmp_path.resolve())\n',
            encoding='utf-8',
        )

        census = _census_tree(tmp_path, _inline_sandbox_asserts)

        assert '_orch_helpers.py' in census.sites

    def test_an_undecodable_module_raises_rather_than_dropping_out(
        self, tmp_path,
    ) -> None:
        """Only a ``SyntaxError`` lands in ``unparseable``; a module the pass
        cannot even decode must fail the census loudly, not shrink its swept set."""
        (tmp_path / 'a.py').write_text('x = 1\n', encoding='utf-8')
        (tmp_path / 'undecodable.py').write_bytes(b'x = "\xff\xfe"\n')

        with pytest.raises(AssertionError, match=r'undecodable\.py: UnicodeDecodeError'):
            _census_tree(tmp_path, _steward_construction_sites)


class TestNoInlineSandboxedProjectRootAsserts:
    """No module re-implements the sandboxed-``project_root`` block inline.

    The whole point of task 3647: task 3551 propagated the block by COPY, and by
    3647 the two copies had drifted apart (one had lost the ``.is_dir()``
    clause; neither had the strictness clause).  Documenting "use the helper"
    is what the lineage already tried three times.  This makes it checkable.
    """

    def test_no_module_reimplements_the_block(self, tree_pass: TreePass) -> None:
        """The whole recurrence guard, over the shared full-tree pass.

        Liveness, the canonical-owner exclusion and the offender list are
        asserted together and IN THAT ORDER, so a broken sweep reports itself as
        a broken sweep rather than as "zero recurrences".
        """
        census = _tests_tree_census(tree_pass, _inline_sandbox_asserts)
        swept = [m for m in census.parsed if PurePosixPath(m).name != _CANONICAL_OWNER]

        # -- liveness first: a sweep that inspects nothing reads as coverage.
        assert not census.unparseable, (
            f'modules under {TESTS_DIR} failed to parse and so were silently '
            f'absent from this sweep — fix them or this guard is blind to them: '
            f'{list(census.unparseable)}'
        )
        assert len(swept) >= _MIN_MODULES_SWEPT, (
            f'the recurrence sweep found only {len(swept)} modules under '
            f'{TESTS_DIR} — expected at least {_MIN_MODULES_SWEPT}. A guard '
            f'that parses nothing reports zero recurrences and reads as coverage.'
        )

        # -- the canonical owner is where the block is SUPPOSED to live.
        assert (TESTS_DIR / _CANONICAL_OWNER).is_file(), (
            f'{_CANONICAL_OWNER} must exist — it owns {_HELPER_NAME}'
        )
        assert any(PurePosixPath(m).name == _CANONICAL_OWNER for m in census.parsed), (
            f'the census must READ {_CANONICAL_OWNER}: it is excluded from the '
            f'offenders below as the canonical owner of the pattern, never from '
            f'the sweep itself'
        )

        offenders = [
            f'{module}::{hit}'
            for module, hits in census.sites.items()
            if PurePosixPath(module).name != _CANONICAL_OWNER
            for hit in hits
        ]

        assert not offenders, (
            'Inline re-implementation(s) of the sandboxed-project_root block.\n'
            'Each of these asserts by hand that a project_root is a real Path '
            'under tmp_path. That block has drifted before: task 3551 spread it '
            'by copy, and by task 3647 one copy had lost its .is_dir() clause '
            'and NEITHER carried the strictly-below clause (Path.is_relative_to '
            'returns True for a path against itself).\n'
            f'Fix: call {_HELPER_NAME}(<root>, tmp_path) from _orch_helpers, '
            'which owns all four clauses and their rationale. If your assertion '
            'is genuinely a different invariant, it should not be matching all '
            "three of this guard's signals — see _inline_sandbox_asserts.\n"
            f'Offenders: {offenders}'
        )

    # -- detector self-tests: synthetic sources, so this module never self-trips --
    #
    # Kept inside string literals deliberately. The sweep above parses THIS
    # module too; real assert statements here would make the guard flag itself.

    def test_the_detector_matches_the_full_three_signal_shape(self) -> None:
        """Positive sample: a detector that silently stops matching is worse
        than no detector, because it reads as coverage."""
        tree = ast.parse(
            'def test_copy(make_steward, tmp_path):\n'
            '    project_root = make_steward().config.project_root\n'
            '    assert isinstance(project_root, Path)\n'
            '    assert project_root.resolve().is_relative_to(tmp_path.resolve())\n'
        )

        assert _inline_sandbox_asserts(tree) != []

    def test_the_detector_ignores_a_function_without_project_root(self) -> None:
        """Negative sample for signal (i)."""
        tree = ast.parse(
            'def test_worktree(steward, tmp_path):\n'
            '    wt = steward.worktree\n'
            '    assert isinstance(wt, Path)\n'
            '    assert wt.resolve().is_relative_to(tmp_path.resolve())\n'
        )

        assert _inline_sandbox_asserts(tree) == []

    def test_the_detector_ignores_a_function_without_the_isinstance_assert(self) -> None:
        """Negative sample for signal (ii) — the discriminating conjunct.

        This is the shape of the real near-miss in ``test_scheduler_state.py``:
        a DERIVED path asserted under ``tmp_path``, with ``project_root``
        checked by equality rather than containment.
        """
        tree = ast.parse(
            'def test_derived(config, tmp_path):\n'
            '    assert config.project_root == tmp_path.resolve()\n'
            '    snapshot = Path(config.project_root) / "data" / "state.json"\n'
            '    assert snapshot.is_relative_to(tmp_path.resolve())\n'
        )

        assert _inline_sandbox_asserts(tree) == []

    def test_the_detector_ignores_a_negated_is_relative_to(self) -> None:
        """Negative sample for signal (iii), negation half — the real near-miss
        in ``test_mcp_lifecycle.py`` asserts the OPPOSITE invariant."""
        tree = ast.parse(
            'def test_disjoint(project_root, tmp_path):\n'
            '    assert isinstance(project_root, Path)\n'
            '    assert not project_root.is_relative_to(tmp_path)\n'
        )

        assert _inline_sandbox_asserts(tree) == []

    def test_the_detector_ignores_containment_against_another_root(self) -> None:
        """Negative sample for signal (iii), ``tmp_path`` half — the real
        near-miss in ``test_verify_preexisting_main_break.py`` checks
        containment under ``worktree_base``."""
        tree = ast.parse(
            'def test_other_root(project_root, git_ops, tmp_path):\n'
            '    assert isinstance(project_root, Path)\n'
            '    assert project_root.is_relative_to(git_ops.worktree_base)\n'
        )

        assert _inline_sandbox_asserts(tree) == []


# ===========================================================================
# Census guard: DECISION 1 — the steward-construction split is PERMANENT
# ===========================================================================

class _Sanctioned(NamedTuple):
    """One adjudicated steward-construction module: how many sites, and why.

    *sites* is deliberately a COUNT, not just a flag.  Sanctioning a module
    wholesale would pre-approve every FUTURE construction it grows — someone
    could add a new idiom inside an already-listed module and the census
    would stay green, which is the exact silent appearance this guard exists to
    stop.  Pinning the count means a new construction in a sanctioned module
    still trips, and still forces its own adjudication.  Line numbers are
    deliberately NOT pinned: they churn on every unrelated edit above the site,
    and the count already carries the signal.

    *reason* is a POINTER, not a restatement.  The ruling itself is owned by
    ``conftest.make_steward.__doc__`` — the same rationale living in three
    copies is the drift task 3647 exists to end, and re-stating it here would
    just re-create it at a fourth address with nothing asserting the copies
    agree.
    """

    sites: int
    reason: str


# Every module allowed to construct a steward outside conftest's `make_steward`
# factory, keyed by path RELATIVE TO the tests tree (not basename: the sweep is
# recursive, so basename keys would let a same-named module in a `fixtures/`
# subdir inherit a sanction it was never adjudicated for).
#
# This mapping IS the adjudication record: task 3647 ruled the split permanent,
# and the census below is what makes that ruling checkable rather than one more
# prose restatement the next consolidation task re-litigates (3461, 3514 and
# 3551 each wrote it down; each successor re-derived it from scratch anyway).
#
# Adding an entry is a DECISION, not a formality — see the failure message.
_SANCTIONED_STEWARD_CONSTRUCTION: dict[str, _Sanctioned] = {
    'conftest.py': _Sanctioned(
        sites=1,
        reason=(
            "the canonical `make_steward` fixture-factory itself — the suite's "
            'one steward factory, and the thing every other site should be using'
        ),
    ),
    'test_workflow_escalated_steward_stall.py': _Sanctioned(
        # Two sites: the `_CapFiringSteward` subclass declaration, and its
        # construction inside `_make_real_steward_factory`.
        sites=2,
        reason=(
            '`_CapFiringSteward`: the PERMANENT exception, examined by task 3551 '
            'and ruled permanent by 3647. Its three structural reasons '
            '(SUBCLASS / `config_dir=` / late-bound worktree callback) are owned '
            'by `conftest.make_steward.__doc__` — read them there, do not '
            'restate them here'
        ),
    ),
    'test_workflow_e2e.py': _Sanctioned(
        sites=1,
        reason=(
            'a known FALSE POSITIVE of the suffix rule, and the worked example '
            'of its cost. `_SpyStewardFactory.Steward()` is a nested STUB class '
            'that merely ends in `Steward`; it subclasses nothing and is not a '
            '`TaskSteward` at all, so there is no factory to fold it onto. It is '
            'adjudicated here rather than special-cased in the detector because '
            'the rule matches by NAME and any type-aware exclusion would have to '
            'resolve imports — see `_steward_construction_sites` for why that '
            'trade is deliberate'
        ),
    ),
}


_STEWARD_SUFFIX = 'Steward'


def _steward_construction_sites(tree: ast.Module) -> list[str]:
    """Steward constructions in *tree*: ``<lineno> (<what>)`` for each.

    Three shapes, all structural:

    * an ``ast.Call`` whose func is an ``ast.Name`` ending in ``Steward``
      (``TaskSteward(...)``, ``_CapFiringSteward(...)``);
    * an ``ast.Call`` whose func is an ``ast.Attribute`` whose ``.attr`` ends in
      ``Steward`` (``harness.TaskSteward(...)``, ``_SpyStewardFactory.Steward()``).
      Matching only the Name form would leave the attribute form invisible, so a
      new idiom could appear silently through a module-qualified or nested
      name — exactly what this census exists to prevent;
    * an ``ast.ClassDef`` with a base ending in ``Steward`` — a subclass is a
      second steward SHAPE even before it is instantiated, and the standing
      exception is exactly that.  Both the Name and Attribute base forms count,
      which is why the Call branch has to handle both too: the asymmetry would
      be an oversight, not a decision.

    The rule matches by NAME, and that cuts BOTH ways.  Recording both
    directions, because a reader who knows only one will "simplify" the other
    away:

    * FALSE NEGATIVES, all deliberate — ``make_steward`` (lowercase ``s``) does
      not match, so the canonical factory's ~250 call sites are correctly not
      swept in, which is what keeps this rule cheap and stable; nor does
      ``isinstance(x, TaskSteward)`` or a ``-> TaskSteward`` annotation, since a
      bare Name outside a call is not a construction.  A steward built through
      an alias (``S = TaskSteward; S(...)``) or a factory-returned class would
      also slip through; nothing in the tree does that today.
    * FALSE POSITIVES — any identifier ending in ``Steward``, called anywhere,
      matches even when it is not a ``TaskSteward``. ``test_workflow_e2e.py``'s
      ``_SpyStewardFactory.Steward()`` is a live instance: a nested stub class
      that subclasses nothing.  Discriminating by TYPE rather than name would
      mean resolving imports across the tree, which is a far more fragile rule
      than an allowlist entry; so the trade is to accept the false positive and
      adjudicate it, which costs one line and leaves a record.
    """
    sites: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called = (
                node.func.id if isinstance(node.func, ast.Name)
                else node.func.attr if isinstance(node.func, ast.Attribute)
                else None
            )
            if called is not None and called.endswith(_STEWARD_SUFFIX):
                sites.append(f'{node.lineno} (constructs {called})')
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                name = (
                    base.id if isinstance(base, ast.Name)
                    else base.attr if isinstance(base, ast.Attribute)
                    else None
                )
                if name is not None and name.endswith(_STEWARD_SUFFIX):
                    sites.append(f'{node.lineno} (class {node.name} subclasses {name})')
    return sites


class TestStewardConstructionSitesAreCensused:
    """Every steward built outside ``make_steward`` is sanctioned, with a reason.

    This is the ENFORCEMENT of DECISION 1 — the ruling that the
    steward-construction split is permanent.  The ruling itself, and every
    structural reason behind it, is owned by ``conftest.make_steward.__doc__``
    and is deliberately not restated here or in the allowlist below; the module
    docstring above records why the lineage's prose kept failing.

    What the census adds is teeth in BOTH directions: a new construction cannot
    appear silently, and its author must either use the factory or write down
    why they cannot — the adjudication 3461, 3514 and 3551 each had to redo from
    scratch.
    """

    def test_every_steward_construction_site_is_sanctioned(self, tree_pass: TreePass) -> None:
        """The whole census, over the shared full-tree pass.

        Liveness, the unsanctioned-module check, the per-module site COUNT and
        allowlist staleness are asserted together and in that order: a census
        that read nothing sanctions everything, so it must report itself as
        broken before it reports "all clear".
        """
        census = _tests_tree_census(tree_pass, _steward_construction_sites)

        # -- liveness first, in both directions: did we read the tree, and does
        #    the detector still match anything at all?
        assert not census.unparseable, (
            f'modules under {TESTS_DIR} failed to parse and so were silently '
            f'absent from this census — a module that cannot be read cannot be '
            f'censused: {list(census.unparseable)}'
        )
        assert len(census.parsed) >= _MIN_MODULES_SWEPT, (
            f'the census parsed only {len(census.parsed)} modules '
            f'under {TESTS_DIR} — expected at least {_MIN_MODULES_SWEPT}. A '
            f'census that reads nothing sanctions everything.'
        )
        assert census.sites, (
            'the census found NO steward construction anywhere, not even '
            "conftest.py's `make_steward` — the detector has stopped matching, "
            'so this guard is vacuously green'
        )

        # -- a module nobody has adjudicated at all.
        unsanctioned = {
            module: sites
            for module, sites in census.sites.items()
            if module not in _SANCTIONED_STEWARD_CONSTRUCTION
        }
        assert not unsanctioned, (
            'Unsanctioned steward-construction site(s).\n'
            'This suite has ONE steward factory: the `make_steward` fixture in '
            'conftest.py (task 3461 merged two copies into it, task 3514 folded '
            'in the two that remained). A construction outside it is a new '
            'idiom of the kind this census exists to stop appearing silently.\n'
            'Fix, and it is a real choice between two options:\n'
            '  (a) fold the site onto `make_steward` — extend that fixture '
            'rather than adding a factory beside it; or\n'
            '  (b) if it structurally cannot fold, add the module to '
            '_SANCTIONED_STEWARD_CONSTRUCTION in this file with the REASON '
            'recorded, the way the standing exceptions are recorded there. That '
            'adjudication is this guard\'s whole purpose — an entry with no '
            'reason defeats it.\n'
            f'Unsanctioned: {dict(unsanctioned)}'
        )

        # -- a NEW site inside an already-sanctioned module. Sanctioning a
        #    module wholesale would pre-approve it, which is the same silent
        #    appearance one directory over.
        miscounted = {
            module: (sites, _SANCTIONED_STEWARD_CONSTRUCTION[module].sites)
            for module, sites in census.sites.items()
            if len(sites) != _SANCTIONED_STEWARD_CONSTRUCTION[module].sites
        }
        assert not miscounted, (
            'Steward-construction site COUNT changed in an already-sanctioned '
            'module.\n'
            'The allowlist sanctions a fixed number of sites per module, not the '
            'module wholesale, precisely so a new construction added beside a '
            'sanctioned one still has to be adjudicated rather than inheriting '
            "its neighbour's sanction.\n"
            'Fix: fold the new site onto `make_steward`, or bump the module\'s '
            '`sites=` count and extend its `reason` to cover what you added. If '
            'the count went DOWN, a site was folded or removed — lower the count '
            'to match, so the entry keeps its teeth.\n'
            f'{{module: (found, sanctioned)}}: {miscounted}'
        )

        # -- an entry naming a module that no longer builds a steward is rot: it
        #    silently pre-sanctions whatever that module does next. Same shape as
        #    `test_git_repo_isolation_guard.py`'s check that every
        #    `_SELF_INITIALISING_HELPERS` entry still names a live helper.
        stale = sorted(set(_SANCTIONED_STEWARD_CONSTRUCTION) - set(census.sites))
        assert not stale, (
            f'_SANCTIONED_STEWARD_CONSTRUCTION names {stale}, which no longer '
            f'construct a steward. Remove the entries — a stale sanction '
            f'pre-approves whatever that module builds next, unexamined.'
        )

    def test_the_detector_matches_all_three_construction_shapes(self) -> None:
        """Self-test over synthetic source: a detector that silently stops
        matching reads as coverage.  Kept in string literals so the census
        scanning this module does not self-trip."""
        tree = ast.parse(
            'class _MySteward(TaskSteward):\n'
            '    pass\n'
            '\n'
            'def _build(worktree):\n'
            '    return TaskSteward(task_id="1", worktree=worktree)\n'
        )

        sites = _steward_construction_sites(tree)

        assert len(sites) == 2, sites
        assert any('subclasses TaskSteward' in site for site in sites), sites
        assert any('constructs TaskSteward' in site for site in sites), sites

    def test_the_detector_matches_an_attribute_form_construction(self) -> None:
        """The third shape, and the reason it is not optional: matching only the
        bare-Name call would let a module-qualified or nested construction —
        ``harness.TaskSteward(...)``, ``_Factory.Steward()`` — appear silently,
        which is exactly what this census exists to prevent.  A live instance
        exists in the tree (``test_workflow_e2e.py``), so this is not
        hypothetical."""
        tree = ast.parse(
            'def _build(worktree):\n'
            '    return harness.TaskSteward(task_id="1", worktree=worktree)\n'
        )

        sites = _steward_construction_sites(tree)

        assert len(sites) == 1, sites
        assert 'constructs TaskSteward' in sites[0], sites

    def test_the_detector_ignores_the_canonical_factory_and_non_constructions(self) -> None:
        """Negative self-test: ``make_steward`` is lowercase and must not match,
        nor must a type annotation or an ``isinstance`` check that merely NAMES
        the class.  This is what keeps the rule cheap across ~250 call sites."""
        tree = ast.parse(
            'def test_something(make_steward) -> TaskSteward:\n'
            '    steward = make_steward()\n'
            '    assert isinstance(steward, TaskSteward)\n'
            '    return steward\n'
        )

        assert _steward_construction_sites(tree) == []


# ===========================================================================
# Census guard: DECISION 2 — the absolute-/tmp project_root literals are
# DELIBERATE-BUT-INERT, and are NAMED rather than sandboxed (task 4389)
# ===========================================================================


class TestMockWorkflowProjectRootContract:
    """The contract of ``_orch_helpers.MOCK_WORKFLOW_PROJECT_ROOT``.

    That constant is the canonical name for the 16 inert ``project_root``
    placeholders task 3551's sweep found in the ``TaskWorkflow`` mock-config
    factories, and task 4389 adjudicated as deliberate.  Its docstring owns the
    classification and the measurements behind it; this class owns the four
    properties the classification DEPENDS on, so that "inert placeholder"
    remains a checked claim rather than a comment that was true once.

    TWO tests, split by WHAT CAN ACTUALLY FAIL rather than one per clause.
    Clauses 1-3 are derivable from the constant's own line: they go red only if
    someone edits that literal, and the docstring directly above it is already
    the record such an author will read.  Worth pinning — a rename is precisely
    how a safe value becomes unsafe — but they are three one-line assertions
    against a value in this same repository, so they share a test.  Clause 4
    earns its own, and the long-form rationale, because it is the only one that
    observes state this repository does not determine.

    Deliberately NOT ``assert_sandboxed_project_root``: that helper's clauses 2
    and 4 demand the exact opposite of clause 4 here — a CREATED directory
    strictly below ``tmp_path``.  This constant must be neither, which is why it
    is adjudicated in the census below instead of being folded onto the sandbox
    invariant.

    No tree scan in this class, so neither test requests the shared full-tree
    pass the two sweeping guards above project from.
    """

    def test_it_is_an_absolute_real_path_clear_of_pytest_paths(self) -> None:
        """Clauses 1-3, together because all three are derivable from the
        constant's own line and can go red only if someone edits it.

        1. A REAL ``Path``.  A ``MagicMock`` child silently satisfies every
           ``/``-join a workflow performs without ever producing a directory, and
           it would make clause 4's ``.exists()`` tripwire vacuously true — a
           mock's ``.exists()`` returns a truthy mock either way.  Asserted
           FIRST for that reason: it is what keeps the tripwire meaningful.
        2. ABSOLUTE.  A relative root resolves against whatever ``cwd`` the test
           process happens to have — for this suite, the checkout — so anything
           that did write through it would land in the working tree rather than
           harmlessly nowhere.
        3. CLEAR OF ``/tmp/pytest``.
           ``review_checkpoint.py::ReviewCheckpoint._run_review`` rejects such a
           root with ``ValueError`` as its FIRST statement, ahead of every seam
           these tests patch.  Not a live constraint — ``ReviewCheckpoint`` is
           not on the ``TaskWorkflow`` path — but pinning it means a
           review-touching config could adopt this constant without
           rediscovering the trap task 3551 hit, and it stops a later rename
           silently undoing a value that is otherwise safe only by accident of
           spelling.
        """
        assert isinstance(MOCK_WORKFLOW_PROJECT_ROOT, Path), (
            f'expected a real Path, got {type(MOCK_WORKFLOW_PROJECT_ROOT).__name__!r} '
            f'({MOCK_WORKFLOW_PROJECT_ROOT!r})'
        )
        assert MOCK_WORKFLOW_PROJECT_ROOT.is_absolute(), (
            f'{MOCK_WORKFLOW_PROJECT_ROOT} must be absolute; a relative root '
            f'resolves against the test process cwd (this checkout)'
        )
        assert '/tmp/pytest' not in str(MOCK_WORKFLOW_PROJECT_ROOT), (
            f'{MOCK_WORKFLOW_PROJECT_ROOT} contains "/tmp/pytest", which '
            f'ReviewCheckpoint._run_review rejects with ValueError before any '
            f'patched seam is reached'
        )

    def test_it_is_never_actually_created_on_disk(self) -> None:
        """Clause 4 — THE INERTNESS TRIPWIRE, and the whole reason the
        classification is checkable rather than merely asserted.

        The claim being kept honest: nothing ever writes through these mock
        configs' ``project_root``.  It is not structurally guaranteed.  Four
        ``config.project_root`` reads in workflow.py call
        ``mkdir(parents=True, exist_ok=True)``
        (``TaskWorkflow._archive_then_cleanup_config_dir`` and
        ``TaskWorkflow._invoke`` for the transcript archive,
        ``TaskWorkflow._run_scoped_verification_with_infra_retry`` for the verify
        archive, ``TaskWorkflow._maybe_file_chronic_flakes`` for the
        chronic-flake ledger), and their
        gates read ``spec_set`` MagicMock attributes
        (``config.transcript_archive.enabled``, ``config.chronic_flake.enabled``)
        which are TRUTHY by default.  The only thing preventing a real ``mkdir``
        is that those paths are not currently exercised under these mocks.  If
        that changes, the directory appears and this test goes RED.

        THE CAVEAT, stated plainly so a later reader does not mistake this for a
        rigorous barrier: under ``-n auto`` this assertion is ORDER-SENSITIVE.
        It may run on a worker before whichever test would have created the
        directory.  But nothing ever removes it once created, so the signal is
        MONOTONE, and that asymmetry is what makes it worth keeping:

        * a RED here is ALWAYS a real regression — the directory exists, so
          something did write through a mock ``project_root``;
        * a GREEN may merely be EARLY, and proves nothing on its own.

        THE BLAST RADIUS, the other half of that monotonicity: this is a fixed
        absolute path under ``/tmp``, which is MACHINE-GLOBAL.  On a host running
        the fleet, many ``.worktrees/<id>`` trees run this suite at once, so one
        stray creation — from any branch, including one later reverted or never
        merged — turns this test red in every checkout's verify simultaneously,
        and it stays red until the directory is removed.  Removing it IS the
        correct cleanup once the caller is fixed; the failure message says so,
        because an operator triaging a fleet-wide red must not read "do not
        delete this assertion" as "do not clear the leaked state".

        Evidence that it is green for the right reason today, measured under
        task 4389: ``/tmp/non-existent-for-test``, ``/tmp/non-existent`` and
        ``/tmp/pr`` — the three literals this constant replaces — are all absent
        from this machine's ``/tmp`` despite a long history of suite runs.
        """
        assert not MOCK_WORKFLOW_PROJECT_ROOT.exists(), (
            f'{MOCK_WORKFLOW_PROJECT_ROOT} EXISTS on disk. It is an inert '
            f'placeholder for TaskWorkflow mock configs and nothing should ever '
            f'write through it, so something now reaches one of the four '
            f'mkdir-capable config.project_root sites in workflow.py under a '
            f'MagicMock config. That is a real leak.\n'
            f'Fix, in this order: (1) find the caller and give it a '
            f'tmp_path-rooted project_root — test_workflow_already_done.py::_make '
            f'is the keyword-parameter shape; (2) THEN remove the leaked '
            f'directory: `rm -rf {MOCK_WORKFLOW_PROJECT_ROOT}`. Step 2 is '
            f'required, not optional: this path is machine-global and nothing '
            f'else removes it, so until it is gone this test is red in EVERY '
            f'checkout and worktree on this host, not only the branch that '
            f'leaked. Clearing it re-arms the tripwire. What is NOT a fix is '
            f'deleting this assertion, or doing step 2 without step 1 — that '
            f'only hides the leak until the next run.'
        )


class _Adjudicated(NamedTuple):
    """One adjudicated absolute-``/tmp`` ``project_root`` literal: how many, and why.

    Same shape and same two properties as ``_Sanctioned`` above, deliberately —
    read that docstring for the reasoning rather than a paraphrase of it here.
    In short: *sites* is a COUNT so a new literal added beside an adjudicated one
    still trips instead of inheriting its neighbour's approval, and line numbers
    are NOT pinned because they churn on unrelated edits above the site.  That
    churn is not hypothetical for this population — task 4389 found
    test_workflow.py's literal had already drifted 2378 -> 2395 since task 3551
    recorded it.

    *reason* is a POINTER.  Every one of these sites already carries its own
    comment block or docstring saying why it is deliberate; restating that here
    would re-create the drift this module exists to end.
    """

    sites: int
    reason: str


# Every module allowed to hold an absolute-`/tmp` `project_root` literal, keyed
# by path RELATIVE TO the tests tree (not basename, for the same reason
# `_SANCTIONED_STEWARD_CONSTRUCTION` is: the sweep is recursive, so a basename
# key would let a same-named module in a subdir inherit a sanction it was never
# adjudicated for).
#
# This mapping IS the adjudication record for task 4389. Task 3551's sweep found
# 17 literals and left them classified as "unknown"; 4389 ruled all 17
# deliberate-but-inert and named them, and this census is what makes that ruling
# checkable rather than one more prose finding the next task re-derives.
#
# TWO FAMILIES survive here, and they are exceptions for DIFFERENT reasons:
#   * the canonical constant in `_orch_helpers.py`, which the 16 Family-A sites
#     now reference rather than re-spell;
#   * the REVIEW family, six sites that must stay outside pytest's tmp_path
#     because `ReviewCheckpoint._run_review` raises ValueError on `/tmp/pytest`.
#
# Adding an entry is a DECISION, not a formality — see the failure message.
_ADJUDICATED_TMP_PROJECT_ROOT_LITERALS: dict[str, _Adjudicated] = {
    '_orch_helpers.py': _Adjudicated(
        sites=1,
        reason=(
            'the canonical `MOCK_WORKFLOW_PROJECT_ROOT` itself — the one place '
            'this literal is allowed to be SPELLED, and the thing the 16 '
            'TaskWorkflow mock-config factories now reference. The full '
            'classification and the three measurements behind it are owned by '
            'its docstring; read them there'
        ),
    ),
    'test_out_of_band_routing.py': _Adjudicated(
        sites=1,
        reason=(
            '`_REVIEW_PROJECT_ROOT`: THE sanctioned exception to the sandboxed-'
            'project_root invariant, examined by task 3551 and recorded in the '
            'comment block directly above the literal — read it there, it names '
            'the guard, the commit that added it, and the 5 tests that fail if '
            'the root is moved under a pytest path'
        ),
    ),
    'test_routing_integration_gate.py': _Adjudicated(
        sites=1,
        reason=(
            'a SECOND `_REVIEW_PROJECT_ROOT`, same value and same reason as '
            "test_out_of_band_routing.py's, reimplemented rather than imported "
            "per that suite's fixtures-stay-module-local discipline (stated in "
            'its own comment block above the literal). Not in task 3551\'s '
            'sweep, which looked for `config.project_root` attribute '
            'assignments and so could not see the module-constant form; found '
            'by task 4389\'s detector and filed as esc-4389-1'
        ),
    ),
    'test_review_checkpoint_cap.py': _Adjudicated(
        sites=1,
        reason=(
            'same ReviewCheckpoint `/tmp/pytest`-guard family as '
            '`_REVIEW_PROJECT_ROOT`, and named as such by that literal\'s '
            'comment block. Censused rather than renamed: task 4389\'s scope is '
            'the 17 sites task 3551 found, and this one was explicitly excluded '
            'from that list as already-adjudicated'
        ),
    ),
    'test_review_checkpoint_full_gate.py': _Adjudicated(
        sites=1,
        reason=(
            'same ReviewCheckpoint `/tmp/pytest`-guard family, and censused '
            'rather than renamed, for the same reason as '
            'test_review_checkpoint_cap.py above'
        ),
    ),
    'test_review_checkpoint_pre_test.py': _Adjudicated(
        sites=1,
        reason=(
            'same ReviewCheckpoint `/tmp/pytest`-guard family as '
            'test_review_checkpoint_cap.py; the pre-test setup commands need a '
            'real cwd, so the inert MOCK_WORKFLOW_PROJECT_ROOT cannot stand in '
            '(task 6020)'
        ),
    ),
    'test_task_creation_migration.py': _Adjudicated(
        sites=1,
        reason=(
            '`_PROMPT_MARKER_PROJECT_ROOT`: the prompt-interpolation marker. '
            'Deliberate on two independent grounds, both recorded in the comment '
            'block above the literal — it is the value a live assertion pins to '
            'prove `_build_prompt` interpolates project_root, and it feeds a '
            'real ReviewCheckpoint, so it is also in the `/tmp/pytest`-guard '
            'family'
        ),
    ),
    'test_verify_admission_call_sites.py': _Adjudicated(
        sites=1,
        reason=(
            'same ReviewCheckpoint `/tmp/pytest`-guard family as '
            'test_review_checkpoint_cap.py: its review-checkpoint call-site '
            'spy builds a real ReviewCheckpoint, whose _run_review refuses any '
            'tmp_path project_root (task 5628, esc-5628-1)'
        ),
    ),
    '_gated_call_sites.py': _Adjudicated(
        sites=1,
        reason=(
            'same ReviewCheckpoint `/tmp/pytest`-guard family as '
            'test_review_checkpoint_cap.py: make_review_checkpoint is the '
            'shared builder of a real ReviewCheckpoint on a mocked config '
            '(first used by task 10430\'s C8 reserve row), and _run_review '
            'refuses any tmp_path project_root'
        ),
    ),
}


def _tmp_literal(value: ast.expr) -> str | None:
    """The ``/tmp`` string *value* denotes, or ``None`` if it does not denote one.

    Two shapes, and both are needed.  ``Path('/tmp/x')`` is how 20 of the 21
    sites in the tree are spelled, but the ``Path(...)`` wrapper is not what
    makes a literal an escape — a bare ``'/tmp/x'`` points just as far outside
    pytest's sandbox, and several seams in the tree accept a ``str`` root.
    Matching only the wrapped form would leave the plainer spelling invisible.

    ``/tmp`` specifically, by prefix: it is where ``tmp_path`` lives, so a
    ``/tmp`` literal is the one that LOOKS sandboxed while sitting outside the
    retention sweep — the confusion this whole lineage is about.  The prefix is
    ``/tmp`` and not ``/tmp/`` because ``Path('/tmp')`` itself is a live site
    (test_review_checkpoint_cap.py, test_review_checkpoint_full_gate.py); the
    cost is that a hypothetical ``/tmpfoo`` would also match, which is a
    false-positive costing one allowlist line rather than a blind spot.

    COMPOUND values are seen through: every ``BoolOp`` operand and both
    ``IfExp`` branches go through this same rule, but never an ``IfExp``
    condition, which is not a bound value.  So
    ``tmp_path or Path('/tmp/proj')`` matches.  A fallback literal escapes
    whenever a caller omits the sandboxed argument, so it meets the same bar as
    a plain one.
    """
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value if value.value.startswith('/tmp') else None
    if isinstance(value, ast.BoolOp | ast.IfExp):
        operands = value.values if isinstance(value, ast.BoolOp) else [value.body, value.orelse]
        return next(filter(None, map(_tmp_literal, operands)), None)
    if isinstance(value, ast.Call):
        called = (
            value.func.id if isinstance(value.func, ast.Name)
            else value.func.attr if isinstance(value.func, ast.Attribute)
            else None
        )
        # Both call forms, so `pathlib.Path(...)` cannot slip past a rule that
        # only knew the bare name — the same Name/Attribute symmetry
        # `_steward_construction_sites` keeps, and for the same reason.
        if called == 'Path' and value.args:
            first = value.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                return first.value if first.value.startswith('/tmp') else None
    return None


_PROJECT_ROOT = 'project_root'


def _names_project_root(name: str) -> bool:
    """True if the bare identifier *name* denotes a ``project_root``.

    Split out from ``_is_project_root_target`` because the detector must apply
    the SAME rule to an ``ast.arg`` and an ``ast.keyword``, whose ``.arg`` is a
    plain ``str`` and not an expression node.  Three binding shapes, one rule —
    a second spelling here is how the parameter-default or keyword shape would
    drift out from under the assignment shape.
    """
    return name.lower().strip('_').endswith(_PROJECT_ROOT)


def _is_project_root_target(target: ast.expr) -> bool:
    """True if *target* names a ``project_root``, in either shape that occurs.

    * ``ast.Attribute`` with ``.attr == 'project_root'`` — ``config.project_root``,
      the mock-config assignment that is 16 of the adjudicated sites;
    * ``ast.Name`` whose id, lowercased and stripped of leading/trailing
      underscores, ends with ``project_root`` — the module-constant form
      (``_REVIEW_PROJECT_ROOT``, ``MOCK_WORKFLOW_PROJECT_ROOT``,
      ``_PROMPT_MARKER_PROJECT_ROOT``).

    The Name form is not optional.  Naming a literal is exactly what this task's
    remedy does, so a detector that saw only ``config.project_root`` would treat
    naming as an EXEMPTION: the census would reward the move it exists to make
    legible, and the entire sanctioned population would be invisible to the
    guard meant to pin it.
    """
    if isinstance(target, ast.Attribute):
        return target.attr == _PROJECT_ROOT
    if isinstance(target, ast.Name):
        return _names_project_root(target.id)
    return False


def _parameter_defaults(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[tuple[ast.arg, ast.expr]]:
    """Every ``(parameter, default expression)`` pair on *func*.

    ``ast`` stores defaults in two places with two different conventions, and
    both are needed: ``args.defaults`` covers ``posonlyargs + args`` but is
    RIGHT-ALIGNED — only the trailing parameters have defaults, so it is zipped
    against the tail — while ``args.kw_defaults`` is index-aligned with
    ``kwonlyargs`` and holds ``None`` for keyword-only parameters that have no
    default.  Getting either convention wrong misattributes a default to the
    wrong parameter, which for this detector means matching on the wrong NAME.

    Keyword-only is the shape that actually matters here — the in-tree
    sandboxed factory this guard's failure message points at,
    ``test_workflow_already_done.py::_make``, is ``def _make(*, project_root:
    Path, ...)`` — but both are walked so the rule does not depend on a caller's
    choice of calling convention.
    """
    args = func.args
    positional = [*args.posonlyargs, *args.args]
    # strict=True on both: the right-aligned slice is exactly as long as
    # `defaults` by construction, and `kw_defaults` is index-aligned with
    # `kwonlyargs` by the ast contract. A length mismatch would mean one of those
    # two conventions had changed under us, and silently truncating would
    # misattribute a default to the wrong parameter name.
    pairs = list(zip(
        positional[len(positional) - len(args.defaults):], args.defaults, strict=True,
    ))
    pairs += [
        (arg, default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        if default is not None
    ]
    return pairs


def _absolute_tmp_project_root_literals(tree: ast.Module) -> list[str]:
    """Absolute-``/tmp`` ``project_root`` literals in *tree*: ``<lineno> (<literal>)``.

    Shape matches ``_steward_construction_sites``'s return so both censuses read
    the same way in a failure message.

    WHAT IT MATCHES — three BINDING shapes, each spelling ``project_root`` as an
    identifier at the binding site, and whose value is a ``/tmp`` string
    literal — bare, wrapped in ``Path(...)``, or inside a compound value (see
    ``_tmp_literal``):

    * an ``ast.Assign`` or ``ast.AnnAssign`` whose target names a
      ``project_root`` (see ``_is_project_root_target``).  ``Assign.targets`` is
      a list, so a chained or tuple assignment is covered by construction rather
      than by a special case.
    * a FUNCTION-PARAMETER DEFAULT — ``defaults`` and ``kw_defaults`` on any
      ``def``/``async def``, for a parameter whose name passes
      ``_names_project_root``.  This shape matches NOTHING in the tree today
      (measured, task 4389 amendment pass: 0 hits across 559 modules), and it is
      covered anyway because it is the shape THIS GUARD'S OWN FAILURE MESSAGE
      steers authors into.  Fix (b) there says "give it a ``project_root: Path``
      keyword"; an author who does that and writes
      ``def _make(*, project_root: Path = Path('/tmp/x'))`` has moved the literal
      from a line the census reads to one it would not — silently escaping the
      very census the advice was meant to satisfy.  A remedy that opens a hole
      in its own detector is worse than no remedy, so the hole is closed rather
      than documented.
    * a CALL KEYWORD — an ``ast.keyword`` whose name passes
      ``_names_project_root`` (``**kwargs``, whose name is ``None``, is
      skipped).  A keyword binds a real parameter, so it can carry a real
      escape — which is why keyword sites are sandboxed, not allowlisted.

    WHAT IT DOES NOT MATCH, by decision — a binding with no ``project_root``
    IDENTIFIER at the site.  A positional argument binds by position to a
    callee signature a single-module AST walk cannot resolve, and a string dict
    key is a meaningful string, not a binding.  Pinned by
    ``test_the_detector_ignores_a_binding_with_no_project_root_identifier``.

    A REFERENCE is not a literal.  ``config.project_root = MOCK_WORKFLOW_PROJECT_ROOT``
    does not match: the literal lives once, in ``_orch_helpers``, where it is
    adjudicated.  That is what makes the census compatible with its own remedy —
    were it otherwise, the fix would trip the guard at 16 sites and the only
    route to green would be to revert it.
    """
    sites: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for arg, default in _parameter_defaults(node):
                if not _names_project_root(arg.arg):
                    continue
                literal = _tmp_literal(default)
                if literal is not None:
                    sites.append(f'{default.lineno} ({literal})')
            continue
        if isinstance(node, ast.keyword):
            if node.arg is None or not _names_project_root(node.arg):
                continue
            literal = _tmp_literal(node.value)
            if literal is not None:
                sites.append(f'{node.value.lineno} ({literal})')
            continue
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if node.value is None or not any(_is_project_root_target(t) for t in targets):
            continue
        literal = _tmp_literal(node.value)
        if literal is not None:
            sites.append(f'{node.lineno} ({literal})')
    # Sorted because the walk is BFS over several node kinds, so source order is
    # not the visit order; a census failure message is read by a human looking
    # for a line number.
    return sorted(sites, key=lambda site: int(site.split(' ', 1)[0]))


class TestAbsoluteTmpProjectRootLiteralsAreCensused:
    """Every absolute-``/tmp`` ``project_root`` BINDING is adjudicated, with a reason.

    This is the ENFORCEMENT of DECISION 2 — the ruling that the literals task
    3551's sweep found are deliberate-but-inert placeholders, NAMED rather than
    sandboxed.  The ruling and its three measurements are owned by
    ``_orch_helpers.MOCK_WORKFLOW_PROJECT_ROOT.__doc__``; the allowlist below
    records only the per-module reason, as a POINTER.

    THE POPULATION, named precisely rather than as "every literal", because a
    census that overstates its own reach is the failure it exists to prevent:
    assignments, parameter DEFAULTS and call KEYWORDS — every binding that
    spells ``project_root`` as an identifier at the site — including a ``/tmp``
    literal inside a COMPOUND value such as ``tmp_path or Path('/tmp/proj')``
    (``_tmp_literal.__doc__``).  Three shapes are outside it, each by a
    recorded decision rather than by omission: positional arguments and string
    dict keys (``_absolute_tmp_project_root_literals.__doc__``, pinned by
    ``test_the_detector_ignores_a_binding_with_no_project_root_identifier``),
    and non-``/tmp`` absolute roots (pinned by
    ``test_the_detector_ignores_an_absolute_literal_outside_tmp``).

    Same teeth as the steward census above, in both directions: a new
    un-adjudicated binding cannot appear silently, and its author must either
    use the shared constant or write down why they cannot.
    """

    def test_every_absolute_tmp_project_root_literal_is_adjudicated(
        self, tree_pass: TreePass,
    ) -> None:
        """The whole census, over the shared full-tree pass.

        Liveness, the unadjudicated-module check, the per-module site COUNT and
        allowlist staleness are asserted together and IN THAT ORDER: a census
        that read nothing sanctions everything, so it must report itself as
        broken before it reports "all clear".
        """
        census = _tests_tree_census(tree_pass, _absolute_tmp_project_root_literals)

        # -- liveness first, in both directions: did we read the tree, and does
        #    the detector still match anything at all?
        assert not census.unparseable, (
            f'modules under {TESTS_DIR} failed to parse and so were silently '
            f'absent from this census — a module that cannot be read cannot be '
            f'censused: {list(census.unparseable)}'
        )
        assert len(census.parsed) >= _MIN_MODULES_SWEPT, (
            f'the census parsed only {len(census.parsed)} modules '
            f'under {TESTS_DIR} — expected at least {_MIN_MODULES_SWEPT}. A '
            f'census that reads nothing sanctions everything.'
        )
        assert census.sites, (
            'the census found NO absolute-/tmp project_root literal anywhere, '
            'not even the canonical MOCK_WORKFLOW_PROJECT_ROOT in '
            f'{_CANONICAL_OWNER} — the detector has stopped matching, so this '
            'guard is vacuously green'
        )

        # -- a module nobody has adjudicated at all.
        unadjudicated = {
            module: sites
            for module, sites in census.sites.items()
            if module not in _ADJUDICATED_TMP_PROJECT_ROOT_LITERALS
        }
        assert not unadjudicated, (
            'Un-adjudicated absolute-/tmp project_root literal(s).\n'
            'A /tmp literal LOOKS sandboxed — it is where pytest\'s tmp_path '
            'lives — while sitting outside the retention sweep, so anything '
            'written through it escapes. Task 3551 found 17 of these and could '
            'not tell deliberate from accident; task 4389 adjudicated them all '
            'and this census is what stops that question being re-opened from '
            'scratch a fourth time.\n'
            'Fix, and it is a real choice between three options:\n'
            '  (a) if it is a TaskWorkflow mock-config factory, use '
            'MOCK_WORKFLOW_PROJECT_ROOT from _orch_helpers — that constant '
            'exists exactly so this literal is spelled once; or\n'
            '  (b) better, if the factory can take an argument, give it a '
            '`project_root: Path` keyword and pass `tmp_path / "proj"` from each '
            'call site (test_workflow_already_done.py::_make is the in-tree '
            'shape). A sandboxed root needs no adjudication at all; or\n'
            '  (c) if it structurally CANNOT be sandboxed — the review family '
            'cannot, because ReviewCheckpoint._run_review raises ValueError on '
            'any project_root containing /tmp/pytest — add the module to '
            '_ADJUDICATED_TMP_PROJECT_ROOT_LITERALS in this file with the REASON '
            'recorded. That adjudication is this guard\'s whole purpose; an '
            'entry with no reason defeats it.\n'
            f'Un-adjudicated: {dict(unadjudicated)}'
        )

        # -- a NEW literal inside an already-adjudicated module. Adjudicating a
        #    module wholesale would pre-approve it, which is the same silent
        #    appearance one directory over.
        miscounted = {
            module: (sites, _ADJUDICATED_TMP_PROJECT_ROOT_LITERALS[module].sites)
            for module, sites in census.sites.items()
            if len(sites) != _ADJUDICATED_TMP_PROJECT_ROOT_LITERALS[module].sites
        }
        assert not miscounted, (
            'Absolute-/tmp project_root literal COUNT changed in an '
            'already-adjudicated module.\n'
            'The allowlist adjudicates a fixed number of sites per module, not '
            'the module wholesale, precisely so a new literal added beside an '
            'adjudicated one still has to be ruled on rather than inheriting its '
            "neighbour's approval.\n"
            'Fix: point the new site at MOCK_WORKFLOW_PROJECT_ROOT or sandbox it, '
            "or bump the module's `sites=` count and extend its `reason` to cover "
            'what you added. If the count went DOWN, a literal was named or '
            'removed — lower the count to match, so the entry keeps its teeth.\n'
            f'{{module: (found, adjudicated)}}: {miscounted}'
        )

        # -- an entry naming a module that no longer holds a literal is rot: it
        #    silently pre-approves whatever that module does next. Same shape as
        #    the steward census's staleness check above.
        stale = sorted(set(_ADJUDICATED_TMP_PROJECT_ROOT_LITERALS) - set(census.sites))
        assert not stale, (
            f'_ADJUDICATED_TMP_PROJECT_ROOT_LITERALS names {stale}, which no '
            f'longer hold an absolute-/tmp project_root literal. Remove the '
            f'entries — a stale adjudication pre-approves whatever that module '
            f'writes next, unexamined.'
        )

    # -- detector self-tests: synthetic sources, so this module never self-trips
    #    and no test here triggers a full-tree scan.
    #
    # Kept inside string literals deliberately, for the same reason the sibling
    # guards' self-tests are: the census above parses THIS module too, and real
    # assignments here would make the guard flag itself.

    def test_the_detector_matches_the_attribute_target_path_call_shape(self) -> None:
        """The dominant shape — 16 of the 17 sites task 4389 adjudicated.

        A detector that silently stops matching is worse than no detector,
        because it reads as coverage.
        """
        tree = ast.parse("config.project_root = Path('/tmp/non-existent-for-test')\n")

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert '/tmp/non-existent-for-test' in sites[0], sites

    def test_the_detector_matches_a_bare_string_value(self) -> None:
        """The ``Path(...)`` wrapper is not what makes a literal an escape.

        ``config.project_root = '/tmp/x'`` points just as far outside the
        sandbox, and nothing stops an author writing it — several seams in the
        tree accept a ``str`` root.  Matching only the wrapped form would leave
        the plainer spelling invisible.
        """
        tree = ast.parse("config.project_root = '/tmp/bare'\n")

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert '/tmp/bare' in sites[0], sites

    def test_the_detector_matches_a_module_constant_target(self) -> None:
        """The NAMED form, which is what the fix itself produces.

        ``_REVIEW_PROJECT_ROOT`` (test_out_of_band_routing.py,
        test_routing_integration_gate.py) and ``_PROMPT_MARKER_PROJECT_ROOT``
        (test_task_creation_migration.py) are module constants, not attribute
        assignments.  Matching only the ``config.project_root`` form would mean
        naming a literal EXEMPTED it from the census — the census would reward
        exactly the move it is meant to make legible, and the sanctioned
        population would be invisible to the guard that is supposed to pin it.
        """
        tree = ast.parse("_REVIEW_PROJECT_ROOT = Path('/tmp/dark-factory-review')\n")

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert '/tmp/dark-factory-review' in sites[0], sites

    def test_the_detector_matches_a_parameter_default(self) -> None:
        """The shape THIS GUARD'S OWN FAILURE MESSAGE steers authors into.

        Fix (b) in the un-adjudicated message says "give it a ``project_root:
        Path`` keyword and pass ``tmp_path / 'proj'`` from each call site".  An
        author who takes the first half and gives the keyword a ``/tmp`` default
        has moved the literal off an assignment line and onto a ``def`` line —
        and before this was covered, that silently escaped the census the advice
        exists to satisfy.  A remedy that opens a hole in its own detector is
        worse than no remedy.

        Nothing in the tree is spelled this way today (0 hits across 559
        modules, measured), so this self-test is the ONLY thing keeping the
        shape covered: without it a refactor could drop the branch and no census
        result would change.
        """
        tree = ast.parse(
            "def _make(*, project_root: Path = Path('/tmp/sneaky')):\n"
            "    return project_root\n"
        )

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert '/tmp/sneaky' in sites[0], sites

    def test_the_detector_matches_a_positional_parameter_default(self) -> None:
        """``args.defaults`` is RIGHT-ALIGNED against ``posonlyargs + args``, so
        a detector that zipped it from the left would attribute this default to
        ``label`` and miss it.  Pinned separately from the keyword-only case
        because the two conventions are independent and only one is exercised by
        the in-tree factory shape.
        """
        tree = ast.parse(
            "def _make(label, project_root=Path('/tmp/positional')):\n"
            "    return label, project_root\n"
        )

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert '/tmp/positional' in sites[0], sites

    def test_the_detector_ignores_a_sandboxed_parameter_with_no_default(self) -> None:
        """Negative, and the reason the parameter shape is safe to cover: the
        recommended fix itself — a ``project_root`` keyword with NO default,
        every call site passing ``tmp_path / 'proj'`` — has no literal to match,
        so following the advice cannot trip the guard that gave it.
        """
        tree = ast.parse('def _make(*, project_root: Path):\n    return project_root\n')

        assert _absolute_tmp_project_root_literals(tree) == []

    def test_the_detector_counts_every_site_not_just_the_first(self) -> None:
        """The allowlist pins a COUNT per module, so the detector must return a
        list, not a flag.  A detector that stopped at the first hit would let a
        second literal appear beside a sanctioned one and inherit its sanction —
        the silent appearance this census exists to stop, one line over.

        A live instance of two-in-one-module exists in the tree:
        ``test_workflow_train_halt_owner.py`` has two factories, and before task
        4389 they spelled the same sentinel two different ways.
        """
        tree = ast.parse(
            "def _make_one():\n"
            "    config.project_root = Path('/tmp/non-existent-for-test')\n"
            "\n"
            "def _make_two():\n"
            "    config.project_root = Path('/tmp/non-existent')\n"
        )

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 2, sites
        assert any('/tmp/non-existent-for-test' in site for site in sites), sites

    def test_the_detector_ignores_the_sandboxed_shape(self) -> None:
        """Negative: ``tmp_path / 'proj'`` is the SANCTIONED shape — the thing
        the sandbox invariant asks for.  Flagging it would make the census
        contradict ``assert_sandboxed_project_root``, and an author who
        satisfied one guard would trip the other.
        """
        tree = ast.parse("config.project_root = tmp_path / 'proj'\n")

        assert _absolute_tmp_project_root_literals(tree) == []

    def test_the_detector_ignores_a_reference_to_the_shared_constant(self) -> None:
        """Negative, and the load-bearing one: the FIX must not be flagged.

        After task 4389 the 16 Family-A sites read
        ``config.project_root = MOCK_WORKFLOW_PROJECT_ROOT``.  That is a Name
        REFERENCE, not a literal — the literal lives once, in ``_orch_helpers``,
        where it is adjudicated.  If this matched, the census would flag its own
        remedy at 16 sites and the only way green would be to revert.
        """
        tree = ast.parse('config.project_root = MOCK_WORKFLOW_PROJECT_ROOT\n')

        assert _absolute_tmp_project_root_literals(tree) == []

    def test_the_detector_ignores_an_absolute_literal_outside_tmp(self) -> None:
        """Negative: the adjudicated population is ``/tmp`` literals specifically.

        ``/tmp`` is what pytest's ``tmp_path`` lives under, so a ``/tmp`` literal
        is the one that LOOKS sandboxed while escaping the retention sweep — the
        confusion the whole lineage is about.  ``Path('/var/x')`` is a different
        (and rarer) problem that nobody has adjudicated; sweeping it in here
        would force this task to rule on sites outside its scope.
        """
        tree = ast.parse("config.project_root = Path('/var/lib/thing')\n")

        assert _absolute_tmp_project_root_literals(tree) == []

    def test_the_detector_ignores_an_unrelated_target(self) -> None:
        """Negative: the invariant is about ``project_root`` specifically,
        because that is what the steward and the workflow WRITE through.  A
        ``/tmp`` path bound to any other name is not this guard's business.
        """
        tree = ast.parse("worktree = Path('/tmp/some-worktree')\n")

        assert _absolute_tmp_project_root_literals(tree) == []

    @pytest.mark.parametrize(
        ('source', 'literal'),
        [
            ("reconcile_landed_row(row, project_root='/tmp/proj')\n", '/tmp/proj'),
            (
                "OrchestratorConfig(project_root=Path('/tmp/xcheck-fake'))\n",
                '/tmp/xcheck-fake',
            ),
            ("Foo(review_project_root=pathlib.Path('/tmp/r'))\n", '/tmp/r'),
        ],
        ids=['bare-str', 'path-wrapped', 'suffix-name-pathlib-attribute'],
    )
    def test_the_detector_matches_a_call_keyword(self, source, literal) -> None:
        """A call keyword binds a real parameter, so it can carry a real escape:
        code handed an ``OrchestratorConfig`` writes ``data/orchestrator/runs.db``
        under its ``project_root``.  The keyword shape is therefore inside the
        census, under the same name rule as the other shapes.
        """
        tree = ast.parse(source)

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert literal in sites[0], sites

    def test_the_detector_ignores_a_sandboxed_call_keyword(self) -> None:
        """Negative: the fix for a keyword site must not trip the guard."""
        tree = ast.parse("Foo(project_root=tmp_path / 'proj')\n")

        assert _absolute_tmp_project_root_literals(tree) == []

    def test_the_detector_ignores_a_double_star_keyword(self) -> None:
        """Negative: ``**kwargs`` is an ``ast.keyword`` whose ``arg`` is ``None``,
        and the keyword arm must skip it rather than crash on it.
        """
        tree = ast.parse('Foo(**kwargs)\n')

        assert _absolute_tmp_project_root_literals(tree) == []

    @pytest.mark.parametrize(
        'source',
        [
            "GitOps(git_config, Path('/tmp/repo'))\n",
            "OrchestratorConfig.model_validate({'project_root': '/tmp/x'})\n",
        ],
        ids=['positional-argument', 'string-dict-key'],
    )
    def test_the_detector_ignores_a_binding_with_no_project_root_identifier(
        self, source,
    ) -> None:
        """The detector's recorded EDGE: it sees a binding only where
        ``project_root`` is spelled as an identifier at the site.

        A positional argument binds by position to a callee signature a
        single-module AST walk cannot resolve, and a dict key is a string, not a
        binding.
        """
        tree = ast.parse(source)

        assert _absolute_tmp_project_root_literals(tree) == []

    @pytest.mark.parametrize(
        ('source', 'literal'),
        [
            ("config.project_root = tmp_path or Path('/tmp/proj')\n", '/tmp/proj'),
            ("config.project_root = Path('/tmp/a') if flag else tmp_path\n", '/tmp/a'),
            ("config.project_root = tmp_path if flag else '/tmp/b'\n", '/tmp/b'),
            ("Foo(project_root=root or '/tmp/c')\n", '/tmp/c'),
        ],
        ids=['boolop', 'ifexp-body', 'ifexp-orelse', 'compound-call-keyword'],
    )
    def test_the_detector_sees_through_a_compound_value(self, source, literal) -> None:
        """A fallback literal escapes whenever a caller omits the sandboxed
        argument, so it meets the same bar as any other literal: ONE site per
        binding.  The keyword case shows value shape and binding shape are
        orthogonal.
        """
        tree = ast.parse(source)

        sites = _absolute_tmp_project_root_literals(tree)

        assert len(sites) == 1, sites
        assert literal in sites[0], sites

    @pytest.mark.parametrize(
        'source',
        [
            'config.project_root = tmp_path or other_root\n',
            "config.project_root = tmp_path if '/tmp/q' else other_root\n",
            "config.project_root = tmp_path if flag == '/tmp/q' else other_root\n",
        ],
        ids=['references-only', 'ifexp-condition-is-a-literal', 'ifexp-condition-compares-a-literal'],
    )
    def test_the_detector_ignores_a_compound_value_that_binds_no_tmp_literal(
        self, source,
    ) -> None:
        """Negative: seeing through a compound must not flag one whose bound
        operands are all references.  An ``IfExp`` condition selects a value
        rather than binding one, so a ``/tmp`` literal there is never a site.
        """
        tree = ast.parse(source)

        assert _absolute_tmp_project_root_literals(tree) == []


_CENSUS_ANALYSES: Mapping[_Detector, TreeAnalysis[_CensusFact]] = MappingProxyType({
    detector: _census_analysis(detector, ORCHESTRATOR_TESTS, may_find)
    for detector, may_find in (
        (_inline_sandbox_asserts, lambda module: module.may_name(_CONTAINMENT_METHOD)),
        (_steward_construction_sites, lambda module: module.may_name(_STEWARD_SUFFIX)),
        (
            _absolute_tmp_project_root_literals,
            lambda module: module.may_name(_PROJECT_ROOT, ignore_case=True),
        ),
    )
})
TREE_ANALYSES = tuple(_CENSUS_ANALYSES.values())
