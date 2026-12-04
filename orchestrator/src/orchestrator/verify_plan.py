"""Declarative decision layer for the merge/verify gate (verify-plan-prd.md task γ).

Unifies the twice-fixed scope decision between ``scope_module_config`` and
``_build_fallback_config`` (verify.py) behind a single pure
``derive_verify_plan``: file classification happens EXACTLY ONCE via
``FileKind``, so the class of bug independently fixed in both call sites
(task-1077 conftest, task-1852 data-module) closes by construction.
"""

from __future__ import annotations

import ast
import functools
import logging
import posixpath
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, StrEnum
from typing import Any, Literal

from shared.whole_tree_guard_family import is_whole_tree_guard_module

from orchestrator.config import ModuleConfig, OrchestratorConfig
from orchestrator.pytest_markers import (
    _module_scope_statements,
    addopts_tokens,
    deselecting_expression_for_targets,
    locate_pytest_config,
)
from orchestrator.screen_manifest import ManifestCheck, parse_screen_manifest_text
from orchestrator.verify_artifact_consumers import (
    BEHAVIOURAL_ARTIFACTS,
    ConsumerDemand,
    consumer_demand,
)
from orchestrator.verify_cmd import (
    ToolKind,
    VerifyCmd,
    describe_dropped_clauses,
    has_unpreserved_chain_clauses,
    keyword_truncation_end,
    parse_config_command,
    promote_cwd_to_project,
    render,
    scope_to,
    split_chain_tail,
    strip_cwd,
)
from orchestrator.verify_evidence import Leg
from orchestrator.verify_fallback_floor import (
    fallback_test_floor_reason,
    has_configured_suite,
)

logger = logging.getLogger(__name__)


class FileKind(Enum):
    """The six mutually-exclusive classifications ``classify_file`` assigns a path.

    Precedence (highest to lowest): CONFTEST > COLLECTABLE_TEST > TEST_DATA >
    STRUCTURAL > SOURCE > INERT. TEST_DATA outranks STRUCTURAL so a
    Protocol-defining data module under ``tests/`` still triggers the full
    suite (D1) rather than merely widening pyright — the structural widening
    (D2) only matters for real source files outside the test tree.

    Signed-off coverage trade-off (task γ review, robustness finding #1):
    CONFTEST/COLLECTABLE_TEST/TEST_DATA outranking STRUCTURAL means a
    Protocol/TypedDict *defined inside* a conftest.py, test_*.py/*_test.py,
    or a tests/ data module is never STRUCTURAL, so touching it alone no
    longer widens pyright to a package-wide run. If that same Protocol is
    also implemented by non-test source elsewhere, a change to its shape
    could previously trigger a full pyright pass that catches a now-broken
    implementor; it is now file-scoped (or skipped) and can miss that
    breakage. Accepted: production Protocol/TypedDict contracts are not
    expected to live inside a test tree, and D1 already prioritizes the
    pytest-side signal over the pyright-side one for test-tree files. Pinned
    by ``TestVerifyPlanClassificationDelegation
    .test_is_structural_python_file_matches_classify_file`` (test_verify.py,
    the ``'a/tests/test_x.py'`` case).
    """

    CONFTEST = 'conftest'
    COLLECTABLE_TEST = 'collectable_test'
    TEST_DATA = 'test_data'
    STRUCTURAL = 'structural'
    SOURCE = 'source'
    INERT = 'inert'


# Matches a class that inherits from Protocol or TypedDict (as a base class).
# Deliberately a cheap content grep rather than an AST parse — mirrors
# verify.py's _PROTOCOL_RE/_TYPEDDICT_RE. Duplicated (not imported) so this
# module stays a standalone, dependency-free decision layer during the
# incremental rollout; unified when verify.py's predicates are rewired to
# delegate to classify_file (task γ step-16).
_PROTOCOL_RE = re.compile(r'\bclass\s+\w+\s*\([^)]*\bProtocol\b')
_TYPEDDICT_RE = re.compile(r'\bclass\s+\w+\s*\([^)]*\bTypedDict\b')


def classify_file(path: str, content: str | None) -> FileKind:
    """Classify *path* into exactly one ``FileKind``, given its (optional) *content*.

    Runs the precedence ladder exactly once per file: a non-``.py`` path is
    INERT (cargo/.rs scoping is handled downstream, in
    ``run_scoped_verification``'s execute step, not here); a ``conftest.py``
    basename is CONFTEST at any depth; a ``test_*.py``/``*_test.py`` basename
    is COLLECTABLE_TEST (the files pytest will actually collect); any other
    path under a ``tests/`` directory is TEST_DATA (a test-tree member that
    is not pytest-collectable); a ``.py`` file whose *content* defines a
    ``Protocol``/``TypedDict`` subclass is STRUCTURAL; everything else is
    SOURCE.

    *content* may be ``None`` — e.g. the caller has no worktree to read from,
    or chose not to fetch content for a file where STRUCTURAL detection is
    moot (a CONFTEST/COLLECTABLE_TEST/TEST_DATA classification never consults
    it). STRUCTURAL is then simply never detected; this never raises.
    """
    if not path.endswith('.py'):
        return FileKind.INERT

    name = path.rsplit('/', 1)[-1]

    if name == 'conftest.py':
        return FileKind.CONFTEST

    if name.startswith('test_') or name.endswith('_test.py'):
        return FileKind.COLLECTABLE_TEST

    if '/tests/' in path or path.startswith('tests/'):
        return FileKind.TEST_DATA

    if content is not None and (_PROTOCOL_RE.search(content) or _TYPEDDICT_RE.search(content)):
        return FileKind.STRUCTURAL

    return FileKind.SOURCE


def _is_conftest(path: str) -> bool:
    """Return True when *path* is a ``conftest.py`` file."""
    return classify_file(path, None) is FileKind.CONFTEST


def _is_collectable_test_file(path: str) -> bool:
    """Return True for files pytest will actually collect when passed as a target.

    NARROW predicate: ``COLLECTABLE_TEST`` only. A data module under ``tests/``
    (e.g. ``shared/tests/silent_fallthrough_allowlist.py``) is test-tree
    membership (``_is_test_file``) but not this — passing it to pytest
    produces rc=5 ("no tests ran").
    """
    return classify_file(path, None) is FileKind.COLLECTABLE_TEST


def _is_test_file(path: str) -> bool:
    """Return True for test-tree members: collectable tests plus test data.

    BROAD predicate: ``COLLECTABLE_TEST ∪ TEST_DATA``, excluding conftest.
    Distinct from ``_is_collectable_test_file`` (narrow, collectable only).

    ``.py``-only contract: TEST_DATA (like every ``FileKind`` besides
    CONFTEST/COLLECTABLE_TEST) is only ever assigned to a ``.py`` path —
    ``classify_file`` maps every non-``.py`` path to INERT regardless of
    directory, so this returns False for a non-``.py`` file under ``tests/``
    (e.g. ``tests/fixture.json``). That is narrower than a hypothetical bare
    "is this path under tests/" predicate would be. Every current caller
    pre-filters to ``.py`` before calling this, so the narrowing is
    behaviorally invisible today — but a future caller passing an unfiltered
    path list should not assume broad test-tree membership from this alone.
    """
    return classify_file(path, None) in (FileKind.COLLECTABLE_TEST, FileKind.TEST_DATA)


class ScopeKind(StrEnum):
    """The four outcomes ``derive_verify_plan`` can assign a (module, tool) slot."""

    FULL_SUITE = 'full_suite'
    FILE_SCOPED = 'file_scoped'
    SKIPPED = 'skipped'
    TRIVIAL = 'trivial'


def _verify_cmd_to_dict(cmd: VerifyCmd) -> dict:
    """Render *cmd* as a plain JSON-native dict (D3).

    ``ToolKind`` (a StrEnum) renders as ``str``; ``base_flags``/``targets``/
    ``wrappers`` tuples render as lists; ``env`` renders as a plain dict —
    every value is a JSON-native primitive, dict, or list, never a nested
    dataclass or Enum member.
    """
    return {
        'tool': str(cmd.tool),
        'uv_project': cmd.uv_project,
        'cwd_rel': cmd.cwd_rel,
        'base_flags': list(cmd.base_flags),
        'targets': list(cmd.targets),
        'env': dict(cmd.env),
        'wrappers': list(cmd.wrappers),
        'raw': cmd.raw,
    }


@dataclass(frozen=True)
class PlannedRun:
    """One (module, tool) slot's planned outcome — the unit ``derive_verify_plan`` emits.

    Split per tool (never one PlannedRun bundling test/lint/type-check) so D1
    (CONFTEST/TEST_DATA -> FULL_SUITE pytest) and D2 (STRUCTURAL -> unscoped
    pyright) are independently expressible for the SAME module, and a skip is
    an explicit reasoned PlannedRun (``cmd=None``, non-empty ``reason``)
    rather than a silently dropped command (the task-1852 "not silent"
    requirement).

    ``scoped_targets`` is the worktree-root-relative list of files, or pytest
    node ids, this (module, tool) slot was NARROWED to; the task-role merge
    screen's targets are node ids. **Invariant: non-empty iff ``scope_kind is
    ScopeKind.FILE_SCOPED``** — FULL_SUITE is deliberately unscoped and
    SKIPPED/TRIVIAL never ran, so empty is the correct and MEANINGFUL value
    there, not an absence of information. (Pinned by tests, deliberately not
    by a ``__post_init__`` assert: ``verify._safe_derive_executed_fallback_plan``
    swallows exceptions and returns ``None``, so an assert here would
    degrade an invariant violation into losing the ENTIRE plan record —
    silently destroying the very observability this field exists to supply.)

    FIDELITY: it records the scoping INTENT the decision layer computed, NOT
    a guarantee about what the command actually ran on — the executed command
    may be BROADER, never narrower. Two reachable divergences: (i) when
    :func:`scope_prefix_to_keyword` cannot narrow (the keyword is absent, or
    the prefix parses OPAQUE) it returns the command UNSCOPED while the slot
    is still labelled FILE_SCOPED, so a ``type_check_command='mypy src/'``
    slot records the touched files but type-checks the whole tree; (ii) after
    ``verify._executed_fallback_plan`` reconciliation this field still holds
    the DECISION-layer flat list while ``cmd`` is the executed, possibly
    subproject-rescoped or unscoped command — the same intent-vs-execution
    gap :func:`_derive_fallback_runs`' own "Fidelity caveat" paragraph
    documents for ``module_prefix``/``cmd``. Read it as "what the planner
    decided to narrow to", and ``cmd`` as "what ran".

    It exists (task 3219) because ``cmd.targets`` CANNOT answer "which files
    was this scoped to?" whenever ``cmd`` is raw-retained, and two paths
    routinely produce exactly that: the tail-preserving chained-lint accept
    path in :func:`scope_prefix_to_keyword` (which every subproject's
    ``lint_command`` hits, since each chains a sibling checker), and every
    run rebuilt by ``verify._executed_fallback_plan``. In both cases the
    rendered string still carries the narrowed file list, but the
    machine-readable record was lost. It is populated uniformly for chained
    AND unchained FILE_SCOPED runs, so a consumer never has to branch on
    ``cmd.raw`` to read it; where ``cmd.targets`` is also populated the two
    agree, which is a consistency check rather than a second source of truth.

    It lives HERE and not on ``VerifyCmd`` because ``VerifyCmd`` is the
    execution model, whose P3 invariant (``verify_cmd.render``) exists to
    guarantee that no field it carries is silently dropped by ``render()`` —
    a deliberately-non-rendering field there would be precisely the class of
    field P3 forbids, and would make P3 self-contradictory. Relaxing P3 to
    let a raw-retained command carry these targets instead was considered
    and rejected: P3 is a general guard, not a lint on one call site, so
    admitting one caller's provenance need would also free ``cargo_scope``
    and ``serial_pytest`` — which mutate raw-retained commands by rewriting
    ``raw`` — to leave stale structured ``targets`` behind with nothing left
    to catch it. Scoping provenance is a PLAN fact, and ``PlannedRun`` is
    the plan record: sibling to ``scope_kind``/``reason``, which already
    record the WHY of a narrowing to this field's WHAT. It also rides
    untouched through ``verify._executed_fallback_plan``'s
    ``dataclasses.replace``-based reconciliation, which a ``VerifyCmd``-hosted
    field would not.
    """

    module_prefix: str
    cmd: VerifyCmd | None
    scope_kind: ScopeKind
    reason: str
    scoped_targets: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        """Render as a plain JSON-native dict (D3) — see ``_verify_cmd_to_dict``."""
        return {
            'module_prefix': self.module_prefix,
            'cmd': _verify_cmd_to_dict(self.cmd) if self.cmd is not None else None,
            'scope_kind': str(self.scope_kind),
            'reason': self.reason,
            'scoped_targets': list(self.scoped_targets),
        }


@dataclass(frozen=True)
class ScreenNote:
    """A task-role merge screen check that could not run: a note, never a failure.

    ``plans/merge-pre-verify-screen-prd.md`` decision 8 fails a screen error
    open, so the check's ids are dropped from the plan and *message* says why.
    """

    check: str
    message: str


@dataclass(frozen=True)
class ScreenCheck:
    """One manifest check as a :func:`task_screen` evaluation found it.

    *node_ids* are the root-relative ids of it that can run, empty when none can.
    """

    id: str
    module: str
    node_ids: tuple[str, ...]


@dataclass(frozen=True)
class TaskScreen:
    """The task-role merge screen of one verify attempt, evaluated once by :func:`task_screen`.

    *checks* holds every manifest check in manifest order, and *notes* the
    real cause of each id that cannot run. It is evaluated against the module
    registry, never a caller's module set, so an attempt's module set
    (:func:`with_demanded_modules`) and its plan (:func:`derive_verify_plan`)
    share one evaluation.
    """

    checks: tuple[ScreenCheck, ...]
    notes: tuple[ScreenNote, ...]

    @property
    def node_ids_by_module(self) -> Mapping[str, tuple[str, ...]]:
        """The runnable ids of every module holding any, in manifest order."""
        by_module: dict[str, dict[str, None]] = {}
        for check in self.checks:
            if check.node_ids:
                by_module.setdefault(check.module, {}).update(dict.fromkeys(check.node_ids))
        return {module: tuple(ids) for module, ids in by_module.items()}

    def check_ids_of(self, module: str) -> tuple[str, ...]:
        """The ids of *module*'s checks that hold a runnable id."""
        return tuple(check.id for check in self.checks if check.module == module and check.node_ids)


NO_SCREEN = TaskScreen(checks=(), notes=())


@dataclass(frozen=True)
class VerifyPlan:
    """The full set of planned runs for one verify attempt, plus plan-level flags."""

    runs: tuple[PlannedRun, ...]
    needs_pipeline_guard_check: bool = False
    screen_notes: tuple[ScreenNote, ...] = ()

    def to_dict(self) -> dict:
        """Render as a plain JSON-native dict (D3) — attached to ``VerifyResult.plan``."""
        return {
            'runs': [run.to_dict() for run in self.runs],
            'needs_pipeline_guard_check': self.needs_pipeline_guard_check,
            'screen_notes': [{'check': note.check, 'message': note.message} for note in self.screen_notes],
        }

    def restricted_to(self, modules: frozenset[str]) -> VerifyPlan:
        """This plan with only the runs of *modules*, each unchanged."""
        return replace(self, runs=tuple(run for run in self.runs if run.module_prefix in modules))


def _log_dropped_chain_clauses(raw: str, keyword: str, retained: str) -> None:
    """Report the trailing chain clauses a gate REJECT discarded from *raw*.

    Call it only once ``has_unpreserved_chain_clauses(raw, tail)`` holds, and
    only on the path that actually rewrites the command: the scoper's
    bail-outs return the whole original, chain and all, so a record emitted
    before them would name clauses that in fact still run.

    *retained* is the scoper's truncation point — the
    ``keyword_truncation_end``-bounded prefix it already computes as the
    argument to ``parse_config_command`` — and must be a prefix of *raw*.
    The clause COUNT is the top-level `&&` SEGMENT DELTA across it, NOT
    ``len(split_top_level_and(raw)) - 1``: that earlier form counted every
    clause in the whole original, which is right only when the keyword sits in
    segment 0, and every ``cd X && <tool>`` config in this repo puts it in
    segment 1. Measured, it over-reported the root ``type_check_command`` as 5
    dropped clauses when 4 were dropped, and the root ``test_command`` as 15
    when 14 were.

    LEVEL and wording are decided by WHAT WAS DROPPED, via
    ``describe_dropped_clauses``, not by which slot is running. If any dropped
    clause re-invokes the tool at an argv-head position the truncation is an
    intended SAME-TOOL FAN-OUT -> DEBUG, not the WARNING the reverse-dependency
    widening's no-op uses: BOTH root configs are this case and hit it on every
    fallback verify, so a louder level would be steady noise that trains
    operators to ignore the record. If no dropped clause invokes the tool it is
    a genuine SIBLING CHECK that will now never run -> INFO, the
    possible-false-GREEN direction, matching the level
    ``verify._with_junitxml_str`` uses for the missing junit report, whose
    shape this record mirrors.

    That replaces an earlier rule keyed on ``keyword == 'pytest'``, which
    conflated which slot is running with what kind of chain got truncated.
    They come apart in both directions on real configs: this repo's root
    ``test_command`` is a pure pytest FAN-OUT with no sibling checker anywhere
    (so the keyword rule reported the highest-frequency pytest-slot record in
    the repo at INFO, claiming a dropped sibling check that does not exist),
    while a ``cd``-rejected pyright chain ending in ``python3
    scripts/check_pyright_config.py src`` is a genuine sibling check the
    keyword rule buried at DEBUG under fan-out prose.
    """
    dropped, fan_out = describe_dropped_clauses(raw, retained, keyword)
    logger.log(
        logging.DEBUG if fan_out else logging.INFO,
        'scope-to-keyword %r dropped %d trailing chain clause(s) from %r '
        '(gate rejected tail preservation) — %s',
        keyword,
        len(dropped),
        raw,
        'an intended same-tool fan-out truncation'
        if fan_out
        # "this command", not "the test command": the sibling case is no
        # longer pytest-specific now that the classification comes from the
        # dropped clauses rather than from the keyword.
        else 'a sibling check chained onto this command will NOT run for this '
        'verify',
    )


def scope_prefix_to_keyword(raw: str, keyword: str, files: list[str]) -> VerifyCmd:
    """Scope *raw* to *files*, first-clause-scoping a raw-retained chain.

    Returns a ``VerifyCmd`` because ``PlannedRun.cmd`` stores structured
    commands; ``verify._scope_to_keyword`` is this function rendered to a
    string.

    Within the matched segment, *raw* is ALWAYS truncated to everything up to
    and including the first occurrence of *keyword* before being (re-)parsed,
    regardless of whether the untruncated segment would itself have parsed as
    one structured command. Any flags trailing the target are therefore
    dropped: a value-taking flag after the target (e.g. ``'ruff check src/
    --select E'``) would otherwise have its value misread as an extra target
    by ``scope_to``, so truncating first — not scoping the whole parsed
    command — is what keeps this safe as well as byte-identical.

    A trailing ``&&``-chained clause is decided by the gate, not by that
    truncation. A SIBLING CHECKER (a different tool, no ``cd`` sequencing —
    every subproject's ``lint_command`` chains a ``python3 .../check_*.py
    <dir>`` gate after ``ruff check``) is PRESERVED unscoped and verbatim,
    because it asserts a whole-directory invariant that narrowing would
    break. A SAME-TOOL FAN-OUT (the root config's ``cd X && npx pyright``
    chain) is still dropped: preserving it would run two more subprojects
    unscoped AND leave a ``cd ../orchestrator`` that misresolves once
    ``strip_cwd`` has removed the leading ``cd``.

    The PYTEST slot is excluded from tail preservation outright (task 3218):
    ``'pytest'`` is off the gate's ``_TAIL_PRESERVING_KEYWORDS``, so a
    chained ``test_command`` always truncates and the returned ``VerifyCmd``
    stays STRUCTURED (``raw is None``) — which is what keeps
    ``with_junitxml`` and ``with_pytest_timeout`` live on it. A preserved
    tail there would have silently cost the junit report that drives
    ``_extract_failing_test_ids_from_junit``, flake confirmation and the
    per-test timeout floor. The dropped clauses are not silent: a
    multi-clause command whose tail the gate rejects is reported by
    :func:`_log_dropped_chain_clauses`, naming the keyword and the
    dropped-clause count — at DEBUG when a dropped clause re-invokes the tool
    (an intended same-tool fan-out truncation), at INFO when none does (a
    sibling check that will now never run), independent of which slot is
    running. It is emitted only on the rewriting path: both bail-outs below
    return *raw* with its chain intact, so nothing is dropped there and
    nothing is reported.

    If the *keyword*-prefix parses into a structured, non-OPAQUE command, it
    is scoped to *files*. When a tail was preserved the result is returned
    raw-retained — ``VerifyCmd(tool=<scoped tool>, raw=render(scoped) +
    tail)`` — the same shape both bail-outs below already produce, which
    ``render`` reproduces byte-for-byte. The real ``ToolKind`` is kept rather
    than OPAQUE so ``run.cmd.tool`` stays meaningful downstream.

    That raw-retained return drops the structured ``targets`` by design (P3),
    so the narrowed file list is not recoverable from the returned ``cmd``;
    scoping provenance is recorded by the caller on
    :class:`PlannedRun`'s ``scoped_targets`` — see that field's docstring.

    *keyword* absent from *raw*, or the prefix not parsing into one
    recognised structured invocation (P1), leaves *raw* untouched: the
    returned ``VerifyCmd`` is forced raw-retained (``raw=raw`` — the full
    original, never the gate's head) so rendering it reproduces *raw*
    byte-for-byte even when *raw* itself would otherwise have parsed into a
    structured command — a from-scratch render of which is only
    argv-equivalent, not guaranteed byte-identical, to the original string
    (e.g. a ``--directory`` flag renders back as a leading ``cd``).
    """
    parsed = parse_config_command(raw)
    unscoped = parsed if parsed.raw is not None else VerifyCmd(tool=parsed.tool, raw=raw)

    head, tail = split_chain_tail(raw, keyword)
    idx = head.find(keyword)
    if idx == -1:
        return unscoped
    # Task 3931 / esc-3805-1: token-aware. The old byte-offset slice cut
    # mid-token at the `@` of a pinned npx package spec, destroying the pin
    # before the re-parse.
    retained = head[: keyword_truncation_end(head, idx + len(keyword))]
    prefix_parsed = parse_config_command(retained)
    if prefix_parsed.tool is ToolKind.OPAQUE or prefix_parsed.raw is not None:
        return unscoped
    # Sited AFTER both bail-outs on purpose — each returns *unscoped*, i.e.
    # *raw* in full with its chain intact, so nothing is dropped there and a
    # record would name clauses that in fact still run. Only the rewriting
    # path below actually discards them.
    #
    # `retained` is what makes the reported count right: it is the truncation
    # point, so the clauses past it are exactly the ones this call discards.
    if has_unpreserved_chain_clauses(raw, tail):
        _log_dropped_chain_clauses(raw, keyword, retained)
    scoped = strip_cwd(promote_cwd_to_project(scope_to(prefix_parsed, files)))
    if not tail:
        return scoped
    return VerifyCmd(tool=scoped.tool, raw=f'{render(scoped)} {tail}')


def _names_a_config_file(flag: str) -> bool:
    """True for an explicit ``-c``/``--config-file`` in any spelling, which overrides pytest's walk."""
    if flag == '--config-file' or flag.startswith('--config-file='):
        return True
    return flag.startswith('-c') and not flag.startswith('--')


def escapes_reader_root(path: str) -> bool:
    """True for a normalised path that is absolute or climbs above a worktree reader's root."""
    return posixpath.isabs(path) or path == '..' or path.startswith('../')


def pytest_config_path_for_command(
    cmd: VerifyCmd,
    worktree_reader: Callable[[str], str | None],
) -> str | None:
    """The worktree-relative config file pytest reads for *cmd*, else None.

    THE one answer to "where is the ini file", shared by the marker-deselection
    probe (:func:`deselecting_expression_for_command`) and the serial-recovery
    addopts derivation (:func:`governing_addopts`): were two consumers to
    answer differently, one would describe a config the command never applies.

    WHERE: pytest's own walk (``_pytest/config/findpaths.py::determine_setup``),
    started at the common ancestor of the command's positional targets — each
    stripped of its ``::`` node id and resolved against the command's effective
    cwd (a leading ``cd X &&``, or ``uv run --directory X``) — or at that cwd
    when it names no target. A target *worktree_reader* can read is a file and
    stands for its parent directory, as in pytest's ``get_dirs_from_args``; any
    other is walked as a directory. That is exact for a directory, a dotted
    one (``tests/v1.2/``) included, and harmless for a missing target: it holds
    no config, and pytest refuses a run that names one. NOT any module prefix,
    and NOT the cwd alone. The ``scripts`` and ``tests/scripts``
    modules run ``uv run --project shared pytest tests/scripts/ scripts/tests/``
    from the REPO ROOT (``--project`` does not shift cwd), and those targets'
    common ancestor is the root, so the root config applies. A scoped,
    cwd-stripped ``uv run --project orchestrator pytest
    orchestrator/tests/test_x.py::T::t`` starts at ``orchestrator/tests`` and
    finds ``orchestrator/pyproject.toml``, where the cwd alone would have named
    the root's.

    BOUNDED at the reader's root: the walk never looks above it, so any config
    it finds is the same one pytest finds first, and finding none refuses —
    correct-or-None (``pytest_markers.py::locate_pytest_config``).

    REFUSES rather than guesses, each fail-safe for every consumer:

    1. a *cmd* that is not PYTEST at all (``npm test``, a shell script): a
       pyproject's ``addopts`` describe a suite this command never invokes;
    2. a raw-retained command (``cmd.raw is not None`` — OPAQUE, or an ``&&``
       chain): neither the effective cwd nor which invocation is meant is
       recoverable from it. ``scope_prefix_to_keyword`` truncates a chained
       ``test_command`` to its FIRST ``pytest`` clause, and each ``cd X &&``
       clause reads its own config;
    3. an explicit ``-c``/``--config-file``, which replaces the walk;
    4. a target or cwd that is absolute or escapes the reader's root.
    """
    if cmd.tool is not ToolKind.PYTEST or cmd.raw is not None:
        return None
    if any(_names_a_config_file(flag) for flag in cmd.base_flags):
        return None
    cwd = posixpath.normpath(cmd.cwd_rel or '.')
    paths = [posixpath.normpath(posixpath.join(cwd, target.split('::')[0])) for target in cmd.targets]
    if escapes_reader_root(cwd) or any(escapes_reader_root(path) for path in paths):
        return None
    start_dirs = [
        posixpath.dirname(path) if worktree_reader(path) is not None else path
        for path in paths
    ]
    start = posixpath.commonpath(start_dirs) if start_dirs else cwd
    return locate_pytest_config(start, worktree_reader)


def _governing_pyproject(
    cmd: VerifyCmd,
    worktree_reader: Callable[[str], str | None],
) -> str | None:
    """The config path pytest reads for *cmd* when it is a ``pyproject.toml``.

    Only a pyproject's addopts are readable here; a ``pytest.ini`` /
    ``tox.ini`` / ``setup.cfg`` / ``pytest.toml`` governing config is a
    deliberate refusal — an under-fire, never an over-fire.
    """
    path = pytest_config_path_for_command(cmd, worktree_reader)
    if path is None or posixpath.basename(path) != 'pyproject.toml':
        return None
    return path


def governing_addopts(
    cmd: VerifyCmd,
    worktree_reader: Callable[[str], str | None],
) -> tuple[str, ...]:
    """The RAW ``addopts`` tokens pytest will apply for *cmd*, else ``()``.

    xdist tokens included; ``verify_cmd.py::serial_pytest`` strips them.
    ``()`` covers no resolvable ``pyproject.toml`` (see
    :func:`pytest_config_path_for_command`), no ``addopts`` key, and a native
    ``[tool.pytest]`` (toml mode) table.
    """
    path = _governing_pyproject(cmd, worktree_reader)
    if path is None:
        return ()
    return tuple(addopts_tokens(worktree_reader(path)) or ())


def deselecting_expression_for_command(
    test_command: str | None,
    targets: Sequence[str],
    worktree_reader: Callable[[str], str | None],
) -> str | None:
    """*test_command*'s effective ``-m`` expression when it provably deselects EVERY target.

    Returns None — "keep today's FILE_SCOPED behaviour" — for every other case,
    including any unreadable file or unparseable expression. See
    :mod:`orchestrator.pytest_markers` for the soundness and cost arguments;
    both reads go through the SAME injected *worktree_reader*, so this function
    introduces no filesystem access of its own.

    SHARED BY BOTH ARMS (task 3513): the module arm passes ``mc.test_command``
    plus that module's touched COLLECTABLE_TEST files
    (:func:`_derive_module_runs` arm 4a, task 3494); the fallback arm passes the
    ALREADY-EXECUTED fallback command plus its resolved file targets
    (:func:`widen_fallback_for_marker_deselection`). Keeping ONE implementation
    of "which commands are refused" and "where the ini file is looked for" is
    load-bearing: were the two arms to answer differently, the arm with the
    weaker guards would over-fire on a config its command never applies.

    That sharing is also how both arms acquired CLASS-level marker detection
    (task 4561) without either one being edited: the probe's module-wide tier
    is ``orchestrator/pytest_markers.py::guaranteed_marker_names``, which now
    proves a class-level ``pytestmark`` or class decorator too — but only where
    its all-items-accounted-for guard can show every collected item lives
    inside a marked class. Widening that ONE tier gave both arms the capability
    in one place; adding a second call site to "wire up" the other arm would
    have created exactly the divergence this shared probe exists to prevent.

    *targets* are worktree-ROOT-relative (the frame *worktree_reader* reads in),
    while the command's own targets may be cwd-relative. A caller holding
    cwd-relative targets must resolve them first.

    WHERE the ini file is looked for, and which commands are refused outright:
    :func:`pytest_config_path_for_command`, shared with the serial-recovery
    addopts derivation. Only a governing ``pyproject.toml`` is consulted, so a
    module configured through ``pytest.ini`` / ``setup.cfg`` / ``tox.ini``
    simply never widens — a deliberate UNDER-fire, never an over-fire.
    """
    if not test_command:
        return None
    config_path = _governing_pyproject(parse_config_command(test_command), worktree_reader)
    if config_path is None:
        return None
    return deselecting_expression_for_targets(
        targets,
        worktree_reader(config_path),
        test_command,
        worktree_reader,
    )


def widen_fallback_for_marker_deselection(
    fallback: ModuleConfig,
    worktree_reader: Callable[[str], str | None],
) -> tuple[ModuleConfig, str | None]:
    """Widen an EXECUTED fallback config whose file-scoped pytest run is fully deselected.

    Returns ``(config, reason)``: the input *fallback* unchanged and a ``None``
    reason whenever no widening is proven — the one-directional fail-safe task
    3494 established, here closing its twin arm (task 3513).

    WHAT IT IS GIVEN: the ALREADY-EXECUTED fallback ``ModuleConfig``, i.e. the
    output of ``verify._build_fallback_config`` after ``_apply_cargo_scope``.
    That is the whole point of the layering. :func:`_derive_fallback_runs` is a
    pure DECISION function that cannot see the subproject rescoping
    ``_build_fallback_config`` performs (its own "Fidelity caveat" paragraph),
    so a probe there could read a ``pyproject.toml`` the executed command never
    applies — the OVER-fire task 3494 forbids. Here the command's OWN SHAPE
    decides, and the rescoping has already happened.

    That is also where the feared over-fire is closed STRUCTURALLY rather than
    by re-deriving "would ``_build_fallback_config`` rescope?" (which would
    duplicate ``_single_subproject_prefix`` / ``_root_plus_single_subproject_prefix``
    — a second copy of a filesystem decision, free to drift). Each guard below
    refuses a shape whose rootdir or scoping is not recoverable from the string:

    * ``test_command is None`` — the "no collectable tests" branch produced no
      pytest run at all, so there is nothing to widen;
    * NOT ``ToolKind.PYTEST`` — a pyproject's ``addopts`` describe a suite this
      command never invokes;
    * ``parsed.raw is not None`` — a raw-retained command (the task-2368 mixed
      root+subproject chain, every ``uv run --extra ... pytest`` shape) hides
      BOTH its effective rootdir and which clause the scoping applied to;
    * ``not parsed.targets`` — a configured suite runs VERBATIM and unscoped
      (``_build_fallback_config`` never file-scopes one), so it has no targets
      to drop and cannot be the zero-collecting shape.

    A directory target needs no guard of its own: ``verify._worktree_reader`` is
    ``is_file()``-guarded and answers None for a directory, and
    :func:`deselecting_expression_for_command` refuses any target it cannot
    read. The conftest branch's directory targets are therefore unprovable, and
    unprovable means unchanged.

    THE REMEDY is the same as arm 4a's: ``replace(parsed, targets=())`` — the
    unscope operation, whose two rendered forms are ``'pytest'`` and
    ``'cd <sub> && uv run pytest'`` — re-rendered rather than hand-built, so
    every other flag the executed command carries survives verbatim. Only
    ``test_command`` moves; ``lint_command``/``type_check_command`` are
    untouched, marker deselection being a pytest-only concern.

    It is WIDENING, not SKIPPING, for the reason task 3494 chose the same: the
    task-1852 SKIP precedent applies where there is NO suite at all to run,
    whereas the proof that an ``-m`` expression exists at this rootdir is
    itself evidence of a real marker-partitioned suite. Skipping would convert
    a false RED into a silent no-coverage GREEN.

    It is DEGRADATION, so it says so. The widened run applies the SAME
    ``addopts``, which means the very files that triggered it remain deselected
    and go UNRUN — the widening buys a run of the suite's OTHER tests, not
    coverage of the changed lines. ``ScopeKind.FULL_SUITE`` forbids
    ``scoped_targets`` (``PlannedRun``'s invariant), so the returned reason is
    the only channel that can record which files went unexecuted, and it names
    them explicitly rather than reading as "the change was verified".

    RESIDUAL RISK, documented rather than hidden: if the widened suite ALSO
    collects zero items, rc=5 remains a genuine RED. ``verify_classify
    ._classify_opaque`` is deliberately untouched by this task — it carries the
    task-1852 invariant verbatim and must stay RED for a target that vanished
    for any other reason.
    """
    if not fallback.test_command:
        return fallback, None
    parsed = parse_config_command(fallback.test_command)
    if parsed.tool is not ToolKind.PYTEST or parsed.raw is not None:
        return fallback, None
    if not parsed.targets:
        return fallback, None

    # The executed command's targets are relative to ITS cwd, while
    # *worktree_reader* reads worktree-root-relative paths. Resolve before
    # probing, and reuse the resolved list in the reason so an operator sees the
    # same paths the rest of the plan record uses.
    cwd_rel = parsed.cwd_rel
    resolved = [
        t if not cwd_rel or cwd_rel == '.' else f'{cwd_rel}/{t}'
        for t in parsed.targets
    ]
    deselecting = deselecting_expression_for_command(
        fallback.test_command, resolved, worktree_reader,
    )
    if deselecting is None:
        return fallback, None

    unrun = ', '.join(resolved)
    reason = (
        f'pytest: touched test file(s) {unrun} are ALL deselected by the effective '
        f'-m {deselecting!r} — fallback full suite instead of a zero-collecting '
        f'file-scoped run (rc=5); those file(s) stay deselected in this run too '
        f'and are NOT executed by it'
    )
    return replace(fallback, test_command=render(replace(parsed, targets=()))), reason


def _derive_module_runs(
    mc: ModuleConfig,
    existing_files: list[str],
    worktree_reader: Callable[[str], str | None],
    role: Literal['merge', 'task'] = 'task',
    *,
    list_pkg_tests: Callable[[str], list[str]] | None = None,
) -> list[PlannedRun]:
    """Derive one ModuleConfig's PlannedRuns — one per (module, tool) slot.

    Filters *existing_files* to ``.py`` files under ``mc.prefix + '/'`` and
    classifies each EXACTLY ONCE via :func:`classify_file` (content is read
    through *worktree_reader* only when ``mc.type_check_command`` is
    configured — only STRUCTURAL detection needs content, and only
    ``.type_check_command``'s outcome can change because of it). Zero
    matching files yields a single explicit SKIPPED PlannedRun rather than
    silently contributing nothing (mirrors ``scope_module_config``'s
    ``return None`` "caller must skip this subproject" contract, upgraded to
    an explicit reasoned run).

    Each per-tool run's ``reason`` is prefixed with the tool name
    (``'lint:'``/``'pyright:'``/``'pytest:'``) so a caller can recover tool
    identity even for a SKIPPED slot, whose ``cmd`` is ``None``.

    *role* (λ, task 2589, R3; widened by task 3294; narrowed by task 7253) is
    the task-role pytest floor's policy fork. At ``role == 'task'``, ANY
    touched SOURCE/STRUCTURAL file under the prefix fires the floor — whether
    or not collectable test files were touched in the same diff — and the
    floor runs those touched tests plus the owning module's whole-tree guard
    family (:func:`_task_role_production_pytest_run`). Only a test-tree-ONLY
    diff keeps plain FILE_SCOPED selection (R3's
    "touched-test-only diffs keep file-scoped selection"). ``role ==
    'merge'`` is unchanged in every cell (R4): it keeps the legacy
    FILE_SCOPED/SKIPPED shape, because the broad merge gate is a separate,
    knob-gated widening (see ``_derive_full_suite_runs``/
    ``merge_verify_breadth``), not this floor.

    WHY the floor sits ABOVE the collectable-test branch (task 3294):
    coverage must be MONOTONE in the diff. λ placed it below, so it only
    fired when the module's touched files contained no collectable test at
    all — a source-only diff paid the owning module's full suite, but that
    same diff plus a test file narrowed to just that test file. Adding a test
    REMOVED coverage. Task 3033 is the incident: its diff touched
    ``workflow.py`` plus tests, the plan file-scoped to 36 items instead of
    the module's ~13188, and a regression in
    ``test_workflow_resume_on_progress.py`` — a DIFFERENT consumer of
    ``workflow.py`` — was structurally invisible and reached a debugger.

    The predicate covers SOURCE ∪ STRUCTURAL, never SOURCE alone, because
    :func:`classify_file` returns STRUCTURAL for a Protocol/TypedDict-defining
    production file only when content is read — and content is read only when
    ``mc.type_check_command`` is set (see the ``need_structural`` guard
    above). ``workflow.py`` is exactly such a file. A SOURCE-only predicate
    would therefore make pytest breadth silently depend on whether a module
    happens to configure a type checker.

    MARKER DESELECTION (task 3494, escalation esc-3292-1): :func:`classify_file`
    is purely PATH-based, so a ``test_*.py`` basename is COLLECTABLE_TEST
    regardless of whether pytest would actually collect anything from it. When
    the module's own ``addopts`` deselect every item in every touched test file
    — as ``orchestrator``'s ``-m 'not warm_lane_bash'`` does for
    ``tests/test_warm_lane_bash_suite.py``, whose module-level ``pytestmark``
    carries that marker — the arm-4 FILE_SCOPED run collects ZERO items, pytest
    exits rc=5, and ``verify_classify._classify_opaque`` classifies rc=5 as RED.
    A false RED on a diff that touched a real, passing test file.

    This is the SECOND instance of the task-1852 class ("the path says
    collectable, pytest collects zero"), and it is fixed where the first one was
    — in THIS scoping layer, by widening to the owning module's full suite —
    rather than by softening rc=5 in the classification layer, which stays a
    genuine RED for a target that vanished for any other reason.

    The probe is FAIL-SAFE in exactly one direction: any unreadable file,
    unparseable expression, or merely-unknown marker yields no widening, i.e.
    precisely the pre-3494 behaviour. Its extra I/O is bounded at one
    ``worktree_reader`` read of the effective-rootdir ``pyproject.toml`` per
    ModuleConfig — through the same content-cached reader used above, so a
    target already read for STRUCTURAL detection costs nothing further — and
    ZERO target reads for a module that declares no ``-m`` expression at all.
    See :func:`deselecting_expression_for_command` for where that ini file is
    looked for and which commands are refused outright.

    The widened run applies the SAME addopts, so the touched file(s) remain
    deselected in it: the widening converts a false RED into a run of the
    module's OTHER tests, not into coverage of the changed lines. That is the
    right trade (a bucketed suite is re-selected by its own dedicated lane, and
    ``not integration``/``not smoke`` tests are excluded deliberately), but it
    is degradation, so the emitted ``reason`` names the still-unrun file(s)
    explicitly rather than reading as "the change was verified".

    The TWIN of this arm lives in :func:`_derive_fallback_runs`, and is closed
    (task 3513) one layer down rather than in that decision function — by
    :func:`widen_fallback_for_marker_deselection`, against the ALREADY-EXECUTED
    fallback config. Both arms share this arm's probe,
    :func:`deselecting_expression_for_command`, so the two can never disagree
    about which commands are refused or where the ini file is looked for. See
    that function's own paragraph for why the fallback arm needs the extra
    layer.
    """
    scoped = _touched_py_under(mc.prefix, existing_files)
    if not scoped:
        return [PlannedRun(mc.prefix, None, ScopeKind.SKIPPED, 'no files under prefix')]

    # Guard: content is only consulted by classify_file's STRUCTURAL check, so
    # skip the I/O entirely when there is no type-check command to widen.
    need_structural = bool(mc.type_check_command)
    kinds: dict[str, FileKind] = {
        f: classify_file(f, worktree_reader(f) if need_structural else None)
        for f in scoped
    }

    conftest_trigger = next((f for f, k in kinds.items() if k is FileKind.CONFTEST), None)
    test_data_trigger = next((f for f, k in kinds.items() if k is FileKind.TEST_DATA), None)
    structural_trigger = next((f for f, k in kinds.items() if k is FileKind.STRUCTURAL), None)
    collectable_tests = [f for f, k in kinds.items() if k is FileKind.COLLECTABLE_TEST]
    # Task 3294: SOURCE ∪ STRUCTURAL, never SOURCE alone — see the *role*
    # paragraph in this function's docstring for why the union is load-bearing.
    production_trigger = next(
        (f for f, k in kinds.items() if k in (FileKind.SOURCE, FileKind.STRUCTURAL)), None,
    )

    runs: list[PlannedRun] = []

    # -- lint: always FILE_SCOPED to every matched file — ruff has no
    # cross-file invariant to protect, unlike pyright's Protocol/TypedDict
    # concern (D2), so there is no "widen to full suite" branch here. --
    if mc.lint_command:
        lint_cmd = scope_prefix_to_keyword(mc.lint_command, 'ruff check', scoped)
        runs.append(PlannedRun(
            mc.prefix, lint_cmd, ScopeKind.FILE_SCOPED, 'lint: file-scoped to touched file(s)',
            scoped_targets=tuple(scoped),
        ))
    else:
        runs.append(PlannedRun(
            mc.prefix, None, ScopeKind.SKIPPED, 'lint: no lint_command configured',
        ))

    # -- pyright: FULL_SUITE (unscoped) when a STRUCTURAL file is present (D2)
    # — file-scoped pyright cannot verify cross-file Protocol/TypedDict
    # conformance — else FILE_SCOPED. --
    if mc.type_check_command:
        if structural_trigger is not None:
            type_cmd = parse_config_command(mc.type_check_command)
            runs.append(PlannedRun(
                mc.prefix, type_cmd, ScopeKind.FULL_SUITE,
                f'pyright: structural file {structural_trigger} requires unscoped type check',
            ))
        else:
            type_cmd = scope_prefix_to_keyword(mc.type_check_command, 'pyright', scoped)
            runs.append(PlannedRun(
                mc.prefix, type_cmd, ScopeKind.FILE_SCOPED,
                'pyright: file-scoped to touched file(s)',
                scoped_targets=tuple(scoped),
            ))
    else:
        runs.append(PlannedRun(
            mc.prefix, None, ScopeKind.SKIPPED, 'pyright: no type_check_command configured',
        ))

    # -- pytest: a six-arm cascade, in this order --
    #   1. CONFTEST touched      -> FULL_SUITE (D1: fixtures/hooks affect the
    #      whole subtree)
    #   2. TEST_DATA touched     -> FULL_SUITE (D1: consumed by tests we can't
    #      enumerate from the path alone)
    #   3. role='task' AND a production (SOURCE ∪ STRUCTURAL) file touched
    #      -> FILE_SCOPED to the touched tests plus the module's whole-tree
    #      guard family, else the FULL_SUITE floor. It sits HERE, above arm 4,
    #      so that coverage is monotone in the diff: co-committing a test only
    #      adds a target.
    #   4a. collectable tests, ALL provably deselected by the module's own `-m`
    #      -> FULL_SUITE, the task-3494 arm. It sits BELOW arms 1-3 so those
    #      never reach it (arm 3 runs the same probe over its own selection),
    #      and it is a sub-branch of arm 4 rather than a peer because it fires
    #      only on the selection arm 4 would otherwise emit. See the MARKER
    #      DESELECTION paragraph in this function's docstring.
    #   4b. collectable tests     -> FILE_SCOPED to them
    #   5. otherwise             -> an explicit reasoned SKIPPED (the task-1852
    #      "not silent" requirement: never a dropped command)
    # Arm 5 is reachable only at role='merge'. At role='task' every
    # non-conftest, non-test-data .py file under the prefix is either a
    # COLLECTABLE_TEST or SOURCE/STRUCTURAL, and `scoped` is non-empty by the
    # guard above — so arm 3 or arm 4 always fires first. --
    if mc.test_command:
        if conftest_trigger is not None:
            test_cmd = parse_config_command(mc.test_command)
            runs.append(PlannedRun(
                mc.prefix, test_cmd, ScopeKind.FULL_SUITE,
                f'pytest: conftest touched ({conftest_trigger}) — full suite required',
            ))
        elif test_data_trigger is not None:
            test_cmd = parse_config_command(mc.test_command)
            runs.append(PlannedRun(
                mc.prefix, test_cmd, ScopeKind.FULL_SUITE,
                f'pytest: test-data module touched ({test_data_trigger}) — full suite required',
            ))
        elif role == 'task' and production_trigger is not None:
            runs.append(_task_role_production_pytest_run(
                mc.prefix, mc.test_command, production_trigger, collectable_tests,
                whole_tree_guard_family(mc.prefix, list_pkg_tests, worktree_reader),
                worktree_reader,
            ))
        elif collectable_tests:
            deselecting = deselecting_expression_for_command(
                mc.test_command, collectable_tests, worktree_reader,
            )
            if deselecting is not None:
                test_cmd = parse_config_command(mc.test_command)
                # The widened run applies the SAME addopts, so the very files
                # that triggered the widening stay deselected in it — they are
                # NOT executed here. FULL_SUITE forbids scoped_targets
                # (PlannedRun's invariant), so naming them in the reason is the
                # only channel left for recording which files went unrun; a
                # bare "ran the owning module's full suite" would read as "the
                # change was verified" and be exactly the silent degradation
                # the repo's design invariants forbid.
                unrun = ', '.join(collectable_tests)
                runs.append(PlannedRun(
                    mc.prefix, test_cmd, ScopeKind.FULL_SUITE,
                    f'pytest: touched test file(s) {unrun} are ALL deselected by the '
                    f"module's -m {deselecting!r} — owning-module full suite instead of a "
                    f'zero-collecting file-scoped run (rc=5); those file(s) stay '
                    f'deselected in this run too and are NOT executed by it',
                ))
            else:
                test_cmd = scope_prefix_to_keyword(mc.test_command, 'pytest', collectable_tests)
                runs.append(PlannedRun(
                    mc.prefix, test_cmd, ScopeKind.FILE_SCOPED,
                    'pytest: file-scoped to touched test file(s)',
                    scoped_targets=tuple(collectable_tests),
                ))
        else:
            runs.append(PlannedRun(
                mc.prefix, None, ScopeKind.SKIPPED,
                'pytest: no collectable test files touched — nothing to run',
            ))
    else:
        runs.append(PlannedRun(
            mc.prefix, None, ScopeKind.SKIPPED, 'pytest: no test_command configured',
        ))

    return runs


def whole_tree_guard_family(
    prefix: str,
    list_pkg_tests: Callable[[str], list[str]] | None,
    worktree_reader: Callable[[str], str | None],
) -> tuple[str, ...]:
    """*prefix*'s collectable tests that :func:`is_whole_tree_guard_module` admits, sorted.

    Only a listed file whose content marks it a guard is classified, so a
    touched test outside the family is classified once, by the diff alone.
    ``()`` when no *list_pkg_tests* seam was supplied: nothing can be enumerated.
    """
    if list_pkg_tests is None:
        return ()
    return tuple(sorted(
        path for path in list_pkg_tests(prefix)
        if is_whole_tree_guard_module(worktree_reader(path)) and _is_collectable_test_file(path)
    ))


def _task_role_production_pytest_run(
    prefix: str,
    test_command: str,
    production_trigger: str,
    collectable_tests: list[str],
    guard_family: tuple[str, ...],
    worktree_reader: Callable[[str], str | None],
) -> PlannedRun:
    """Arm 3: the task-role floor for a diff touching production code under *prefix*.

    FILE_SCOPED to *collectable_tests* plus *guard_family* (touched first,
    deduplicated), else the task-3294 full-suite floor when there is no family
    or the module's own ``-m`` would deselect the whole narrowed selection.
    Why it is narrowed, and when to re-widen it: ``docs/task-role-pytest-floor.md``.
    """
    if not guard_family:
        return _task_3294_floor_run(
            prefix, test_command, production_trigger, collectable_tests,
            why=f'no whole-tree guard family found for {prefix}',
        )
    targets = tuple(dict.fromkeys((*collectable_tests, *guard_family)))
    deselecting = deselecting_expression_for_command(test_command, targets, worktree_reader)
    if deselecting is not None:
        return _task_3294_floor_run(
            prefix, test_command, production_trigger, collectable_tests,
            why=f'the narrowed selection is entirely deselected by -m {deselecting!r}',
        )
    return PlannedRun(
        prefix,
        scope_prefix_to_keyword(test_command, 'pytest', list(targets)),
        ScopeKind.FILE_SCOPED,
        f'pytest: production module touched ({production_trigger}) — task role runs '
        f'{len(collectable_tests)} touched test file(s) plus the {len(guard_family)}-module '
        'whole-tree guard family instead of the owning-module full suite (task-3294 floor '
        'narrowed by gate 5702); the full suite runs at the merge gate',
        scoped_targets=targets,
    )


def _task_3294_floor_run(
    prefix: str,
    test_command: str,
    production_trigger: str,
    collectable_tests: list[str],
    *,
    why: str,
) -> PlannedRun:
    """The task-3294 owning-module full-suite floor, with *why* it was not narrowed.

    A mixed diff (production + co-committed tests) is never described as
    "source-only", and says its touched tests did NOT narrow the run, so the
    widened run reads as policy rather than a scoper bug.
    """
    if collectable_tests:
        reason = (
            f'pytest: production module touched ({production_trigger}) — '
            'owning-module full suite (task role); co-committed test file(s) '
            'do NOT narrow it; sibling modules NOT run'
        )
    else:
        reason = (
            'pytest: source-only diff — owning-module full suite (task role); '
            'sibling modules NOT run'
        )
    return PlannedRun(
        prefix, parse_config_command(test_command), ScopeKind.FULL_SUITE,
        f'{reason} — not narrowed: {why}',
    )


def merge_breadth_is_full(config: OrchestratorConfig | None) -> bool:
    """True iff *config*'s merge gate breadth is ``'full'``.

    A ``None`` *config* (every role='task' caller, and most existing tests)
    is not full: it carries no module registry for
    :func:`effective_merge_module_configs` to widen to, so it keeps the legacy
    per-touched-module shape. Every role='task' caller is unaffected either
    way, because breadth is merge-role-gated.
    """
    return config is not None and config.merge_verify_breadth == 'full'


# The name this module's own callers read, so that the patch of it in
# orchestrator/tests/test_verify_plan.py reaches them;
# tests/scripts/test_config_retune_gate_decision.py calls it too. Other
# modules import merge_breadth_is_full.
_merge_breadth_is_full = merge_breadth_is_full


def effective_merge_module_configs(
    config: OrchestratorConfig | None,
    module_configs: list[ModuleConfig],
) -> list[ModuleConfig]:
    """The module set a MERGE-role verify actually covers.

    Under ``merge_verify_breadth='full'`` a merge verify executes EVERY
    registered module, not just the ones the merging task happened to touch —
    so *this*, not the caller's task-scoped list, is the set every downstream
    consumer must reason against. Flake-ledger PRD §8.2 / task 3787 (γ).

    ORDERING INVARIANT (INV-5). Call this ONCE, at the merge-request boundary
    in ``merge_queue._run_post_merge_verify``, ahead of both
    ``build_merge_verify_spec`` and every ``LocalRunner(...)`` construction.
    The local runner, the wire spec (and hence the remote's reconstruction of
    it in ``verify_runner.run_merge_verify_on_worktree``) and the merge-flake
    suppression gate then receive the IDENTICAL set BY CONSTRUCTION, rather
    than by an assertion that two sites independently agree. The parenthetical
    REMOTE leg was only made true by task 4536, which installs the spec's set
    as that reconstructed config's registry — see
    ``verify_runner.run_merge_verify_on_worktree``; until then it was
    aspirational. Before this helper the expansion was
    reimplemented inline at two sites inside
    ``run_scoped_verification``, each rebinding a local that never propagated
    out: the run executed the full registry while the suppression gate still
    mapped failing node-ids against the task's own modules, so a red in an
    untouched module mapped to no known subproject and the gate answered
    "unconfirmable" — inverted exactly where it mattered most (PRD §3.1).

    IDEMPOTENT: ``f(cfg, f(cfg, xs)) == f(cfg, xs)``. The full-breadth branch
    ignores its input entirely (bar the empty-registry fallback) and the
    scoped branch is the identity, so re-applying it to an already-resolved
    set is a value-preserving no-op. That is what lets the surviving call
    inside ``run_scoped_verification`` stay in place once the boundary has
    already resolved the set.

    WHOSE REGISTRY the full-breadth branch reads depends on the path, and both
    answers are the dispatching side's by construction — which is which, and
    why there is deliberately no third answer, is documented once at
    ``verify_runner.run_merge_verify_on_worktree`` (task 4536).

    The empty-registry fallback is a deliberate SAFE DEGRADE: a project with
    no registered modules returns the passed set rather than ``[]``, so the
    broad gate degrades to the passed (task-scoped) coverage instead of silently
    verifying nothing at the very breadth that exists to verify everything.
    Post-4536 it also serves direct-instantiated configs in tests/evals, which
    never run discovery and whose registry is therefore empty; a zero-module
    SPEC installs ``{}`` deliberately (the documented "discovery ran and found
    no subprojects" value), routing that case to the INV-1 global gate.

    Breadth is asked of :func:`_merge_breadth_is_full` rather than re-read
    from ``config`` here, so this module keeps one breadth predicate (and a
    ``None`` config, which carries no registry to widen to, returns the
    passed set unchanged instead of raising).
    """
    if not _merge_breadth_is_full(config):
        return module_configs
    assert config is not None  # narrowed by _merge_breadth_is_full
    return list(config.module_configs_or_empty.values()) or module_configs


def with_artifact_consumer_modules(
    config: OrchestratorConfig,
    module_configs: list[ModuleConfig],
    existing_files: Sequence[str],
    role: Literal['merge', 'task'],
) -> list[ModuleConfig]:
    """*module_configs* widened by the registered modules whose tests consume a touched behavioural artifact.

    *existing_files* is the on-disk set :func:`derive_verify_plan` plans over,
    so a deleted source path cannot suppress a present artifact's consumers.
    An empty set with ``.py``/``.rs`` source in it stays empty: the
    fallback's configured chain already runs every suite, and widening would
    drop the source file no module owns. A non-empty set is widened even when
    no module owns that source: the added modules join verify.py's case-(b)
    full fan-out, which covers their consumer tests. Merge role returns the
    set unchanged (see :func:`_artifact_consumer_demand`). Idempotent, so a
    boundary may resolve it once
    (``task_verify_dispatch.py::TaskVerifyDispatcher._scope_of`` does, for the
    remote spec) and the executor's own call is then a no-op.
    """
    if not module_configs and _has_source_files(existing_files):
        return []
    registry = list(config.module_configs_or_empty.values())
    demand = _artifact_consumer_demand(existing_files, registry, role)
    present = {mc.prefix for mc in module_configs}
    return [
        *module_configs,
        *(mc for mc in registry if mc.prefix in demand and mc.prefix not in present),
    ]


def with_demanded_modules(
    config: OrchestratorConfig,
    module_configs: list[ModuleConfig],
    existing_files: Sequence[str],
    role: Literal['merge', 'task'],
    screen: TaskScreen,
) -> list[ModuleConfig]:
    """*module_configs* widened by every registered module the verify plan demands: the one home of the task-role module set.

    Two sources demand a module: the consumers of a touched behavioural
    artifact (:func:`with_artifact_consumer_modules`), and the registered
    modules holding runnable ids of *screen*, the attempt's one
    :func:`task_screen` evaluation (``plans/merge-pre-verify-screen-prd.md``
    decision 2, task 7920). The screen side asks the same
    :func:`_task_screen_applies` that :func:`derive_verify_plan` consults, so
    the executor and the planner agree by construction. Merge role and the
    kill switch leave the artifact widening unchanged. Idempotent, so a
    boundary may resolve it once and the executor's own call is then a no-op.
    """
    widened = with_artifact_consumer_modules(config, module_configs, existing_files, role)
    if not _task_screen_applies(existing_files, widened, config, role):
        return widened
    runnable = screen.node_ids_by_module
    present = {mc.prefix for mc in widened}
    return [
        *widened,
        *(
            mc for mc in config.module_configs_or_empty.values()
            if mc.prefix in runnable and mc.prefix not in present
        ),
    ]


def _derive_full_suite_runs(
    mc: ModuleConfig,
    role: Literal['merge', 'task'] = 'merge',
) -> list[PlannedRun]:
    """One ModuleConfig's PlannedRuns under the broad ``merge_verify_breadth='full'``
    gate (λ, task 2589, R1).

    Unlike :func:`_derive_module_runs`, this never file-scopes and never
    consults which files the diff touched — every configured command
    (lint/pyright/pytest) runs FULL_SUITE unconditionally, so a module the
    diff never touched at all is still covered (the "only the touched
    modules are protected" gap the task-role floor deliberately leaves open —
    see :func:`_derive_module_runs`'s docstring; closing it broadly is this
    knob-gated gate's job, not the floor's). A tool with no command
    configured gets an explicit reasoned SKIPPED — the same "no X configured"
    shape :func:`_derive_module_runs` uses — never a fabricated run.
    """
    runs: list[PlannedRun] = []
    for tool_word, attr in (
        ('lint', 'lint_command'),
        ('pyright', 'type_check_command'),
        ('pytest', 'test_command'),
    ):
        cmd_str: str | None = getattr(mc, attr)
        if cmd_str:
            runs.append(PlannedRun(
                mc.prefix, parse_config_command(cmd_str), ScopeKind.FULL_SUITE,
                f'{tool_word}: {role} role, full breadth — registered-module full suite',
            ))
        else:
            runs.append(PlannedRun(
                mc.prefix, None, ScopeKind.SKIPPED, f'{tool_word}: no {attr} configured',
            ))
    return runs


# THE fallback module prefix: the no-module_configs branch here,
# verify._build_fallback_config and the isolated rerun's root fallback all use it.
FALLBACK_PREFIX = '__fallback__'


def _fallback_pytest_targets(files: list[str]) -> list[str]:
    """Directory-mapped pytest targets for the fallback path's conftest case.

    Mirrors ``_build_fallback_config``'s ``has_conftest`` branch (and
    ``_select_subproject_pytest_targets``'s shared shape): each conftest's
    parent directory (a root-level conftest maps to ``'.'``) plus any
    collectable test living outside every such directory, so a test file is
    never silently dropped just because a conftest also touched. Returns the
    bare collectable-test list when there is no conftest at all.
    """
    conftest_files = [f for f in files if classify_file(f, None) is FileKind.CONFTEST]
    collectable_tests = [f for f in files if classify_file(f, None) is FileKind.COLLECTABLE_TEST]
    if not conftest_files:
        return collectable_tests

    conftest_dirs = sorted({
        f.rsplit('/', 1)[0] if '/' in f else '.'
        for f in conftest_files
    })
    if '.' in conftest_dirs:
        outside: list[str] = []
    else:
        outside = [
            t for t in collectable_tests
            if not any(t.startswith(d + '/') for d in conftest_dirs)
        ]
    return conftest_dirs + outside


def _derive_fallback_runs(
    existing_files: list[str],
    config: OrchestratorConfig | None,
    worktree_reader: Callable[[str], str | None],
    *,
    role: Literal['merge', 'task'] = 'task',
    fallback_test_floor: bool = True,
) -> list[PlannedRun]:
    """Derive the fallback (no-module_configs) branch's PlannedRuns.

    Synthesises a single ``'__fallback__'`` module from *existing_files* and
    *config*'s global commands, applying the SAME D1/D2 rules as
    :func:`_derive_module_runs` with ONE reconciliation: CONFTEST/TEST_DATA
    only widen pytest to FULL_SUITE when a real suite is available — here,
    a non-default configured ``config.test_command`` (the module path's
    analogous "real suite" is ``mc.test_command``, always present by
    construction). When *config* carries only the bare ``'pytest'`` default
    (or no *config* at all), there is no real suite to fall back to: a
    TEST_DATA-only diff degrades to an explicit reasoned SKIPPED rather than
    a fabricated run that would rc=5 "no tests ran" (task-1852 golden,
    commit 7c9b316260). CONFTEST always full-suites regardless — a
    directory target is always safe to run, even bare (task-1077 golden,
    commit cb7277926d).

    The fallback test floor (``orchestrator/src/orchestrator/verify_fallback_floor.py::fallback_test_floor_reason``)
    then replaces that pytest decision with ``config.test_command`` run whole
    for *role* (unless *fallback_test_floor* is False); rationale:
    docs/fallback-test-floor.md.

    Fidelity caveat: this derives an IDEALIZED D1/D2 record against the flat
    *existing_files* list and *config*'s global commands — it does NOT model
    the subproject-scoping (task 2344 ``_single_subproject_prefix``) or
    mixed-root+subproject (task 2368 ``_root_plus_single_subproject_prefix``)
    rescoping that ``_build_fallback_config`` itself actually performs. When
    a fallback diff lands entirely or partly inside a real subproject,
    execution runs ``cd <sub> && uv run pytest ...`` (or the mixed
    root+subproject chain via ``_ROOT_OWNING_TEST_COMMAND``), while this
    function still records a single ``'__fallback__'`` FILE_SCOPED/FULL_SUITE
    run against the flat file list — the recorded ``module_prefix`` and
    ``cmd`` targets/cwd will not match what actually ran in that case. The
    D1/D2 scope_kind decision itself (SKIPPED vs FULL_SUITE vs FILE_SCOPED)
    does not depend on subproject rescoping, so ``plan`` remains a reliable
    record of *why* a decision was made, but not always of *where*/*how* it
    ran for a subproject-shaped fallback diff.

    MARKER DESELECTION (task 3494's twin, CLOSED by task 3513) is still not
    wired HERE, and deliberately so — but the gap it left is closed one layer
    down. The bare-default ``collectable_tests`` branch below has the identical
    "the path says collectable, pytest collects zero" failure mode whenever the
    repo root carries an ``addopts = "-m 'not X'"`` and the diff touches only
    X-marked test files, so this function's own raw return value still reads
    FILE_SCOPED for exactly that shape.

    WHY NOT HERE: the "Fidelity caveat" above. This branch fires only when
    there are NO registered module_configs, and the run this function records
    is not necessarily the run that executes — ``_build_fallback_config`` may
    rescope a fallback diff into a subproject (``cd <sub> && uv run pytest
    ...``), which moves pytest's rootdir and therefore which ``addopts`` apply.
    A probe reading the ROOT ``pyproject.toml`` here could widen on a config
    the executed command never sees: an over-fire, the one direction task 3494
    forbids.

    WHERE IT IS CLOSED: :func:`widen_fallback_for_marker_deselection`, called
    from ``verify.run_scoped_verification``'s fallback branch immediately after
    ``_build_fallback_config`` + ``_apply_cargo_scope``. By then the rescoping
    has already happened, so the EXECUTED command's own shape decides and the
    over-fire above is structurally impossible. It rewrites the ``ModuleConfig``
    that is about to run (this branch executes the config, not the plan — see
    the paragraph below), and ``verify._executed_fallback_plan``'s
    ``pytest_reason`` keyword reconciles the record to match, so what a
    consumer of ``VerifyResult.plan`` sees is FULL_SUITE even though this
    function decided FILE_SCOPED.

    This caveat describes THIS function's raw return value only. Its caller
    in :func:`run_scoped_verification` reconciles this gap before attaching
    anything to ``VerifyResult.plan``: it folds ``_build_fallback_config``'s
    already-executed ``ModuleConfig`` back onto this decision via
    :func:`_executed_fallback_plan`, so the record a consumer of
    ``VerifyResult.plan`` actually sees reflects *where*/*how* it ran too —
    see :func:`derive_verify_plan`'s own "Fidelity" docstring paragraph.
    """
    py_files = [f for f in existing_files if f.endswith('.py')]
    if not py_files:
        return [PlannedRun(FALLBACK_PREFIX, None, ScopeKind.SKIPPED, 'no .py files touched')]

    lint_command = config.lint_command if config is not None else 'ruff check'
    type_check_command = config.type_check_command if config is not None else 'pyright'
    test_command = config.test_command if config is not None else 'pytest'

    # Guard: content is only consulted by classify_file's STRUCTURAL check, so
    # skip the I/O entirely when there is no type-check command to widen.
    need_structural = bool(type_check_command)
    kinds: dict[str, FileKind] = {
        f: classify_file(f, worktree_reader(f) if need_structural else None)
        for f in py_files
    }
    structural_trigger = next((f for f, k in kinds.items() if k is FileKind.STRUCTURAL), None)

    runs: list[PlannedRun] = []

    # -- lint: always FILE_SCOPED, mirrors the module path (no widening rule
    # for lint — ruff has no cross-file invariant to protect). --
    if lint_command:
        lint_cmd = strip_cwd(scope_to(parse_config_command(lint_command), py_files))
        runs.append(PlannedRun(
            FALLBACK_PREFIX, lint_cmd, ScopeKind.FILE_SCOPED,
            'lint: file-scoped to touched file(s)',
            scoped_targets=tuple(py_files),
        ))
    else:
        runs.append(PlannedRun(
            FALLBACK_PREFIX, None, ScopeKind.SKIPPED, 'lint: no lint_command configured',
        ))

    # -- pyright: FULL_SUITE (unscoped) when a STRUCTURAL file is present
    # (D2) — the gap _build_fallback_config never closed — else FILE_SCOPED.
    if type_check_command:
        if structural_trigger is not None:
            type_cmd = parse_config_command(type_check_command)
            runs.append(PlannedRun(
                FALLBACK_PREFIX, type_cmd, ScopeKind.FULL_SUITE,
                f'pyright: structural file {structural_trigger} requires unscoped type check',
            ))
        else:
            type_cmd = strip_cwd(scope_to(parse_config_command(type_check_command), py_files))
            runs.append(PlannedRun(
                FALLBACK_PREFIX, type_cmd, ScopeKind.FILE_SCOPED,
                'pyright: file-scoped to touched file(s)',
                scoped_targets=tuple(py_files),
            ))
    else:
        runs.append(PlannedRun(
            FALLBACK_PREFIX, None, ScopeKind.SKIPPED, 'pyright: no type_check_command configured',
        ))

    pytest_run = _fallback_pytest_decision(kinds, test_command)
    if fallback_test_floor:
        floor = fallback_test_floor_reason(
            existing_files, test_command, role, derived_target=pytest_run.cmd is not None,
        )
        if floor is not None:
            pytest_run = PlannedRun(
                FALLBACK_PREFIX, parse_config_command(test_command), ScopeKind.FULL_SUITE, floor,
            )
    runs.append(pytest_run)

    return runs


def _fallback_pytest_decision(kinds: dict[str, FileKind], test_command: str) -> PlannedRun:
    """The fallback's diff-derived pytest run: D1 (CONFTEST/TEST_DATA -> FULL_SUITE)
    reconciled against whether a real suite exists to run full."""
    conftest_trigger = next((f for f, k in kinds.items() if k is FileKind.CONFTEST), None)
    test_data_trigger = next((f for f, k in kinds.items() if k is FileKind.TEST_DATA), None)
    collectable_tests = [f for f, k in kinds.items() if k is FileKind.COLLECTABLE_TEST]
    has_real_suite = has_configured_suite(test_command)

    if conftest_trigger is not None or test_data_trigger is not None:
        if has_real_suite:
            trigger = conftest_trigger if conftest_trigger is not None else test_data_trigger
            kind_word = 'conftest touched' if conftest_trigger is not None else 'test-data module touched'
            return PlannedRun(
                FALLBACK_PREFIX, parse_config_command(test_command), ScopeKind.FULL_SUITE,
                f'pytest: {kind_word} ({trigger}) — full suite required',
            )
        if conftest_trigger is not None:
            # No real suite, but a conftest's directory target is always
            # safe to run — never skip it (task-1077 golden cb7277926d).
            targets = _fallback_pytest_targets(list(kinds))
            return PlannedRun(
                FALLBACK_PREFIX, scope_to(parse_config_command('pytest'), targets),
                ScopeKind.FULL_SUITE,
                f'pytest: conftest touched ({conftest_trigger}) — full suite required '
                '(directory-scoped, no configured suite)',
            )
        # Bare-fallback data-module (task-1852 7c9b316260): no real suite
        # to run and no conftest to anchor a directory target — an
        # explicit reasoned SKIPPED, never a silent drop.
        return PlannedRun(
            FALLBACK_PREFIX, None, ScopeKind.SKIPPED,
            f'pytest: test-data module touched ({test_data_trigger}) — no real suite '
            'configured (bare pytest default); skipping rather than risking rc=5 '
            '"no tests ran" (task 1852)',
        )
    if collectable_tests:
        if has_real_suite:
            # Fidelity fix (task γ review, correctness finding): mirrors
            # _build_fallback_config's `config.test_command != 'pytest'`
            # branch, which returns the configured suite VERBATIM (unscoped)
            # whenever ANY trigger is present — collectable tests alone
            # included, not just conftest/test-data. Recording FILE_SCOPED
            # here (as the branch below does for the bare-default case)
            # would misrepresent what actually executes: a real configured
            # suite is never file-scoped by _build_fallback_config, only
            # ever run verbatim or skipped entirely.
            return PlannedRun(
                FALLBACK_PREFIX, parse_config_command(test_command), ScopeKind.FULL_SUITE,
                'pytest: configured suite runs verbatim for touched test file(s) '
                '(non-default test_command is never file-scoped)',
            )
        return PlannedRun(
            FALLBACK_PREFIX,
            scope_to(parse_config_command(test_command or 'pytest'), collectable_tests),
            ScopeKind.FILE_SCOPED,
            'pytest: file-scoped to touched test file(s)',
            scoped_targets=tuple(collectable_tests),
        )
    return PlannedRun(
        FALLBACK_PREFIX, None, ScopeKind.SKIPPED,
        'pytest: no collectable test files touched — nothing to run',
    )


# Extensions considered "real source" for the TRIVIAL / needs_pipeline_guard_check
# short-circuit below. NOT the same concept as FileKind.INERT: classify_file treats a .rs path as INERT too
# (cargo/.rs scoping is a separate concern left to run_scoped_verification's
# execute step — see FileKind's docstring), but .rs is still real source for
# the purposes of "is this diff trivially a no-op".
_SOURCE_EXTENSIONS = ('.py', '.rs')


def _has_source_files(files: Sequence[str]) -> bool:
    """Return True when *files* contains at least one ``.py`` or ``.rs`` path."""
    return any(f.endswith(_SOURCE_EXTENSIONS) for f in files)


def _touched_py_under(prefix: str, files: Sequence[str]) -> list[str]:
    """The ``.py`` paths in *files* under module *prefix* — what :func:`_derive_module_runs` scopes."""
    return [f for f in files if f.startswith(prefix + '/') and f.endswith('.py')]


def _source_owned_by_no_module(
    files: Sequence[str],
    module_configs: Sequence[ModuleConfig],
) -> bool:
    """True when *files* carry ``.py``/``.rs`` source yet no module in *module_configs* scopes any of it.

    Every module then plans only its 'no files under prefix' SKIPPED run, so
    ``verify.py::_run_scoped_verification_body`` takes its case-(b)
    per-subproject full fan-out. Behavioural-artifact consumer demand must
    never pre-empt that fan-out with a narrower consumer-only run, or adding
    an artifact to such a diff would shrink coverage (monotonicity, see
    :func:`_derive_module_runs`).
    """
    return _has_source_files(files) and not any(
        _touched_py_under(mc.prefix, files) for mc in module_configs
    )


def _artifact_consumer_demand(
    existing_files: Sequence[str],
    module_configs: Sequence[ModuleConfig],
    role: Literal['merge', 'task'],
) -> dict[str, ConsumerDemand]:
    """Per module, the behavioural-artifact consumers a verify at *role* must run.

    ``{}`` at role='merge', whose gate already catches an artifact-only diff
    (INV-1, ``merge_verify_breadth``, ``git.merge_config_only_full_gate_globs``),
    so merge-role plans stay unchanged (task 5296). Only a module with a
    ``test_command`` can own demand.
    """
    if role == 'merge':
        return {}
    return consumer_demand(
        existing_files,
        [mc.prefix for mc in module_configs if mc.test_command],
        BEHAVIOURAL_ARTIFACTS,
    )


def is_trivial_diff(
    existing_files: Sequence[str],
    module_configs: Sequence[ModuleConfig],
    role: Literal['merge', 'task'],
) -> bool:
    """The one TRIVIAL predicate, which derive_verify_plan and both verify.py sites consult."""
    return not _has_source_files(existing_files) and not _artifact_consumer_demand(
        existing_files, module_configs, role,
    )


_CONSUMER_ONLY_SKIP_REASON = 'no touched .py file under prefix — behavioural-artifact consumer tests only'


def _with_consumer_tests(
    runs: list[PlannedRun],
    mc: ModuleConfig,
    demand: ConsumerDemand | None,
    worktree_reader: Callable[[str], str | None],
) -> list[PlannedRun]:
    """*mc*'s *runs* with *demand*'s consumer tests merged into its one pytest slot."""
    if demand is None or not mc.test_command:
        return runs
    test_command = mc.test_command
    return _merge_into_pytest_slot(
        runs, mc, _CONSUMER_ONLY_SKIP_REASON,
        lambda prior: _consumer_pytest_run(mc.prefix, test_command, demand, prior, worktree_reader),
    )


def _merge_into_pytest_slot(
    runs: list[PlannedRun],
    mc: ModuleConfig,
    skip_reason: str,
    slot_run: Callable[[PlannedRun | None], PlannedRun],
) -> list[PlannedRun]:
    """*mc*'s *runs* with extra tests merged into its one pytest slot by *slot_run*.

    *slot_run* builds the slot's run from the prior FILE_SCOPED pytest run,
    or from None when there is none to extend. A FULL_SUITE pytest run
    already covers the extra tests and is kept. A module whose diff touched
    no file under its prefix runs only ``slot_run(None)``, lint and pyright
    SKIPPED with *skip_reason*.
    """
    if len(runs) == 1 and planned_run_leg(runs[0]) is None:
        return [
            PlannedRun(mc.prefix, None, ScopeKind.SKIPPED, f'lint: {skip_reason}'),
            PlannedRun(mc.prefix, None, ScopeKind.SKIPPED, f'pyright: {skip_reason}'),
            slot_run(None),
        ]
    return [
        slot_run(run if run.scope_kind is ScopeKind.FILE_SCOPED else None)
        if planned_run_leg(run) is Leg.TEST and run.scope_kind is not ScopeKind.FULL_SUITE
        else run
        for run in runs
    ]


def _slot_targets(prior: PlannedRun | None, extra: Sequence[str]) -> tuple[str, ...]:
    """*prior*'s targets plus *extra*, leaving out an id whose file *prior* already targets whole."""
    prior_targets = prior.scoped_targets if prior else ()
    return tuple(dict.fromkeys((
        *prior_targets,
        *(target for target in extra if _node_id_path(target) not in prior_targets),
    )))


def _file_scoped_slot_run(
    prefix: str,
    test_command: str,
    prior: PlannedRun | None,
    targets: tuple[str, ...],
    extra: str,
) -> PlannedRun:
    """The FILE_SCOPED pytest run of *targets*, its reason *prior*'s plus *extra*, which names the added tests."""
    return PlannedRun(
        prefix,
        scope_prefix_to_keyword(test_command, 'pytest', list(targets)),
        ScopeKind.FILE_SCOPED,
        f'{prior.reason}; plus {extra}' if prior else f'pytest: {extra}',
        scoped_targets=targets,
    )


def _consumer_pytest_run(
    prefix: str,
    test_command: str,
    demand: ConsumerDemand,
    prior: PlannedRun | None,
    worktree_reader: Callable[[str], str | None],
) -> PlannedRun:
    """The pytest run covering *demand*, extending the *prior* FILE_SCOPED run's targets.

    Widens to the owning-module full suite when *demand* asks for it, or when
    the module's own ``-m`` would deselect every target (arm 4a's remedy).
    """
    artifacts = ', '.join(demand.artifacts)
    if demand.full_suite:
        return PlannedRun(
            prefix, parse_config_command(test_command), ScopeKind.FULL_SUITE,
            f'pytest: behavioural artifact(s) {artifacts} touched — {prefix} full suite consumes them',
        )
    targets = _slot_targets(prior, demand.test_files)
    deselecting = deselecting_expression_for_command(test_command, targets, worktree_reader)
    if deselecting is not None:
        return PlannedRun(
            prefix, parse_config_command(test_command), ScopeKind.FULL_SUITE,
            f'pytest: selection {", ".join(targets)} for behavioural artifact(s) {artifacts} is '
            f"ALL deselected by the module's -m {deselecting!r} — owning-module full suite instead "
            'of a zero-collecting file-scoped run (rc=5); those file(s) stay deselected in this '
            'run too and are NOT executed by it',
        )
    return _file_scoped_slot_run(
        prefix, test_command, prior, targets, f'consumer test(s) of behavioural artifact(s) {artifacts}',
    )


def _task_screen_applies(
    existing_files: Sequence[str],
    module_configs: Sequence[ModuleConfig],
    config: OrchestratorConfig | None,
    role: Literal['merge', 'task'],
) -> bool:
    """True when a *role* verify of *existing_files* over *module_configs* runs the merge screen.

    Never at merge role or under the kill switch (``merge_screen.manifest``
    None), and never when the diff's source is owned by no passed module:
    screen-only runs would then pre-empt verify.py's case-(b) full fan-out
    (:func:`_source_owned_by_no_module`).
    """
    return (
        role == 'task'
        and config is not None
        and config.merge_screen.manifest is not None
        and not _source_owned_by_no_module(existing_files, module_configs)
    )


@dataclass(frozen=True)
class _ModuleScreen:
    node_ids_by_check: Mapping[str, tuple[str, ...]]
    notes: tuple[ScreenNote, ...]


def task_screen(
    config: OrchestratorConfig | None,
    module_configs: list[ModuleConfig],
    existing_files: Sequence[str],
    role: Literal['merge', 'task'],
    worktree_reader: Callable[[str], str | None],
) -> TaskScreen:
    """The merge screen of a *role* verify of *existing_files* over *module_configs*, evaluated against *config*'s module registry.

    Empty, and reading nothing, unless :func:`_task_screen_applies` to the
    module set :func:`with_demanded_modules` grows *module_configs* into, so
    an executor pays nothing, and warns nothing, for a verify the screen does
    not apply to. Every manifest check is evaluated against its registered
    module, whatever module set the verify ends up with, so each note carries
    the check's real cause. Every drop is detected here, at planning time:
    task-role verify records no junit ids, so a runtime error could not be
    mapped back to its check. Each path is read at most once per call, and
    one WARNING names the noted checks and their causes, because decision 8
    of ``plans/merge-pre-verify-screen-prd.md`` fails open loudly.
    """
    if config is None or not _task_screen_applies(
        existing_files, with_artifact_consumer_modules(config, module_configs, existing_files, role), config, role,
    ):
        return NO_SCREEN
    assert config.merge_screen.manifest is not None  # narrowed by _task_screen_applies
    read = functools.cache(worktree_reader)
    manifest_path = config.merge_screen.manifest
    registry = {mc.prefix: mc for mc in config.module_configs_or_empty.values()}
    manifest = parse_screen_manifest_text(read(manifest_path), registry.keys(), source=manifest_path)
    checks_by_module: dict[str, list[ManifestCheck]] = {}
    for check in manifest.checks:
        checks_by_module.setdefault(check.module, []).append(check)
    selections = [_module_screen(registry[module], checks, read) for module, checks in checks_by_module.items()]
    runnable = {check: ids for selection in selections for check, ids in selection.node_ids_by_check.items()}
    checks = tuple(ScreenCheck(check.id, check.module, runnable.get(check.id, ())) for check in manifest.checks)
    notes = _in_check_order(checks, [
        *(ScreenNote(error.check, error.message) for error in manifest.errors),
        *(note for selection in selections for note in selection.notes),
    ])
    _warn_screen_notes(notes)
    return TaskScreen(checks=checks, notes=notes)


def _in_check_order(checks: Sequence[ScreenCheck], notes: Sequence[ScreenNote]) -> tuple[ScreenNote, ...]:
    """*notes* in manifest order; a note for no parsed check (an entry or document fault) leads."""
    order = {check.id: index for index, check in enumerate(checks)}
    return tuple(sorted(notes, key=lambda note: order.get(note.check, -1)))


def _warn_screen_notes(notes: Sequence[ScreenNote]) -> None:
    if notes:
        logger.warning(
            'merge screen: %d check note(s) at task role, those ids do not run (fail open): %s',
            len(notes), '; '.join(f'{note.check}: {note.message}' for note in notes),
        )


def _module_screen(
    mc: ModuleConfig,
    checks: Sequence[ManifestCheck],
    worktree_reader: Callable[[str], str | None],
) -> _ModuleScreen:
    """*checks*' ids that *mc*'s one pytest slot can run: scopable, collectable, and not all deselected.

    Deselection is judged check by check, so a check whose own files the
    module's ``-m`` deselects is noted while a sibling check still runs.
    """
    if not _scopes_to_node_ids(mc.test_command, [node for check in checks for node in check.node_ids]):
        return _ModuleScreen({}, tuple(
            ScreenNote(
                check.id,
                f'{", ".join(check.node_ids)}: module {mc.prefix} test_command {mc.test_command!r} '
                'cannot be scoped to node ids',
            )
            for check in checks
        ))
    assert mc.test_command is not None  # narrowed by _scopes_to_node_ids
    cwd_rel = parse_config_command(mc.test_command).cwd_rel
    notes: list[ScreenNote] = []
    runnable: dict[str, tuple[str, ...]] = {}
    for check in checks:
        kept: list[str] = []
        for node in (_root_relative(cwd_rel, node) for node in check.node_ids):
            cause = _node_id_uncollectable_cause(node, worktree_reader)
            if cause is None:
                kept.append(node)
            else:
                notes.append(ScreenNote(check.id, cause))
        if not kept:
            continue
        deselecting = _deselecting_expression_for_ids(mc.test_command, kept, worktree_reader)
        if deselecting is None:
            runnable[check.id] = tuple(kept)
        else:
            notes.append(ScreenNote(check.id, f'{", ".join(kept)}: all deselected by -m {deselecting!r}'))
    return _ModuleScreen(runnable, tuple(notes))


def _deselecting_expression_for_ids(
    test_command: str,
    node_ids: Sequence[str],
    worktree_reader: Callable[[str], str | None],
) -> str | None:
    """*test_command*'s ``-m`` expression when it deselects every file *node_ids* name, else None.

    The probe of :func:`deselecting_expression_for_command`, cached by the
    content it reads, so an unchanged check is probed once across
    evaluations. The probe stops at the first file it cannot prove
    deselected, so trying the smallest first changes only what it costs.
    """
    config_path = _governing_pyproject(parse_config_command(test_command), worktree_reader)
    if config_path is None:
        return None
    files = sorted(
        dict.fromkeys(_node_id_path(node) for node in node_ids),
        key=lambda path: len(worktree_reader(path) or ''),
    )
    return _deselecting_expression_of_snapshot(
        test_command, worktree_reader(config_path), tuple((path, worktree_reader(path)) for path in files),
    )


@functools.lru_cache(maxsize=32)
def _deselecting_expression_of_snapshot(
    test_command: str,
    pyproject_text: str | None,
    files: tuple[tuple[str, str | None], ...],
) -> str | None:
    return deselecting_expression_for_targets(
        [path for path, _ in files], pyproject_text, test_command, dict(files).get,
    )


def _scopes_to_node_ids(test_command: str | None, node_ids: list[str]) -> bool:
    if not test_command:
        return False
    scoped = scope_prefix_to_keyword(test_command, 'pytest', node_ids)
    return scoped.raw is None and scoped.tool is ToolKind.PYTEST


def _node_id_path(node_id: str) -> str:
    return node_id.partition('::')[0]


def _node_id_uncollectable_cause(node_id: str, worktree_reader: Callable[[str], str | None]) -> str | None:
    """Why pytest could not collect *node_id* from the tree, else None.

    The names after the path, with any ``[...]`` parameter suffix stripped,
    are looked up in the file's bindings (:class:`_Bindings`). A file id
    needs only to exist.
    """
    path, *names = node_id.partition('[')[0].split('::')
    content = worktree_reader(path)
    if content is None:
        return f'{node_id}: {path} is not in the tree'
    if not names:
        return None
    bindings = _bindings_of(content)
    if bindings is None:
        return f'{node_id}: {path} does not parse'
    unbound = bindings.first_unbound(names)
    return None if unbound is None else f'{node_id}: {unbound} is not defined in {path}'


@dataclass(frozen=True)
class _Bindings:
    """The name paths a test file's source binds, and which of them it cannot list the members of.

    A name bound by import or assignment, and a class with bases or a
    metaclass, may carry members the source does not show, so its path is
    *open*: any name below it may be collectable. A star import opens ``()``,
    the whole module. A screen probe fails open, so it keeps such an id
    rather than drop one the merge screen would run.
    """

    paths: frozenset[tuple[str, ...]]
    open: frozenset[tuple[str, ...]]

    def first_unbound(self, names: Sequence[str]) -> str | None:
        """The first of *names*, a test's name path, that the source shows is not bound, else None."""
        for depth, name in enumerate(names, start=1):
            if tuple(names[:depth - 1]) in self.open:
                return None
            if tuple(names[:depth]) not in self.paths:
                return name
        return None


@functools.lru_cache(maxsize=16)
def _bindings_of(content: str) -> _Bindings | None:
    """*content*'s :class:`_Bindings`, else None when it does not parse.

    Cached by content, so a screen file is parsed once across evaluations
    while it is unchanged.
    """
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return None
    bound = list(_bound_paths(tree, ()))
    return _Bindings(
        paths=frozenset(path for path, _ in bound),
        open=frozenset(path for path, is_open in bound if is_open),
    )


def _bound_paths(scope: ast.AST, outer: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], bool]]:
    """Each name path *scope* binds where pytest looks for tests, and whether its members are open.

    The statements are those pytest_markers.py::_module_scope_statements
    yields: through ``if``/``try``/``with``/``for``, never into a function.
    """
    for stmt in _module_scope_statements(scope):
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            yield (*outer, stmt.name), False
        elif isinstance(stmt, ast.ClassDef):
            path = (*outer, stmt.name)
            yield path, bool(stmt.bases or stmt.keywords)
            yield from _bound_paths(stmt, path)
        else:
            for name in _bound_names(stmt):
                yield (outer if name == '*' else (*outer, name)), True


def _bound_names(stmt: ast.stmt) -> Iterator[str]:
    """The names a non-definition *stmt* binds in its own scope, ``'*'`` for a star import."""
    if isinstance(stmt, ast.Import | ast.ImportFrom):
        yield from (alias.asname or alias.name.split('.')[0] for alias in stmt.names)
    elif isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            yield from _target_names(target)
    elif isinstance(stmt, ast.AnnAssign | ast.AugAssign | ast.For | ast.AsyncFor):
        yield from _target_names(stmt.target)
    elif isinstance(stmt, ast.With | ast.AsyncWith):
        for item in stmt.items:
            if item.optional_vars is not None:
                yield from _target_names(item.optional_vars)


def _target_names(target: ast.expr) -> Iterator[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)
    elif isinstance(target, ast.Tuple | ast.List):
        for element in target.elts:
            yield from _target_names(element)


def _root_relative(cwd_rel: str | None, node_id: str) -> str:
    return node_id if not cwd_rel or cwd_rel == '.' else f'{cwd_rel}/{node_id}'


_SCREEN_ONLY_SKIP_REASON = 'merge screen only — no touched .py file under prefix'


def _with_screen_tests(
    runs: list[PlannedRun],
    mc: ModuleConfig,
    node_ids: tuple[str, ...],
    check_ids: tuple[str, ...],
) -> list[PlannedRun]:
    """*mc*'s *runs* with the merge screen's *node_ids* merged into its one pytest slot."""
    if not node_ids or not mc.test_command:
        return runs
    test_command = mc.test_command
    checks = f'merge screen check(s) {", ".join(check_ids)}'
    return _merge_into_pytest_slot(
        runs, mc, _SCREEN_ONLY_SKIP_REASON,
        lambda prior: _file_scoped_slot_run(mc.prefix, test_command, prior, _slot_targets(prior, node_ids), checks),
    )


_TRIVIAL_REASON = 'No source files changed — verify trivially passes'


def derive_verify_plan(
    existing_files: list[str],
    module_configs: list[ModuleConfig],
    config: OrchestratorConfig | None,
    worktree_reader: Callable[[str], str | None],
    role: Literal['merge', 'task'] = 'task',
    *,
    list_pkg_tests: Callable[[str], list[str]] | None = None,
    fallback_test_floor: bool = True,
    screen: TaskScreen | None = None,
) -> VerifyPlan:
    """Derive the declarative VerifyPlan for one verify attempt (PRD task γ).

    Unifies the twice-fixed scope decision (``scope_module_config`` +
    ``_build_fallback_config``) behind one pure decision layer: file
    classification happens EXACTLY ONCE per file via :func:`classify_file`,
    so D1 (CONFTEST/TEST_DATA -> full-suite pytest) and D2 (STRUCTURAL ->
    unscoped pyright) are each expressed a single time instead of being
    reimplemented per call site.

    TRIVIAL short-circuit (:func:`is_trivial_diff`): when *existing_files* is
    prose-only — no ``.py``/``.rs`` file and, at role='task', no behavioural
    artifact whose consumer tests a passed module owns — every
    module-path/fallback branch below would no-op anyway —
    this unifies the two near-identical "no source files" checks
    ``run_scoped_verification`` currently duplicates once per branch
    (module-config and fallback) into the ONE check here, ahead of both.
    The plan then carries a single ``TRIVIAL`` :class:`PlannedRun` plus
    ``needs_pipeline_guard_check`` — set when *role* is ``'merge'`` —
    recording that the CALLER must still run the impure
    ``_verify_pipeline_guard_requires_full_gate`` subprocess check (e.g. a
    diff touching ``verify.sh`` itself shifts plan-line counts — the
    drift-ambush class) before trusting this trivial verdict.
    ``derive_verify_plan`` never executes that guard itself, staying pure.

    Module-config branch (*module_configs* non-empty): each ModuleConfig is
    scoped independently via :func:`_derive_module_runs`, and at role='task'
    the consumer tests of a touched behavioural artifact join its pytest slot
    (:func:`_with_consumer_tests`) — except when the diff's source is owned by
    no passed module (:func:`_source_owned_by_no_module`), which keeps every
    module at its 'no files under prefix' run for the caller's full fan-out. *list_pkg_tests*
    (same contract as :func:`reverse_dependent_test_targets`' seam: a module
    prefix to the worktree-root-relative ``.py`` files under its tests tree,
    collectable or not) is how the task-role floor enumerates a module's
    whole-tree guard family; without it that floor stays the owning-module
    full suite.

    Fallback branch (*module_configs* empty): a single synthetic
    ``'__fallback__'`` module is derived from *config*'s global commands via
    :func:`_derive_fallback_runs`. Its pytest run carries the fallback test
    floor, as an intent record no production caller acts on:
    ``orchestrator/src/orchestrator/task_verify_dispatch.py::TaskVerifyDispatcher._scope_of``
    reads only :func:`executed_module_prefixes`, and
    ``scripts/hook_module_checks.py::touched_modules`` reads only which
    lint/type legs execute; the floor changes neither. A caller
    that reconciles this decision against an executed fallback config must
    pass *fallback_test_floor* False, as
    ``orchestrator/src/orchestrator/verify.py::_safe_derive_executed_fallback_plan``
    does: the execution layer can floor differently (the task-2368 mixed
    root+subproject shape), so the executed record takes its floor from that
    layer alone.

    Fidelity: this plan is no longer just a decision record on either branch
    (task κ, verify-scope-inversion-prd.md) — by the time it reaches
    ``VerifyResult.plan``, both faithfully record what ran. For the
    module-config branch, the caller (:func:`run_scoped_verification`)
    derives this plan once and EXECUTES it directly (see
    :func:`_executed_module_configs_from_plan`). For the fallback branch
    (*module_configs* empty), THIS function's raw return value is still just
    an idealized D1/D2 decision record against the flat *existing_files*
    list — it does NOT model the subproject / mixed-root+subproject
    rescoping that ``_build_fallback_config`` applies (see
    :func:`_derive_fallback_runs`'s "Fidelity caveat" docstring paragraph for
    exactly what it omits) — but the caller folds
    ``_build_fallback_config``'s already-executed ``ModuleConfig`` back onto
    this plan via :func:`_executed_fallback_plan` before attaching it to
    ``VerifyResult.plan``, so the ATTACHED record reflects the actual
    subproject/rescoped command that ran, not the idealized flat
    ``'__fallback__'`` decision alone. A caller consuming THIS function's
    fallback-branch return value directly, bypassing that reconciliation,
    still gets only the decision, not the execution trace.

    Task-role merge screen (``plans/merge-pre-verify-screen-prd.md``
    decisions 2 and 8, task 7920): when :func:`_task_screen_applies`, the
    runnable ids of *screen* join each passed manifest module's ONE pytest
    slot, never a second pytest run on the prefix, because
    ``verify.py::_executed_module_configs_from_plan`` keeps one command per
    leg. *screen* is the caller's one :func:`task_screen` evaluation for this
    attempt; None evaluates it here. A diff that would otherwise be TRIVIAL
    still runs them. A check that cannot run is a :class:`ScreenNote` on the
    plan, never a failing run, and so is a runnable check whose module
    *module_configs* lacks. When the predicate is False the plan carries no
    screen, whatever *screen* was passed.
    """
    present = {mc.prefix for mc in module_configs}
    if not (module_configs and _task_screen_applies(existing_files, module_configs, config, role)):
        screen = NO_SCREEN
    elif screen is None:
        screen = task_screen(config, module_configs, existing_files, role, worktree_reader)
    unplanned = tuple(
        ScreenNote(check.id, f"{', '.join(check.node_ids)}: module {check.module} is not in this verify's module set")
        for check in screen.checks
        if check.node_ids and check.module not in present
    )
    _warn_screen_notes(unplanned)
    screen_notes = _in_check_order(screen.checks, [*screen.notes, *unplanned])
    screen_ids = {prefix: ids for prefix, ids in screen.node_ids_by_module.items() if prefix in present}
    if is_trivial_diff(existing_files, module_configs, role) and not screen_ids:
        return VerifyPlan(
            runs=(PlannedRun('', None, ScopeKind.TRIVIAL, _TRIVIAL_REASON),),
            needs_pipeline_guard_check=(role == 'merge'),
            screen_notes=screen_notes,
        )
    if module_configs:
        runs: list[PlannedRun] = []
        merge_full = role == 'merge' and _merge_breadth_is_full(config)
        demand = (
            {} if _source_owned_by_no_module(existing_files, module_configs)
            else _artifact_consumer_demand(existing_files, module_configs, role)
        )
        for mc in module_configs:
            if merge_full:
                runs.extend(_derive_full_suite_runs(mc, role))
            else:
                runs.extend(_with_screen_tests(
                    _with_consumer_tests(
                        _derive_module_runs(
                            mc, existing_files, worktree_reader, role=role,
                            list_pkg_tests=list_pkg_tests,
                        ),
                        mc, demand.get(mc.prefix), worktree_reader,
                    ),
                    mc,
                    screen_ids.get(mc.prefix, ()),
                    screen.check_ids_of(mc.prefix),
                ))
        return VerifyPlan(runs=tuple(runs), screen_notes=screen_notes)
    return VerifyPlan(runs=tuple(_derive_fallback_runs(
        existing_files, config, worktree_reader, role=role,
        fallback_test_floor=fallback_test_floor,
    )))


def executed_module_prefixes(plan: VerifyPlan) -> frozenset[str]:
    """The module prefixes *plan* executes: none for a TRIVIAL plan, and never a
    module whose only run is the cmd-None 'no files under prefix' SKIPPED.

    This is the which-modules-execute rule: ``run_scoped_verification``'s executor
    (``verify.py::_executed_module_configs_from_plan``) and the task-verify
    dispatcher's eligibility both call it.
    """
    if len(plan.runs) == 1 and plan.runs[0].scope_kind is ScopeKind.TRIVIAL:
        return frozenset()
    runs_by_prefix: dict[str, list[PlannedRun]] = {}
    for run in plan.runs:
        runs_by_prefix.setdefault(run.module_prefix, []).append(run)
    return frozenset(
        prefix for prefix, runs in runs_by_prefix.items()
        if not (len(runs) == 1 and runs[0].cmd is None and runs[0].scope_kind is ScopeKind.SKIPPED)
    )


# The tool prefix this module writes onto every per-tool run's reason; the only
# record of a run's leg, since PlannedRun carries no leg field.
_LEG_BY_REASON_PREFIX: tuple[tuple[str, Leg], ...] = (
    ('lint:', Leg.LINT),
    ('pyright:', Leg.TYPE),
    ('pytest:', Leg.TEST),
)


def _leg_of_reason(reason: str) -> Leg | None:
    for prefix, leg in _LEG_BY_REASON_PREFIX:
        if reason.startswith(prefix):
            return leg
    return None


def planned_run_leg(run: PlannedRun) -> Leg | None:
    """The check *run* plans, from its reason prefix; None for a run keyed to no
    check, such as the fallback's single 'no .py files touched' SKIPPED run."""
    return _leg_of_reason(run.reason)


def _is_sentinel_prefix(module_prefix: str) -> bool:
    return module_prefix in (FALLBACK_PREFIX, '')


def module_of(run: PlannedRun) -> str | None:
    """The registered module *run* belongs to; None for the fallback and TRIVIAL sentinels."""
    if _is_sentinel_prefix(run.module_prefix):
        return None
    return run.module_prefix


def full_suite_type_check_modules(plan: Mapping[str, Any] | None) -> frozenset[str]:
    """The registered modules whose pyright *plan* ran unscoped, read from
    :meth:`VerifyPlan.to_dict`'s shape (``VerifyResult.plan``)."""
    if plan is None:
        return frozenset()
    return frozenset(
        run['module_prefix'] for run in plan['runs']
        if run['scope_kind'] == ScopeKind.FULL_SUITE
        and run['cmd'] is not None
        and _leg_of_reason(run['reason']) is Leg.TYPE
        and not _is_sentinel_prefix(run['module_prefix'])
    )


# ---------------------------------------------------------------------------
# Reverse-dependency test widening (task 2607)
# ---------------------------------------------------------------------------
#
# Closes a merge-verify blind spot distinct from D1/D2 above: scoped verify
# resolves module_configs from the TASK's own touched modules only, so an
# orchestrator-only diff never considers escalation's ModuleConfig at all —
# even though escalation/tests/test_server.py white-box-imports
# orchestrator.merge_lane.worker and can be broken by an orchestrator-source
# change. This recurred 3x as a RED-main fix-forward (1736->1761,
# 2173->2038, 2435->2604) before being structurally closed here. Mirrors the
# hooks/project-checks reverse-dependency precedent (task 2551,
# DEP_PACKAGES=(shared escalation) -> pyright in consumers), adapted to
# pytest and import-scoped to the specific coupled test files rather than a
# consumer's whole suite (bounding merge-path flake/cost surface).

#: Minimal, hardcoded map of depended-upon package -> dependent packages whose
#: tests are known to import it. A module constant (not operator-configurable)
#: because the coupling is a structural fact of the codebase, mirroring
#: hooks/project-checks' hardcoded DEP_PACKAGES. Extensible by one entry if
#: another cross-package break class recurs.
_REVERSE_TEST_DEPENDENTS: dict[str, frozenset[str]] = {
    'orchestrator': frozenset({'escalation'}),
}


def _package_import_name(prefix: str) -> str:
    """Map a package directory prefix to its Python import name (``'-' -> '_'``)."""
    return prefix.replace('-', '_')


def _imports_any(content: str | None, import_names: list[str]) -> bool:
    """Return True when *content* has a top-level ``from``/``import`` of any of *import_names*.

    The regex is anchored per-line (``re.MULTILINE``) but tolerates leading
    whitespace, so a guarded/indented import — e.g. escalation/tests/
    test_server.py's ``    try:\\n        from orchestrator.merge_lane.worker
    import ...`` — still matches. *content* of ``None`` (unreadable/missing
    file) never matches, same as ``classify_file``'s STRUCTURAL detection
    treats missing content as "simply not detected" rather than an error.
    """
    if content is None:
        return False
    return any(
        re.search(rf'(?m)^\s*(from|import)\s+{re.escape(name)}\b', content)
        for name in import_names
    )


def reverse_dependent_test_targets(
    existing_files: list[str],
    reverse_dep_map: dict[str, frozenset[str]],
    list_pkg_tests: Callable[[str], list[str]],
    read_content: Callable[[str], str | None],
) -> list[tuple[str, list[str]]]:
    """Which dependent packages' test files are coupled to *existing_files*' SOURCE changes.

    Pure decision layer (task 2607): detects which depended-upon packages in
    *reverse_dep_map* had a SOURCE file touched — a strict gate, a path
    starting with ``'<pkg>/src/'`` AND ending in ``.py``, so a non-.py file
    under ``<pkg>/src/`` (e.g. a stray data file) never triggers, and a path
    under ``<pkg>/tests/`` or a bare ``<pkg>/orchestrator.yaml`` never does
    either (only ``<pkg>/src/`` can defeat the ``/src/`` prefix check at
    all). Only a real SOURCE change can break a dependent's import/attribute
    contract; changes to the depended-upon package's own tests/config cannot.

    For each triggered package, collects its dependents into a per-dependent
    SET of triggering import names (``dependent_triggers``) — so a dependent
    triggered by more than one changed depended-upon package (not reachable
    with today's single-entry map, but preserved for extensibility) is
    checked against the union of all their import names and contributes
    exactly ONE ``(dependent, files)`` entry, never a duplicate — regardless
    of how many of ITS depended-upon packages fired or how many of THEIR
    files changed.

    Via the injected *list_pkg_tests* (the ``.py`` files under a dependent's
    tests tree) and *read_content* (that file's text) callables, keeps only
    the collectable test files that actually import one of the triggering
    packages. A dependent
    with no importing test files is omitted entirely — never an empty-list
    entry. Both the outer list (by dependent name) and each inner file list
    are sorted for deterministic output.

    *list_pkg_tests*/*read_content* are injected so this stays pure and
    unit-testable — no filesystem, no subprocess — mirroring the
    ``worktree_reader`` injection pattern ``derive_verify_plan`` already uses.
    """
    triggered_pkgs = [
        pkg for pkg in reverse_dep_map
        if any(f.startswith(f'{pkg}/src/') and f.endswith('.py') for f in existing_files)
    ]

    dependent_triggers: dict[str, set[str]] = {}
    for pkg in triggered_pkgs:
        for dependent in reverse_dep_map[pkg]:
            dependent_triggers.setdefault(dependent, set()).add(pkg)

    result: list[tuple[str, list[str]]] = []
    for dependent in sorted(dependent_triggers):
        import_names = [_package_import_name(pkg) for pkg in dependent_triggers[dependent]]
        coupled = sorted(
            f for f in list_pkg_tests(dependent)
            if _is_collectable_test_file(f) and _imports_any(read_content(f), import_names)
        )
        if coupled:
            result.append((dependent, coupled))
    return result
