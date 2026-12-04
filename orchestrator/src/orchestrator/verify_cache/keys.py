"""Unit keys: content hashes of a dispatched tree, one per verifiable unit.

A key is the sha256 of its unit's sorted ``(name, value)`` inputs; every input
is recorded beside the key, so an audit can say which input a stale replay
missed.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import itertools
import posixpath
import shlex
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from orchestrator import verify_plan
from orchestrator.verify_cache import tree_objects
from orchestrator.verify_cache.toolchain import ToolchainFingerprint
from orchestrator.verify_cache.workspace import WorkspaceGraph, read_workspace
from orchestrator.verify_cmd import (
    VerifyCmd,
    parse_config_command,
    render,
    split_and_chain_segments,
    strip_cwd,
)
from orchestrator.verify_evidence import UnitTier, module_leg_name, run_spec_hash
from orchestrator.verify_plan import PlannedRun, VerifyPlan
from orchestrator.verify_spec_shared import canonical_json

Inputs = tuple[tuple[str, str], ...]

#: The value of a path input the dispatched tree does not hold.
ABSENT = 'absent'
#: The tree-relative path naming the whole tree.
WHOLE_TREE = '.'

TREE_UNIT_ID = 'tree'
_UNIT_ID_PREFIX = {UnitTier.MODULE: 'module:', UnitTier.TEST: 'test:'}
_SHELL_PUNCTUATION = frozenset('();<>|&')


def digest(inputs: Iterable[tuple[str, str]]) -> str:
    """sha256 of *inputs*, sorted, as canonical JSON."""
    return hashlib.sha256(canonical_json(sorted(inputs)).encode()).hexdigest()


@dataclass(frozen=True)
class UnitKey:
    """One unit's key and the inputs it digests; construction checks every invariant."""

    unit_id: str
    tier: UnitTier
    key: str
    spec_hash: str
    inputs: Inputs

    def __post_init__(self) -> None:
        if not _unit_id_fits(self.tier, self.unit_id):
            raise ValueError(f'unit id {self.unit_id!r} does not name a {self.tier} unit')
        names = [name for name, _value in self.inputs]
        if list(self.inputs) != sorted(self.inputs) or len(set(names)) != len(names):
            raise ValueError(f'unit {self.unit_id!r}: inputs are not sorted with unique names: {names}')
        if ('spec', self.spec_hash) not in self.inputs:
            raise ValueError(f"unit {self.unit_id!r}: spec_hash {self.spec_hash!r} is not its 'spec' input")
        expected = digest(self.inputs)
        if self.key != expected:
            raise ValueError(f'unit {self.unit_id!r}: key {self.key!r} is not the digest {expected!r} of its inputs')

    @classmethod
    def of(cls, unit_id: str, tier: UnitTier, spec_hash: str, inputs: Iterable[tuple[str, str]]) -> UnitKey:
        ordered = tuple(sorted(inputs))
        return cls(unit_id, tier, digest(ordered), spec_hash, ordered)


@dataclass(frozen=True)
class TreeInputs:
    """What one dispatched tree holds at every path a plan's unit keys read."""

    tree_oid: str
    root_blobs: tuple[tuple[str, str], ...]
    object_ids: Mapping[str, str | None]
    workspace: WorkspaceGraph

    def oid(self, path: str) -> str | None:
        if path == WHOLE_TREE:
            return self.tree_oid
        try:
            return self.object_ids[path]
        except KeyError:
            raise KeyError(f'path {path!r} was not read for this plan') from None


class CommandPath(NamedTuple):
    """A tree path a command token may name; ``path_like`` when the token reads as a path."""

    path: str
    path_like: bool


def command_path_candidates(run: PlannedRun) -> frozenset[CommandPath]:
    """Every tree path *run*'s command may name, each word read relative to the
    directory its clause runs in. Absolute tokens name the host, the
    toolchain's domain; a token escaping the tree keeps its in-tree remainder."""
    if run.cmd is None:
        return frozenset()
    return frozenset(
        CommandPath(path, _is_path_like(token))
        for clause in _clauses(run.cmd)
        for token in _command_tokens(clause.command)
        if (path := _tree_path(clause.cwd, token)) is not None
    )


def unit_input_paths(run: PlannedRun, inputs: TreeInputs) -> Inputs:
    """``('tree:<path>', oid)`` for *run*'s module, the dirs its clauses run in,
    their uv projects and the workspace members those depend on, transitively;
    and for each path its command names, by that path's own oid. A module in no
    workspace member has no derivable closure, so its key reads the whole tree."""
    anchors = _anchor_paths(run)
    closure = inputs.workspace.closure(inputs.workspace.members_containing(anchors))
    keyed = {path: inputs.oid(path) for path in anchors | closure}
    if not inputs.workspace.members_containing([run.module_prefix]):
        keyed[WHOLE_TREE] = inputs.oid(WHOLE_TREE)
    for candidate in command_path_candidates(run):
        oid = inputs.oid(candidate.path)
        if oid is not None or candidate.path_like:
            keyed[candidate.path] = oid
    return tuple(sorted((f'tree:{path}', oid or ABSENT) for path, oid in keyed.items()))


async def read_tree_inputs(repo: Path, tree: str, plan: VerifyPlan) -> TreeInputs:
    """Read every path *plan*'s module keys need from tree oid *tree*: its root
    files, its workspace manifests, then one batch of object ids."""
    root_blobs, workspace = await asyncio.gather(
        tree_objects.root_blobs(repo, tree), read_workspace(repo, tree),
    )
    paths = set(workspace.members)
    for run in plan.runs:
        if _module_unit_id(run) is not None:
            paths |= _anchor_paths(run)
            paths |= {candidate.path for candidate in command_path_candidates(run)}
    paths.discard(WHOLE_TREE)
    object_ids = await tree_objects.object_ids(repo, tree, sorted(paths))
    return TreeInputs(tree, root_blobs, MappingProxyType(object_ids), workspace)


def tree_unit_key(tree_oid: str, plan_hash: str, toolchain: ToolchainFingerprint) -> UnitKey:
    """The whole-tree unit: this tree, verified by this plan, under this toolchain."""
    return UnitKey.of(
        TREE_UNIT_ID, UnitTier.TREE, plan_hash,
        (('tree', tree_oid), ('spec', plan_hash), *toolchain.as_inputs()),
    )


def module_unit_keys(inputs: TreeInputs, plan: VerifyPlan, toolchain: ToolchainFingerprint) -> tuple[UnitKey, ...]:
    """One key per run of *plan* that is a registered module's leg with a command."""
    root = tuple((f'root:{name}', oid) for name, oid in inputs.root_blobs)
    units: dict[str, UnitKey] = {}
    for run in plan.runs:
        unit_id = _module_unit_id(run)
        if unit_id is None:
            continue
        if unit_id in units:
            raise ValueError(f'plan has two runs for unit {unit_id!r}')
        spec_hash = run_spec_hash(run.to_dict())
        units[unit_id] = UnitKey.of(
            unit_id, UnitTier.MODULE, spec_hash,
            (*root, *unit_input_paths(run, inputs), ('spec', spec_hash), *toolchain.as_inputs()),
        )
    return tuple(units.values())


@dataclass(frozen=True)
class RecordedInputs:
    """What one test read when it last ran green: its file and conftest chain as
    ``(path, oid)``, every other path it read, and the modules imported before
    it ran, keyed by their import prints rather than their oids."""

    test_file: tuple[str, str]
    conftest_chain: tuple[tuple[str, str], ...]
    reads: tuple[str, ...]
    import_time: tuple[str, ...]

    def __post_init__(self) -> None:
        for path in (*self.paths, *self.import_time):
            _require_tree_path(path)
        _require_sorted_unique('read', self.reads)
        _require_sorted_unique('import_time path', self.import_time)
        pinned = {self.test_file[0], *(path for path, _oid in self.conftest_chain)}
        for path in self.reads:
            if path in pinned:
                raise ValueError(f'recorded read {path!r} repeats the test file or a conftest')
        oid_keyed = set(self.paths)
        for path in self.import_time:
            if path in oid_keyed:
                raise ValueError(f'recorded import_time path {path!r} repeats the test file, a conftest or a read')

    @property
    def paths(self) -> tuple[str, ...]:
        """The paths keyed by oid: the test file, then each conftest, then each read."""
        return (self.test_file[0], *(path for path, _oid in self.conftest_chain), *self.reads)

    @property
    def import_paths(self) -> tuple[str, ...]:
        """The paths keyed by import print."""
        return self.import_time


def test_unit_key(
    nodeid: str,
    recorded: RecordedInputs,
    current_oids: Mapping[str, str | None],
    current_prints: Mapping[str, str | None],
    run: PlannedRun,
    toolchain: ToolchainFingerprint,
) -> UnitKey | None:
    """The per-test key in a tree whose oids are *current_oids* and whose import
    prints are *current_prints*; None when the test file or a conftest moved
    since the recording (A4: re-record, never key).

    Recordings come from verify_cache/recording.py.
    """
    pinned = (recorded.test_file, *recorded.conftest_chain)
    if any(current_oids[path] != oid for path, oid in pinned):
        return None
    spec_hash = run_spec_hash(run.to_dict())
    return UnitKey.of(
        f'test:{nodeid}', UnitTier.TEST, spec_hash,
        (
            *((f'tree:{path}', oid) for path, oid in pinned),
            *((f'read:{path}', current_oids[path] or ABSENT) for path in recorded.reads),
            *((f'import:{path}', current_prints[path] or ABSENT) for path in recorded.import_paths),
            ('spec', spec_hash),
            *toolchain.as_inputs(),
        ),
    )


async def read_import_prints(repo: Path, tree: str, paths: Iterable[str]) -> dict[str, str | None]:
    """{path: import print} for each of *paths* in tree oid *tree*, None where absent."""
    contents = await tree_objects.blob_bytes(repo, tree, paths)
    return {path: None if source is None else import_print(source) for path, source in contents.items()}


def import_print(source: bytes) -> str:
    """What a module's import executes, so an edit to code that runs only when
    called does not move it: sha256 of the module's AST with every undecorated
    module-level function dropped and every other function cut to its
    signature, decorators and docstring. Source that does not parse prints as
    its bytes."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return hashlib.sha256(b'unparsed\0' + source).hexdigest()
    surface = _ImportSurface().visit(tree)
    return hashlib.sha256(ast.dump(surface, annotate_fields=True, include_attributes=False).encode()).hexdigest()


class _ImportSurface(ast.NodeTransformer):
    """Cuts a module's AST down to what importing it executes."""

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = [statement for statement in node.body if not _undecorated_function(statement)]
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = _signature_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.body = _signature_body(node.body)
        return node


def _undecorated_function(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef) and not statement.decorator_list


def _signature_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """A function body cut to its docstring, or to ``pass`` when it has none."""
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return [first]
    return [ast.Pass()]


def _require_sorted_unique(label: str, paths: tuple[str, ...]) -> None:
    for before, path in itertools.pairwise(paths):
        if path <= before:
            raise ValueError(f'recorded {label} {path!r} is not after {before!r}: they are sorted and unique')


def _require_tree_path(path: str) -> None:
    """A recorded path is tree-relative: not absolute, no '..' or empty segment, no newline."""
    if path.startswith('/') or '\n' in path or any(part in ('', '..') for part in path.split('/')):
        raise ValueError(f'recorded path {path!r} is not a plain tree-relative path')


def _unit_id_fits(tier: UnitTier, unit_id: str) -> bool:
    if tier is UnitTier.TREE:
        return unit_id == TREE_UNIT_ID
    return unit_id.startswith(_UNIT_ID_PREFIX[tier])


def _module_unit_id(run: PlannedRun) -> str | None:
    leg = verify_plan.planned_run_leg(run)
    module = verify_plan.module_of(run)
    if run.cmd is None or leg is None or module is None:
        return None
    return module_leg_name(module, leg)


def _anchor_paths(run: PlannedRun) -> set[str]:
    anchors = {run.module_prefix}
    for clause in _clauses(run.cmd) if run.cmd is not None else ():
        anchors.add(clause.cwd)
        if clause.uv_project:
            anchors.add(_subdir(clause.cwd, clause.uv_project))
    return {path for anchor in anchors if anchor and (path := _tree_path('', anchor)) is not None}


class _Clause(NamedTuple):
    """One clause of a command: the tree dir it runs in (``''`` at the root), its uv project and its words."""

    cwd: str
    uv_project: str | None
    command: str


def _clauses(cmd: VerifyCmd, cwd: str = '') -> Iterator[_Clause]:
    """*cmd*'s clauses, following a structured command's cwd and an ``&&``
    chain's ``cd``s; a raw command that does not segment is one clause at *cwd*."""
    if cmd.raw is None:
        yield _Clause(_subdir(cwd, cmd.cwd_rel), cmd.uv_project, render(strip_cwd(cmd)))
        return
    segments = split_and_chain_segments(cmd.raw)
    if segments is None:
        yield _Clause(cwd, None, render(cmd))
        return
    for segment in segments:
        yield from _clauses(parse_config_command(segment.command), _subdir(cwd, segment.cwd_rel))


def _subdir(base: str, rel: str | None) -> str:
    if rel is None:
        return base
    path = _tree_path(base, rel)
    return '' if path is None or path == WHOLE_TREE else path


def _command_tokens(command: str) -> Iterator[str]:
    """The words of *command* that may name a path: shell operators and bare
    flags dropped, ``name=value`` reduced to its value, and a token the lexer
    could split again (a ``bash -c`` payload) re-lexed and never itself a path."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    separators = frozenset(lexer.whitespace)
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
    for token in tokens:
        if not separators.isdisjoint(token):
            yield from _command_tokens(token)
            continue
        if not token or set(token) <= _SHELL_PUNCTUATION:
            continue
        _name, assigns, value = token.partition('=')
        if assigns:
            if value:
                yield value
        elif not token.startswith('-'):
            yield token


def _tree_path(base: str, token: str) -> str | None:
    if token.startswith(('/', '~')) or '$' in token:
        return None
    parts = posixpath.normpath(posixpath.join(base, token)).split('/')
    while parts and parts[0] == '..':
        parts.pop(0)
    return '/'.join(parts) or None


def _is_path_like(token: str) -> bool:
    return '/' in token or '.' in token
