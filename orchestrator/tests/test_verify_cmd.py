"""Tests for orchestrator.verify_cmd — structured VerifyCmd command model.

Task β of the verify-plan PRD (plans/verify-plan-prd.md §Contract·VerifyCmd).
Replaces verify.py's raw-shell-string find/replace-surgery command model with
``parse_config_command`` (raw string -> VerifyCmd), ``render`` (VerifyCmd ->
raw string), and a set of pure VerifyCmd -> VerifyCmd mutators.

No source stub exists yet — every test in this module is RED until
orchestrator/src/orchestrator/verify_cmd.py is created (step-2).
"""

from __future__ import annotations

import dataclasses
import re
import shlex
import shutil
import subprocess

import pytest
from _orch_helpers import VERIFY_CLI_PER_TEST_TIMEOUT
from _serial_recovery_helpers import (
    ORCH_SHAPED_ADDOPTS,
    ROOT_SHAPED_ADDOPTS,
    addopts_values,
    xdist_offenders,
    xdist_option_surface,
)
from _verify_config_corpus import (
    DASHBOARD_LINT_COMMAND,
    DF_CONFIG_PATH,
    FLEET_COCKPIT_TEST_CLAUSE,
    FLEET_MEMBER_TEST_CLAUSE,
    FLEET_ROOT_TEST_CLAUSES,
    FLEET_SCRIPTS_TEST_CLAUSE,
    FLEET_TEST_MEMBERS,
    FLEET_TYPE_CHECK_MEMBERS,
    FM_LINT_COMMAND,
    MODULE_LINT_COMMANDS,
    REPO_ROOT,
    ROOT_LINT_CHECKER_CLAUSE,
    ROOT_LINT_COMMAND,
    ROOT_LINT_RUFF_CLAUSE,
    ROOT_TEST_COMMAND,
    ROOT_TYPE_CHECK_COMMAND,
    SCRIPTS_CONFIG_PATH,
    SCRIPTS_LINT_COMMAND,
    load_config_scalar,
)

from orchestrator import verify
from orchestrator.config import _discover_module_configs
from orchestrator.verify_cmd import (
    _CHAIN_OPERATOR_TOKENS,
    _EMITTED_VALUE_FLAGS,
    _PYTEST_VALUE_FLAGS,
    ChainSegment,
    ToolKind,
    VerifyCmd,
    _append_value_flag,
    _has_unspliceable_pytest_invocation,
    _is_serial_forced,
    _segment_invokes_tool,
    _split_at_unbalanced_close,
    _unspliceable_pytest_spans,
    apply_pytest_numprocesses,
    cargo_scope,
    describe_dropped_clauses,
    govern_cpu,
    has_unpreserved_chain_clauses,
    parse_config_command,
    promote_cwd_to_project,
    render,
    reproject,
    scope_to,
    serial_pytest,
    split_and_chain_segments,
    split_chain_tail,
    split_top_level_and,
    strip_cwd,
    with_junitxml,
    with_pytest_timeout,
)

pytestmark = pytest.mark.medium

#: Resolved once, absolutely — bash is a hard dependency of the code under
#: test (verify.py execs ``/bin/bash -c`` at :3517,:3530), so a missing bash
#: must fail loudly rather than silently skip the regression coverage below.
_BASH = shutil.which('bash') or '/bin/bash'


def _assert_bash_parses(rendered: str, *, what: str) -> None:
    """Assert *rendered* is a syntactically valid bash command (``bash -n``).

    Shells out to a real bash rather than approximating parseability in
    Python, because bash parseability IS the production contract here
    (verify.py runs the recovered command as ``/bin/bash -c <string>``), not
    a proxy for it. On failure the assertion message carries both bash's own
    diagnostic and the offending string, so a regression reports the actual
    syntax error (e.g. ``syntax error near unexpected token `-p'``) instead
    of a bare ``assert 2 == 0``.
    """
    result = subprocess.run(
        [_BASH, '-n', '-c', rendered],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, (
        f'{what}: rendered command is not valid bash.\n'
        f'stderr: {result.stderr}\n'
        f'rendered: {rendered!r}'
    )


# The real config command strings this suite exercises live in
# `_verify_config_corpus.py` (one definition site, shared with test_verify_plan.py
# and test_verify_scope_kappa.py); `test_verify_config_corpus.py` checks them
# against the live YAML. They are the corpus `split_chain_tail`'s gate must
# classify correctly: the lint chains are SIBLING-CHECKER chains (accept,
# preserve the tail); the root type/test chains are cwd-sequenced same-tool
# fan-outs (reject, keep today's truncation).

# The `(cwd_rel, command)` pairs `ROOT_TEST_COMMAND` must decompose into, taken
# from the corpus PARTS it is composed of rather than from the segmenter under
# test. `FLEET_COCKPIT_TEST_CLAUSE` is the balanced `( ... )` group carrying its
# own `||`, `;` and `&&` INSIDE the parens; it must come back as ONE atomic
# segment — `tests/scripts/test_fallback_verify_config.py`'s cockpit guard
# documents at `test_fanout_includes_cockpit_presence_guarded` that a naive
# `&&`-split breaks exactly there, emitting two unbalanced shell fragments.
_EXPECTED_ROOT_TEST_SEGMENTS = (
    *((member, FLEET_MEMBER_TEST_CLAUSE) for member in FLEET_TEST_MEMBERS),
    *(('.', clause) for clause in FLEET_ROOT_TEST_CLAUSES),
)

# Not a config in this repo (yet) — the shape task 3218 predicts and must not
# regress on: a pytest slot chaining a whole-directory sibling checker. Two
# spellings, because the SCRIPT PATH decides which degradation fires today:
#
# * `check_pytest_markers.py` NAMES the tool, so the pre-3218 substring test
#   at condition 7 sees 'pytest' in segment 1 and rejects — accidentally
#   protecting the pytest slot. Once step-6 replaces that substring test with
#   argv-head matching the accident disappears, and only the keyword
#   ALLOWLIST (condition 0) keeps the slot structured.
# * `check_markers.py` does NOT name the tool, so the tail is preserved TODAY
#   and the scoped command comes back raw-retained — on which `with_junitxml`
#   and `with_pytest_timeout` are documented no-ops. That is degradation 1
#   live, and it is what makes this class RED before the allowlist lands.
_SIBLING_CHECKER_TEST_COMMAND = (
    'uv run pytest tests/ && python3 scripts/check_pytest_markers.py tests'
)
_SIBLING_CHECKER_TEST_COMMAND_UNNAMED = (
    'uv run pytest tests/ && python3 scripts/check_markers.py tests'
)


class TestToolKind:
    """ToolKind is a StrEnum whose members are the JSON-serialisable tool identities."""

    def test_members_present(self):
        names = {member.name for member in ToolKind}
        assert names == {
            'PYTEST', 'RUFF', 'PYRIGHT', 'CARGO_TEST', 'CARGO_CLIPPY', 'NPX', 'OPAQUE',
        }

    def test_str_is_byte_identical_member_value(self):
        """str(ToolKind.PYTEST) == 'pytest' — a StrEnum member IS its string value."""
        assert str(ToolKind.PYTEST) == 'pytest'
        assert ToolKind.PYTEST == 'pytest'


class TestVerifyCmdConstruction:
    """VerifyCmd is a frozen dataclass with 8 fields and sensible empty defaults."""

    def test_constructs_with_all_fields(self):
        cmd = VerifyCmd(
            tool=ToolKind.PYTEST,
            uv_project='shared',
            cwd_rel='fused-memory',
            base_flags=('-v',),
            targets=('tests/test_x.py',),
            env={'FOO': 'bar'},
            wrappers=('npx',),
            raw=None,
        )
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.uv_project == 'shared'
        assert cmd.cwd_rel == 'fused-memory'
        assert cmd.base_flags == ('-v',)
        assert cmd.targets == ('tests/test_x.py',)
        assert cmd.env == {'FOO': 'bar'}
        assert cmd.wrappers == ('npx',)
        assert cmd.raw is None

    def test_empty_defaults(self):
        """Only `tool` is required; every other field defaults to empty/None."""
        cmd = VerifyCmd(tool=ToolKind.OPAQUE)
        assert cmd.uv_project is None
        assert cmd.cwd_rel is None
        assert cmd.base_flags == ()
        assert cmd.targets == ()
        assert cmd.env == {}
        assert cmd.wrappers == ()
        assert cmd.raw is None

    def test_is_frozen(self):
        cmd = VerifyCmd(tool=ToolKind.PYTEST)
        with pytest.raises(dataclasses.FrozenInstanceError):
            cmd.tool = ToolKind.RUFF  # type: ignore[misc]

    def test_equal_instances_compare_equal(self):
        a = VerifyCmd(tool=ToolKind.PYTEST, targets=('x',))
        b = VerifyCmd(tool=ToolKind.PYTEST, targets=('x',))
        assert a == b


class TestParseConfigCommandHeadClassification:
    """parse_config_command classifies a single-segment command's head token."""

    def test_pytest(self):
        cmd = parse_config_command('pytest tests/test_x.py')
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.targets == ('tests/test_x.py',)
        assert cmd.raw is None

    def test_ruff_check(self):
        cmd = parse_config_command('ruff check src/foo.py')
        assert cmd.tool is ToolKind.RUFF
        assert cmd.targets == ('src/foo.py',)

    def test_pyright(self):
        cmd = parse_config_command('pyright src/foo.py')
        assert cmd.tool is ToolKind.PYRIGHT
        assert cmd.targets == ('src/foo.py',)

    def test_cargo_test(self):
        cmd = parse_config_command('cargo test --workspace')
        assert cmd.tool is ToolKind.CARGO_TEST

    def test_cargo_clippy(self):
        cmd = parse_config_command('cargo clippy --workspace')
        assert cmd.tool is ToolKind.CARGO_CLIPPY

    def test_npx_bare(self):
        """A non-pyright npx subcommand classifies as the catch-all NPX kind."""
        cmd = parse_config_command('npx --version')
        assert cmd.tool is ToolKind.NPX


class TestParseConfigCommandUvWrapper:
    """parse_config_command recognises a `uv run [--project X|--directory X] <tool>` wrapper."""

    def test_uv_run_with_project_sets_uv_project(self):
        cmd = parse_config_command('uv run --project shared pytest tests/x.py')
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.uv_project == 'shared'
        assert cmd.cwd_rel is None
        assert cmd.targets == ('tests/x.py',)

    def test_uv_run_with_directory_sets_cwd_rel(self):
        cmd = parse_config_command('uv run --directory foo ruff check x')
        assert cmd.tool is ToolKind.RUFF
        assert cmd.cwd_rel == 'foo'
        assert cmd.targets == ('x',)

    def test_bare_uv_run_sets_empty_string_uv_project(self):
        """A bare `uv run <tool>` (no --project/--directory) is uv-wrapped but
        projectless — tri-state uv_project='' (uv-wrapped, no project) is
        distinct from None (not uv-wrapped at all); see reproject()."""
        cmd = parse_config_command('uv run ruff check x')
        assert cmd.tool is ToolKind.RUFF
        assert cmd.uv_project == ''
        assert cmd.cwd_rel is None

    def test_no_uv_wrapper_leaves_uv_project_none(self):
        cmd = parse_config_command('pytest tests/x.py')
        assert cmd.uv_project is None

    def test_uv_run_with_project_and_directory_sets_both(self):
        """--project and --directory can both appear on one `uv run` wrapper.

        BACK-COMPAT/ROBUSTNESS coverage, not a mirror of the live configs:
        task 3830 retired the `--project X --directory X` pairing from every
        module orchestrator.yaml, which now carries `--directory X` alone.
        The parser must still capture both, because uv still ACCEPTS the
        pairing, other projects' configs may still carry it, and a DIFFERING
        pair (`--project shared --directory scripts`) stays legitimate —
        --project selects the venv, --directory shifts cwd. Both must be
        captured, not just the first one peeled.
        """
        cmd = parse_config_command(
            'uv run --project orchestrator --directory orchestrator pyright src/ tests/'
        )
        assert cmd.tool is ToolKind.PYRIGHT
        assert cmd.uv_project == 'orchestrator'
        assert cmd.cwd_rel == 'orchestrator'
        assert cmd.targets == ('src/', 'tests/')

    def test_uv_run_with_directory_and_project_reversed_order_sets_both(self):
        """The two flags are also recognised in the opposite order."""
        cmd = parse_config_command(
            'uv run --directory orchestrator --project orchestrator pyright src/'
        )
        assert cmd.uv_project == 'orchestrator'
        assert cmd.cwd_rel == 'orchestrator'
        assert cmd.targets == ('src/',)


class TestParseConfigCommandLeadingCd:
    """parse_config_command recognises a leading `cd <dir> &&` segment."""

    def test_leading_cd_sets_cwd_rel(self):
        cmd = parse_config_command('cd fused-memory && npx pyright')
        assert cmd.tool is ToolKind.PYRIGHT
        assert cmd.cwd_rel == 'fused-memory'

    def test_no_leading_cd_leaves_cwd_rel_none(self):
        cmd = parse_config_command('pytest tests/x.py')
        assert cmd.cwd_rel is None


class TestParseConfigCommandOpaque:
    """Unparseable / empty / unrecognised-head commands classify OPAQUE, raw retained."""

    def test_unbalanced_quote_is_opaque(self):
        cmd = parse_config_command('pytest "unterminated')
        assert cmd.tool is ToolKind.OPAQUE
        assert cmd.raw == 'pytest "unterminated'

    def test_empty_command_is_opaque(self):
        cmd = parse_config_command('')
        assert cmd.tool is ToolKind.OPAQUE
        assert cmd.raw == ''

    def test_unrecognised_head_is_opaque(self):
        raw = 'mypy src/'
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.OPAQUE
        assert cmd.raw == raw

    def test_opaque_retains_raw_and_no_structured_fields(self):
        """raw == input verbatim; every structured field stays at its default (P1)."""
        raw = 'true'
        cmd = parse_config_command(raw)
        assert cmd.raw == raw
        assert cmd.uv_project is None
        assert cmd.cwd_rel is None
        assert cmd.base_flags == ()
        assert cmd.targets == ()
        assert cmd.wrappers == ()


_LIVE_CHAINED_LINT_COMMANDS = [
    ('root', ROOT_LINT_COMMAND),
    ('fused-memory', FM_LINT_COMMAND),
    ('dashboard', DASHBOARD_LINT_COMMAND),
    ('scripts', SCRIPTS_LINT_COMMAND),
    *sorted(MODULE_LINT_COMMANDS.items()),
]

# A single-segment lint command. No live config is chainless since task 6230
# chained the envelope-literal guard onto every module's lint_command, so the
# chainless gate behaviour is pinned on this synthetic literal instead.
_CHAINLESS_LINT_COMMAND = 'uv run --project shared ruff check scripts/'


class TestParseChainRecoversLintTypeIdentity:
    """A chain with exactly one argv-head ruff-check or pyright invocation
    resolves to that tool, for IDENTITY only (task 4843, #4462): raw is
    retained, so render is unchanged and no mutator applies. Zero or several
    recognised tools stay OPAQUE, and the pytest/cargo arms keep precedence.
    """

    def test_live_module_lint_commands_are_present(self):
        assert MODULE_LINT_COMMANDS, 'the parametrisation below must not be vacuous'

    @pytest.mark.parametrize(('origin', 'raw'), _LIVE_CHAINED_LINT_COMMANDS)
    def test_live_chained_lint_command_is_ruff(self, origin, raw):
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.RUFF, (
            f'{origin} lint chain has exactly one argv-head `ruff check`, '
            'so it must resolve RUFF'
        )
        assert cmd.raw == raw, 'identity recovery must retain raw'
        assert render(cmd) == raw, 'identity recovery must not change rendering'

    def test_live_chained_type_check_command_is_pyright(self):
        cmd = parse_config_command(ROOT_TYPE_CHECK_COMMAND)
        assert cmd.tool is ToolKind.PYRIGHT, (
            'every argv-head tool in the root type-check chain is pyright, '
            'so it must resolve PYRIGHT'
        )
        assert cmd.raw == ROOT_TYPE_CHECK_COMMAND, 'identity recovery must retain raw'
        assert render(cmd) == ROOT_TYPE_CHECK_COMMAND, (
            'identity recovery must not change rendering'
        )

    def test_chainless_lint_command_stays_structured(self):
        cmd = parse_config_command(_CHAINLESS_LINT_COMMAND)
        assert cmd.tool is ToolKind.RUFF
        assert cmd.raw is None, 'a single-segment command keeps its structured parse'

    def test_live_test_command_stays_pytest(self):
        assert parse_config_command(ROOT_TEST_COMMAND).tool is ToolKind.PYTEST

    @pytest.mark.parametrize(
        'raw',
        ['ruff check src/ && pyright src/', 'pyright src/ && ruff check src/'],
    )
    def test_two_recognised_tools_stay_opaque(self, raw):
        assert parse_config_command(raw).tool is ToolKind.OPAQUE, (
            'a chain running two recognised tools has no dominant tool, and '
            'the answer must not depend on table order'
        )

    def test_tool_named_only_in_a_script_path_stays_opaque(self):
        raw = 'python3 scripts/check_pyright_config.py src/ && mypy src/'
        assert parse_config_command(raw).tool is ToolKind.OPAQUE, (
            "a tool name inside a sibling checker's path is not an invocation"
        )

    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [
            ('uv run ruff check src/ && uv run pytest tests/', ToolKind.PYTEST),
            ('cargo test --workspace && ruff check src/', ToolKind.CARGO_TEST),
        ],
    )
    def test_pytest_and_cargo_arms_keep_precedence(self, raw, expected):
        assert parse_config_command(raw).tool is expected, (
            'pytest/cargo own the chain-aware mutators, so their arms must '
            'win over identity recovery'
        )

    def test_chain_with_no_recognised_tool_stays_opaque(self):
        assert parse_config_command('make lint && make type').tool is ToolKind.OPAQUE, (
            'a chain invoking no recognised tool has no identity to recover'
        )


class TestRenderRoundTrip:
    """render(parse(x)) is argv-equivalent to x for well-formed x (P2)."""

    @pytest.mark.parametrize(
        'raw',
        [
            'pytest tests/test_x.py',
            'ruff check src/foo.py',
            'pyright src/foo.py',
            'cargo test --workspace',
            'cargo clippy --workspace',
            'npx --version',
            'uv run --project shared pytest tests/x.py',
            'cd fused-memory && npx pyright',
        ],
        ids=[
            'pytest', 'ruff', 'pyright', 'cargo_test', 'cargo_clippy', 'npx',
            'uv_run_project', 'leading_cd_npx',
        ],
    )
    def test_round_trip_argv_equivalent(self, raw):
        assert shlex.split(render(parse_config_command(raw))) == shlex.split(raw)


class TestRenderOpaqueExact:
    """render(parse(OPAQUE_raw)) == OPAQUE_raw exactly — raw passes through verbatim."""

    @pytest.mark.parametrize(
        'raw',
        ['mypy src/', 'pytest "unterminated', ''],
        ids=['unrecognised_head', 'unbalanced_quote', 'empty'],
    )
    def test_opaque_renders_back_to_raw(self, raw):
        assert render(parse_config_command(raw)) == raw


class TestRenderCanonicalFieldOrder:
    """render reconstructs cwd_rel, uv_project (--project), base_flags and
    targets in a canonical order — pinned independent of parse_config_command."""

    def test_full_field_order(self):
        cmd = VerifyCmd(
            tool=ToolKind.PYTEST,
            uv_project='shared',
            cwd_rel='fused-memory',
            base_flags=('-v',),
            targets=('tests/test_x.py',),
        )
        assert render(cmd) == 'cd fused-memory && uv run --project shared pytest -v tests/test_x.py'


class TestScopeTo:
    """scope_to(cmd, files) replaces targets with *files*, worktree-root-relative."""

    def test_replaces_targets_preserving_tool_flags_uv_project(self):
        cmd = VerifyCmd(
            tool=ToolKind.PYTEST,
            uv_project='shared',
            base_flags=('-v',),
            targets=('tests/old.py',),
        )
        scoped = scope_to(cmd, ['tests/new_a.py', 'tests/new_b.py'])
        assert scoped.tool is ToolKind.PYTEST
        assert scoped.uv_project == 'shared'
        assert scoped.base_flags == ('-v',)
        assert scoped.targets == ('tests/new_a.py', 'tests/new_b.py')

    def test_dash_prefixed_flags_not_harvested_into_targets(self):
        """Migrates the _scope_command dash-token regression (verify.py's

        pre-VerifyCmd scoper harvested any dash-prefixed remainder token as a
        stray flag rather than leaving it out of the new target list; the
        structural equivalent here is that base_flags parsed from the
        original command must survive scope_to's targets-only replacement
        untouched — no flag ever leaks into (or out of) `targets`.
        """
        cmd = parse_config_command('pytest -v tests/old.py')
        assert cmd.base_flags == ('-v',)  # parsed once, not re-derived by scope_to
        scoped = scope_to(cmd, ['tests/new.py'])
        assert scoped.base_flags == ('-v',)
        assert scoped.targets == ('tests/new.py',)

    def test_noop_on_opaque(self):
        """scope_to on an OPAQUE VerifyCmd is a no-op returning the same OPAQUE (P1)."""
        cmd = parse_config_command('mypy src/')
        assert cmd.tool is ToolKind.OPAQUE
        assert scope_to(cmd, ['tests/new.py']) == cmd

    def test_noop_on_raw_retained_chain(self):
        """scope_to also no-ops on a recognised-but-unstructurable raw chain —

        targets is repurposed by cargo_scope for crate flags on such chains,
        so scope_to must not touch it.
        """
        raw = 'cargo test --workspace && cargo test --workspace'
        cmd = parse_config_command(raw)
        assert cmd.raw == raw
        assert scope_to(cmd, ['tests/new.py']) == cmd

    def test_empty_files_is_noop(self):
        cmd = parse_config_command('pytest tests/old.py')
        assert scope_to(cmd, []) == cmd

    def test_pyright_merge_gate_scoping(self):
        """Mirrors test_pyright_merge_gate.py: scoping a subproject's pyright

        command to the changed test file(s) alone must produce a runnable
        `pyright <changed files>` invocation.
        """
        cmd = parse_config_command('uv run --project fused-memory pyright fused-memory/')
        scoped = scope_to(cmd, ['fused-memory/tests/test_pyright_gate_probe.py'])
        assert render(scoped) == 'uv run --project fused-memory pyright fused-memory/tests/test_pyright_gate_probe.py'


class TestStripCwd:
    """strip_cwd(cmd) clears cwd_rel, unifying the leading-cd and --directory forms."""

    def test_clears_cwd_rel_from_leading_cd(self):
        cmd = parse_config_command('cd fused-memory && npx pyright')
        assert cmd.cwd_rel == 'fused-memory'
        assert strip_cwd(cmd).cwd_rel is None

    def test_clears_cwd_rel_from_uv_directory_flag(self):
        cmd = parse_config_command('uv run --directory fused-memory pytest tests/')
        assert cmd.cwd_rel == 'fused-memory'
        assert strip_cwd(cmd).cwd_rel is None

    def test_strip_cwd_then_scope_to_root_relative_runs_from_worktree_root(self):
        """Regression 4bb128496f: scoping a root-level file after stripping cwd

        must not re-resolve the path inside the (now-stripped) subproject
        directory — the rendered command must have no leading `cd` at all.
        """
        cmd = parse_config_command('cd fused-memory && uv run pytest tests/')
        fixed = strip_cwd(cmd)
        scoped = scope_to(fixed, ['tests/scripts/test_spawn_claude.py'])
        assert render(scoped) == 'uv run pytest tests/scripts/test_spawn_claude.py'

    def test_noop_on_opaque(self):
        cmd = parse_config_command('mypy src/')
        assert strip_cwd(cmd) == cmd

    def test_noop_on_raw_retained_chain(self):
        raw = 'cargo test --workspace && cargo test --workspace'
        cmd = parse_config_command(raw)
        assert strip_cwd(cmd) == cmd

    def test_noop_when_no_cwd_set(self):
        cmd = parse_config_command('pytest tests/x.py')
        assert cmd.cwd_rel is None
        assert strip_cwd(cmd) == cmd


class TestReproject:
    """reproject(cmd, project) sets uv_project on a bare `uv run <tool>`."""

    def test_bare_uv_run_reprojects(self):
        """Regression ef68777a17: a bare `uv run ruff check X` gains --project."""
        cmd = parse_config_command('uv run ruff check x')
        assert cmd.uv_project == ''
        reprojected = reproject(cmd, 'shared')
        assert reprojected.uv_project == 'shared'
        assert render(reprojected) == 'uv run --project shared ruff check x'

    def test_noop_when_project_already_set(self):
        """Structural equivalent of 05c2d87a72's clause-scoped guard: an

        explicit --project already present means don't second-guess it.
        """
        cmd = parse_config_command('uv run --project orchestrator ruff check x')
        assert reproject(cmd, 'shared') == cmd

    def test_noop_when_directory_already_set(self):
        """An explicit --directory already present is also an explicit uv

        context — don't second-guess it either.
        """
        cmd = parse_config_command('uv run --directory foo ruff check x')
        assert reproject(cmd, 'shared') == cmd

    def test_idempotent(self):
        cmd = parse_config_command('uv run ruff check x')
        once = reproject(cmd, 'shared')
        twice = reproject(once, 'shared')
        assert twice == once

    def test_noop_on_non_uv_command(self):
        cmd = parse_config_command('ruff check x')
        assert cmd.uv_project is None
        assert reproject(cmd, 'shared') == cmd

    def test_noop_on_opaque(self):
        cmd = parse_config_command('mypy src/')
        assert reproject(cmd, 'shared') == cmd

    def test_noop_on_raw_retained_chain(self):
        raw = 'cargo test --workspace && cargo test --workspace'
        cmd = parse_config_command(raw)
        assert reproject(cmd, 'shared') == cmd


class TestPromoteCwdToProject:
    """promote_cwd_to_project(cmd) copies cwd_rel into an EMPTY uv_project.

    ``--directory X`` and ``--project X`` select the same uv project, but
    ``strip_cwd`` discards only the former — it clears ``cwd_rel`` and
    deliberately keeps ``uv_project`` ("it selects the venv, independent of
    cwd"). So a command that expresses its project SOLELY via ``--directory X``
    loses that selection at scope time and renders as a bare ``uv run <tool>``
    against the depless workspace root: the 'Failed to spawn: pytest' / exit-127
    shape of regression ef68777a17 / task 2036. Promoting BEFORE ``strip_cwd``
    keeps the selection alive (task 3830).
    """

    def test_promotes_cwd_rel_into_empty_uv_project(self):
        cmd = parse_config_command('uv run --directory sampler pyright src/ tests/')
        assert cmd.uv_project == ''
        assert cmd.cwd_rel == 'sampler'
        promoted = promote_cwd_to_project(cmd)
        assert promoted.uv_project == 'sampler'
        # Promotion ONLY: clearing cwd_rel remains strip_cwd's job, so this
        # mutator stays composable with (and independent of) it.
        assert promoted.cwd_rel == 'sampler'

    def test_noop_when_project_already_set(self):
        """An explicit --project is never second-guessed — reproject's own rule."""
        cmd = parse_config_command('uv run --project sampler --directory sampler ruff check x')
        assert promote_cwd_to_project(cmd) == cmd

    def test_noop_when_project_already_set_and_differs_from_directory(self):
        """A deliberately DIFFERING --project/--directory pair keeps its --project.

        Distinct semantics (run from ``scripts/`` against ``shared``'s
        project), not the self-defeating same-value pairing task 3830 retires.
        """
        cmd = parse_config_command('uv run --project shared --directory scripts ruff check x')
        assert promote_cwd_to_project(cmd) == cmd

    def test_noop_when_not_uv_wrapped(self):
        """``cd X && npx pyright`` carries a cwd_rel but no uv context at all.

        ``uv_project is None`` (not uv-wrapped) is distinct from ``''``
        (uv-wrapped, no explicit --project) — see the tri-state note on
        ``VerifyCmd.uv_project``. Promoting here would invent a --project for
        a command that never had a uv wrapper to put it on.
        """
        cmd = parse_config_command('cd fused-memory && npx pyright')
        assert cmd.uv_project is None
        assert cmd.cwd_rel == 'fused-memory'
        assert promote_cwd_to_project(cmd) == cmd

    def test_noop_when_no_cwd_set(self):
        """A bare ``uv run`` has no cwd to promote — that is reproject's case."""
        cmd = parse_config_command('uv run ruff check x')
        assert cmd.uv_project == ''
        assert cmd.cwd_rel is None
        assert promote_cwd_to_project(cmd) == cmd

    def test_noop_on_opaque(self):
        cmd = parse_config_command('mypy src/')
        assert promote_cwd_to_project(cmd) == cmd

    def test_noop_on_raw_retained_chain(self):
        raw = 'cargo test --workspace && cargo test --workspace'
        cmd = parse_config_command(raw)
        assert promote_cwd_to_project(cmd) == cmd

    def test_idempotent(self):
        cmd = parse_config_command('uv run --directory sampler pyright src/')
        once = promote_cwd_to_project(cmd)
        twice = promote_cwd_to_project(once)
        assert twice == once


class TestScopedRenderKeepsDirectoryOnlyProject:
    """A ``--directory``-only module command must not scope to a BARE ``uv run``.

    The integration hazard task 3830 closes: retiring the self-defeating
    ``--project X --directory X`` pairing from every module orchestrator.yaml
    leaves the project expressed solely as ``--directory X``, which
    ``strip_cwd`` discards. Without the promotion these render project-less at
    the depless workspace root, where ruff/pyright/pytest are not installed.
    """

    _FILES = ['sampler/src/a.py']
    _EXPECTED = 'uv run --project sampler pyright sampler/src/a.py'

    def test_directory_only_command_keeps_its_project(self):
        scoped = verify._scope_to_keyword(
            'uv run --directory sampler pyright src/ tests/', 'pyright', self._FILES
        )
        assert scoped == self._EXPECTED

    def test_paired_command_scopes_to_the_same_string(self):
        """Scoped-render EQUIVALENCE: dropping ``--project X`` costs nothing.

        The old paired shape and the new ``--directory``-only shape must scope
        to the identical string, which is what makes the orchestrator.yaml
        change render-preserving rather than merely non-fatal.
        """
        scoped = verify._scope_to_keyword(
            'uv run --project sampler --directory sampler pyright src/ tests/',
            'pyright',
            self._FILES,
        )
        assert scoped == self._EXPECTED


class TestCargoScopeStructured:
    """cargo_scope(crates) on a single, structured cargo invocation.

    Migrates test_verify.py::TestScopeCargoWorkspaceRewrite's A1/A2/A3/A6
    cases (regression fd4758fcff: --exclude flags must be dropped after
    rewriting --workspace -> -p <crate>).
    """

    def test_a1_single_exclude_stripped(self):
        raw = 'cargo test --workspace --exclude foo -- --test-threads=1'
        cmd = parse_config_command(raw)
        result = render(cargo_scope(cmd, ['bar']))
        assert '-p bar' in result
        assert '--workspace' not in result
        assert '--exclude' not in result
        assert 'foo' not in result
        assert '-- --test-threads=1' in result

    def test_a2_multiple_excludes_all_stripped(self):
        raw = (
            'cargo test --workspace '
            '--exclude alpha --exclude beta --exclude gamma '
            '-- --test-threads=1'
        )
        cmd = parse_config_command(raw)
        result = render(cargo_scope(cmd, ['delta']))
        assert '-p delta' in result
        assert '--workspace' not in result
        assert '--exclude' not in result
        assert 'alpha' not in result
        assert 'beta' not in result
        assert 'gamma' not in result

    def test_a3_exclude_equals_form_stripped(self):
        raw = 'cargo test --workspace --exclude=foo -- --test-threads=1'
        cmd = parse_config_command(raw)
        result = render(cargo_scope(cmd, ['bar']))
        assert '-p bar' in result
        assert '--workspace' not in result
        assert '--exclude' not in result

    def test_a6_idempotent_on_already_scoped_command(self):
        """A command that's already -p-scoped (no --workspace) is a no-op."""
        raw = 'cargo test -p my-crate -- --test-threads=1'
        cmd = parse_config_command(raw)
        assert render(cargo_scope(cmd, ['my-crate'])) == raw

    def test_noop_empty_crates(self):
        cmd = parse_config_command('cargo test --workspace')
        assert cargo_scope(cmd, []) == cmd

    def test_noop_non_cargo_tool(self):
        cmd = parse_config_command('pytest tests/x.py')
        assert cargo_scope(cmd, ['bar']) == cmd

    def test_noop_on_opaque(self):
        cmd = parse_config_command('mypy src/')
        assert cargo_scope(cmd, ['bar']) == cmd


class TestCargoScopeRawRetainedChain:
    """cargo_scope on a recognised-but-unstructurable multi-segment cargo chain.

    Migrates test_verify.py::TestScopeCargoWorkspaceRewrite's A4/A5/A7 cases:
    the reify orchestrator.yaml 4-segment test_command (two gated wrapper
    segments with no --workspace, followed by two ungated --workspace
    segments).
    """

    _GATED_1 = (
        './scripts/cargo-test-occt-gated.sh cargo test '
        '-p reify-kernel-occt -p reify-eval -p reify-cli'
    )
    _GATED_2 = (
        './scripts/cargo-test-occt-gated.sh cargo test '
        '-p reify-kernel-occt-extra'
    )
    _UNGATED_EXCLUDES = (
        '--exclude reify-kernel-occt --exclude reify-eval '
        '--exclude reify-cli --exclude reify-kernel-occt-extra'
    )

    def test_a4_gated_segments_untouched_ungated_segments_rewritten(self):
        ungated = f'cargo test --workspace {self._UNGATED_EXCLUDES} -- --test-threads=1'
        raw = f'{self._GATED_1} && {self._GATED_2} && {ungated} && {ungated}'

        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.CARGO_TEST
        assert cmd.raw == raw

        result = render(cargo_scope(cmd, ['reify-compiler']))
        assert self._GATED_1 in result, f'gated_1 missing: {result!r}'
        assert self._GATED_2 in result, f'gated_2 missing: {result!r}'
        assert '--workspace' not in result
        assert '-p reify-compiler' in result
        assert '-- --test-threads=1' in result

    def test_a5_non_cargo_exclude_in_chain_not_stripped(self):
        raw = (
            'cargo test --workspace --exclude some-crate -- --test-threads=1'
            ' && npm test --exclude foo'
        )
        cmd = parse_config_command(raw)
        result = render(cargo_scope(cmd, ['my-crate']))
        assert 'npm test --exclude foo' in result, (
            f'npm --exclude was incorrectly removed: {result!r}'
        )
        cargo_part = result.split('&&')[0]
        assert '--exclude' not in cargo_part

    def test_a7_no_exclude_token_in_rewritten_ungated_segment(self):
        """The rewritten (last) segment alone must be clean of --exclude/crate

        names — a whole-string check would be masked by the gated segment's
        own, legitimate `-p reify-kernel-occt` substring.
        """
        ungated = f'cargo test --workspace {self._UNGATED_EXCLUDES} -- --test-threads=1'
        raw = f'{self._GATED_1} && {ungated}'
        cmd = parse_config_command(raw)
        result = render(cargo_scope(cmd, ['reify-compiler']))
        segments = [s.strip() for s in result.split('&&')]
        rewritten = segments[-1]
        assert '--exclude' not in rewritten
        for excluded in ('reify-kernel-occt', 'reify-eval', 'reify-cli'):
            assert excluded not in rewritten

    def test_noop_no_workspace_in_chain(self):
        raw = 'cargo test -p already-scoped && cargo test -p other'
        cmd = parse_config_command(raw)
        assert cargo_scope(cmd, ['bar']) == cmd


class TestSerialPytest:
    """serial_pytest() appends the `-p no:xdist -o addopts=` serial-recovery flags.

    Migrates test_verify_env_transient.py::TestForceSerialPytest (step-5).
    """

    # The real multi-module test_command from orchestrator/config.yaml — six
    # chained `cd <module> && uv run pytest tests/` invocations.
    REAL_CONFIG_TEST_COMMAND = (
        'cd shared && uv run pytest tests/ && '
        'cd ../escalation && uv run pytest tests/ && '
        'cd ../orchestrator && uv run pytest tests/ && '
        'cd ../fused-memory && uv run pytest tests/ && '
        'cd ../dashboard && uv run pytest tests/'
    )

    def test_structured_single_invocation_appends_flags(self):
        cmd = parse_config_command('pytest tests/x.py')
        result = render(serial_pytest(cmd))
        assert result == 'pytest -p no:xdist -o addopts= tests/x.py'

    def test_rewrites_every_pytest_invocation_in_chained_command(self):
        """Each of the 5 chained `uv run pytest tests/` segments gains the flags."""
        cmd = parse_config_command(self.REAL_CONFIG_TEST_COMMAND)
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.raw == self.REAL_CONFIG_TEST_COMMAND

        result = render(serial_pytest(cmd))
        assert result.count('pytest') == 5
        assert result.count("-p no:xdist -o addopts=''") == 5

    def test_non_pytest_command_returned_unchanged(self):
        cmd = parse_config_command('cargo test --workspace')
        assert serial_pytest(cmd) == cmd

    def test_noop_on_opaque(self):
        cmd = parse_config_command('mypy src/')
        assert serial_pytest(cmd) == cmd

    # ── the xdist worker-flag family `-o addopts=` cannot reach (task 5408) ──
    #
    # `serial_pytest` recovers by appending `-p no:xdist -o addopts=`. The
    # `-o addopts=` clears an ADDOPTS-sourced `-n auto` — which is why the
    # five modules that carry the flags in pyproject.toml are unaffected —
    # but it cannot clear a flag already on ARGV, and `-p no:xdist` then
    # UNREGISTERS the option that flag names. MEASURED on this tree against
    # the live scripts leg, with `--dist` correctly bound:
    #
    #   uv run --project shared pytest ... -n auto --dist loadgroup \
    #       -p no:xdist -o addopts= <probe>
    #   pytest: error: unrecognized arguments: -n --dist          (rc=4)
    #
    # So every serial recovery of that leg — verify.py's env-transient
    # re-run, and each flake-confirm re-run — hard-fails on a usage error
    # instead of recovering. Independent of the `--dist` binding defect: this
    # reproduces with the flag bound.
    _XDIST_WORKER_FLAGS = ('-n', '--numprocesses', '--dist', '--maxprocesses')
    _XDIST_ATTACHED_PREFIXES = ('--dist=', '--numprocesses=', '--maxprocesses=')

    @staticmethod
    def _live_scripts_test_command() -> str:
        """The LIVE scripts leg, read from its yaml rather than copied here.

        Same rationale as ``TestSplitAndChainSegmentsLiveConfigDrift``: the
        recovery path runs whatever that config says today, so a copy would
        let the config drift out from under this guard silently.
        """
        return load_config_scalar(SCRIPTS_CONFIG_PATH, 'test_command')

    def _assert_no_xdist_worker_flags(self, rendered: str, *, what: str) -> None:
        tokens = shlex.split(rendered)
        offenders = [
            token
            for token in tokens
            if token in self._XDIST_WORKER_FLAGS
            or token.startswith(self._XDIST_ATTACHED_PREFIXES)
        ]
        assert not offenders, (
            f'{what}: serial recovery left {offenders} on argv. With '
            f'`-p no:xdist` also appended, pytest has unregistered those '
            f'options and exits rc=4 with `unrecognized arguments`. '
            f'`-o addopts=` clears only the ADDOPTS-sourced copy.\n'
            f'rendered: {rendered!r}'
        )

    def test_live_scripts_leg_sheds_its_xdist_flags_on_serial_recovery(self):
        command = self._live_scripts_test_command()
        rendered = render(serial_pytest(parse_config_command(command)))
        self._assert_no_xdist_worker_flags(rendered, what='live scripts leg')
        assert '-p no:xdist' in rendered, rendered
        assert '-o addopts=' in rendered, rendered
        for target in ('tests/scripts/', 'scripts/tests/'):
            assert target in shlex.split(rendered), (
                f'the strip dropped the real target {target!r} — recovery must '
                f'shed the worker flags, not the tests: {rendered!r}'
            )

    def test_a_doubled_worker_flag_is_stripped_in_full(self):
        """verify.py can cap the workers BEFORE forcing serial, giving two `-n`.

        Measured: ``apply_pytest_numprocesses(parsed, '8')`` appends `-n 8`
        to a command whose argv already carries `-n auto`. A strip that
        removes only the first occurrence leaves the identical usage error,
        so this pins that ALL occurrences go.
        """
        parsed = parse_config_command(self._live_scripts_test_command())
        capped = apply_pytest_numprocesses(parsed, '8')
        assert capped.base_flags.count('-n') == 2, (
            f'precondition lost: the ordering this guards against no longer '
            f'produces a doubled -n ({capped.base_flags})'
        )
        self._assert_no_xdist_worker_flags(
            render(serial_pytest(capped)), what='worker cap applied before serial',
        )

    def test_the_strip_preserves_the_already_serial_invariant(self):
        """Shedding `-n` must not re-open the door `_is_serial_forced` closes.

        ``apply_pytest_numprocesses`` consults ``_is_serial_forced`` to stay a
        no-op on an already-serial command, precisely so a recovery re-run
        cannot re-inject the `-n` that `-p no:xdist` has unregistered. That
        keys on `no:xdist`, which the strip leaves alone — asserted here so
        the strip cannot regress it, and true before the strip exists too.
        """
        stripped = serial_pytest(parse_config_command(self._live_scripts_test_command()))
        assert _is_serial_forced(stripped)
        assert apply_pytest_numprocesses(stripped, '8') is stripped, (
            're-injection guard lost: -n came back after the command was '
            'forced serial, which is the rc=4 this whole class is about'
        )

    # Grouped so that this file's real-subprocess probes land on ONE xdist
    # worker rather than competing across workers; it is the only member
    # today, and a future exec probe here joins it rather than adding a
    # second uncoordinated heavyweight. No `uv`-on-PATH skipif: `uv` is a hard
    # dependency of the command under test, so — exactly as `_BASH` above
    # argues for bash — a missing toolchain must fail loudly rather than
    # silently drop the coverage that closes this defect.
    #
    # The mark is the VERIFY CLI BUDGET itself, and NOT a number picked to sit
    # just above the `timeout=` below: a marker is a two-way override, so any
    # value under that budget TIGHTENS the run that gates the merge instead of
    # loosening this slow probe — the inversion the VERIFY_CLI_PER_TEST_TIMEOUT
    # comment block in _orch_helpers.py derives and
    # test_timeout_marker_inversion_guard.py ratchets. The subprocess timeout
    # stays the operative bound, so a hung probe surfaces as a `TimeoutExpired`
    # carrying both streams rather than as an `os._exit()`d xdist worker.
    @pytest.mark.large
    @pytest.mark.xdist_group('verify_cmd_real_pytest')
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_recovered_live_scripts_leg_is_accepted_by_a_real_pytest(self, tmp_path):
        """The proof the structural arms are not just string-shuffling.

        Renders the recovered command and re-targets it at a one-test probe
        file, so what is under test is pytest's ARGUMENT GRAMMAR rather than
        the 5333-test collection the real leg would run. Both streams are
        captured into the failure message: a usage error is written to
        STDERR, and omitting it is how this test would fail misleadingly.

        Measured on this tree: rc=4 before the strip, rc=0 (1 passed) after.
        """
        probe = tmp_path / 'test_probe.py'
        probe.write_text('def test_probe():\n    assert True\n', encoding='utf-8')

        parsed = parse_config_command(self._live_scripts_test_command())
        recovered = dataclasses.replace(serial_pytest(parsed), targets=(str(probe),))
        rendered = render(recovered)

        result = subprocess.run(
            [_BASH, '-c', rendered],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=100,
        )
        assert result.returncode == 0, (
            f'the serial-recovered scripts leg was rejected by pytest '
            f'(rc={result.returncode}), so every env-transient and '
            f'flake-confirm re-run of that leg fails on a usage error '
            f'instead of recovering.\n'
            f'rendered: {rendered!r}\n'
            f'stdout: {result.stdout}\n'
            f'stderr: {result.stderr}'
        )


_XDIST_SAMPLE_VALUES = {
    '-n': '4', '--numprocesses': '4', '--maxprocesses': '2',
    '--max-worker-restart': '3', '--dist': 'loadgroup', '--tx': 'popen',
    '--px': 'x', '--rsyncdir': 'd', '--rsyncignore': 'g',
    '--testrunuid': 'u', '--maxschedchunk': '2',
}


def _xdist_value_option_params():
    return [
        pytest.param(name, _XDIST_SAMPLE_VALUES.get(name, 'v'), id=name)
        for name, takes_value in sorted(xdist_option_surface().items())
        if takes_value
    ]


def _xdist_boolean_option_params():
    return [
        pytest.param(name, id=name)
        for name, takes_value in sorted(xdist_option_surface().items())
        if not takes_value
    ]


def _xdist_argv_spelling_params():
    """Every argv spelling of every xdist option: separate, attached, boolean."""
    params = []
    for name, takes_value in sorted(xdist_option_surface().items()):
        if not takes_value:
            params.append(pytest.param(name, id=name))
            continue
        value = _XDIST_SAMPLE_VALUES.get(name, 'v')
        params.append(pytest.param(f'{name} {value}', id=f'{name}-separate'))
        attached = f'{name}={value}' if name.startswith('--') else f'{name}{value}'
        params.append(pytest.param(attached, id=f'{name}-attached'))
    return params


class TestSerialPytestShedsEveryXdistOption:
    """``serial_pytest`` sheds xdist's WHOLE option surface from argv.

    ``-p no:xdist`` unregisters every option xdist adds, not just the worker
    count, so any xdist option surviving on argv is a hard
    ``unrecognized arguments`` (rc=4) on the recovery run. The option set is
    derived from xdist itself (``xdist_option_surface``), never restated.
    """

    @staticmethod
    def _recover(command: str) -> str:
        return render(serial_pytest(parse_config_command(command)))

    def _assert_shed(self, rendered: str, *, what: str) -> None:
        offenders = xdist_offenders(shlex.split(rendered))
        assert not offenders, (
            f'{what}: serial recovery left xdist option(s) {offenders} on argv; '
            f'with `-p no:xdist` appended pytest exits rc=4 with '
            f'`unrecognized arguments`.\nrendered: {rendered!r}'
        )
        assert '-p no:xdist' in rendered, rendered
        assert parse_config_command(rendered).targets == ('tests/',), (
            f'{what}: `tests/` must stay the ONLY positional target — a value '
            f'stranded by a half-shed flag runs as a phantom target.\n'
            f'rendered: {rendered!r}'
        )

    def test_the_oracle_sees_xdist_s_known_options(self):
        """Non-vacuity: the stub really read xdist's registrations."""
        surface = xdist_option_surface()
        assert surface['-n'] is True
        assert surface['--max-worker-restart'] is True
        assert surface['-d'] is False
        assert surface['--no-loadscope-reorder'] is False

    @pytest.mark.parametrize(('option', 'value'), _xdist_value_option_params())
    def test_separate_token_value_form_is_shed_with_its_value(self, option, value):
        self._assert_shed(
            self._recover(f'uv run pytest {option} {value} tests/'),
            what=f'{option} {value}',
        )

    @pytest.mark.parametrize(('option', 'value'), _xdist_value_option_params())
    def test_attached_form_is_shed_as_one_token(self, option, value):
        attached = f'{option}={value}' if option.startswith('--') else f'{option}{value}'
        self._assert_shed(
            self._recover(f'uv run pytest {attached} tests/'), what=attached,
        )

    @pytest.mark.parametrize('attached', ['-nauto', '-n4'])
    def test_attached_short_worker_count_is_shed(self, attached):
        self._assert_shed(
            self._recover(f'uv run pytest {attached} tests/'), what=attached,
        )

    @pytest.mark.parametrize('option', _xdist_boolean_option_params())
    def test_boolean_form_is_shed_without_eating_the_next_token(self, option):
        rendered = self._recover(f'uv run pytest {option} -q tests/')
        self._assert_shed(rendered, what=option)
        assert '-q' in shlex.split(rendered), (
            f'{option} is boolean, so shedding it must not swallow the '
            f'following `-q`: {rendered!r}'
        )

    @pytest.mark.parametrize('spelling', _xdist_argv_spelling_params())
    def test_a_raw_chain_carrying_any_xdist_option_is_refused_by_identity(self, spelling):
        """No sound raw surgery exists, so the chain is handed back untouched."""
        cmd = parse_config_command(f'pytest {spelling} tests/ && true')
        assert cmd.raw is not None
        assert serial_pytest(cmd) is cmd


_ALL_XDIST_ADDOPTS = ('-n', 'auto', '--dist', 'loadgroup')


class TestSerialPytestReSuppliesGoverningAddopts:
    """``serial_pytest(cmd, ini_addopts)`` re-supplies the governing addopts minus xdist.

    A bare ``-o addopts=`` drops the import mode and marker filter along with
    ``-n auto``, so the recovery run collects and selects a DIFFERENT test set
    from the run it recovers. The caller hands in the governing config's RAW
    addopts tokens; the xdist strip is ``serial_pytest``'s, beside the
    ``-p no:xdist`` that requires it.
    """

    _STRUCTURED = 'uv run --directory orchestrator pytest tests/ --tb=short -q'

    def _recover(self, command: str, ini_addopts=()) -> str:
        return render(serial_pytest(parse_config_command(command), ini_addopts))

    def test_xdist_is_stripped_and_the_rest_is_carried_as_one_token(self):
        tokens = shlex.split(self._recover(self._STRUCTURED, ORCH_SHAPED_ADDOPTS))
        assert tokens[-5:] == ['-p', 'no:xdist', '-o', "addopts=-m 'not warm_lane_bash'", 'tests/']
        assert not xdist_offenders(tokens)

    def test_root_shaped_addopts_are_carried_intact(self):
        tokens = shlex.split(self._recover(self._STRUCTURED, ROOT_SHAPED_ADDOPTS))
        assert addopts_values(tokens) == [shlex.join(ROOT_SHAPED_ADDOPTS)]

    def test_all_xdist_addopts_render_the_historical_blank(self):
        assert self._recover(self._STRUCTURED, _ALL_XDIST_ADDOPTS) == self._recover(self._STRUCTURED)
        assert self._recover('pytest tests/x.py', _ALL_XDIST_ADDOPTS) == (
            'pytest -p no:xdist -o addopts= tests/x.py'
        )

    def test_the_default_is_byte_identical_to_the_historical_recovery(self):
        assert self._recover('pytest tests/x.py') == 'pytest -p no:xdist -o addopts= tests/x.py'
        assert self._recover('cd a && pytest t1 && cd ../b && pytest t2') == (
            "cd a && pytest t1 -p no:xdist -o addopts='' && "
            "cd ../b && pytest t2 -p no:xdist -o addopts=''"
        )

    def test_a_raw_chain_carries_the_value_on_every_invocation(self):
        rendered = self._recover('cd a && pytest t1 && cd ../b && pytest t2', ORCH_SHAPED_ADDOPTS)
        suffix = f' -p no:xdist -o {shlex.quote("addopts=-m " + shlex.quote("not warm_lane_bash"))}'
        assert rendered == f'cd a && pytest t1{suffix} && cd ../b && pytest t2{suffix}'
        tokens = shlex.split(rendered)
        assert addopts_values(tokens) == ["-m 'not warm_lane_bash'"] * 2
        assert not xdist_offenders(tokens)

    def test_a_quoted_chain_operator_chain_carries_the_value_after_the_closing_quote(self):
        rendered = self._recover("pytest -k 'a && b' tests/ && true", ROOT_SHAPED_ADDOPTS)
        tokens = shlex.split(rendered)
        assert tokens[:4] == ['pytest', '-k', 'a && b', 'tests/']
        assert addopts_values(tokens) == [shlex.join(ROOT_SHAPED_ADDOPTS)]
        assert not xdist_offenders(tokens)
        _assert_bash_parses(rendered, what='quoted chain operator with root-shaped addopts')

    @pytest.mark.parametrize(
        'command',
        [
            pytest.param('pytest -n 4 tests/ && true', id='raw-chain-with-argv-worker-flag'),
            pytest.param('cargo test --workspace', id='non-pytest'),
            pytest.param('mypy src/', id='opaque'),
        ],
    )
    def test_refusals_still_return_the_callers_own_command(self, command):
        cmd = parse_config_command(command)
        assert serial_pytest(cmd, ROOT_SHAPED_ADDOPTS) is cmd

    def test_the_rendered_value_survives_a_render_parse_render_round_trip(self):
        """``-o`` is bound at parse time, so later string rewrites compose on top."""
        rendered = self._recover(self._STRUCTURED, ROOT_SHAPED_ADDOPTS)
        assert render(parse_config_command(rendered)) == rendered

        timed = shlex.split(render(with_pytest_timeout(parse_config_command(rendered), 300)))
        assert addopts_values(timed) == [shlex.join(ROOT_SHAPED_ADDOPTS)]
        addopts_at = next(i for i, tok in enumerate(timed) if tok.startswith('addopts='))
        assert timed[addopts_at + 1 : addopts_at + 3] == ['--timeout', '300']

    @pytest.mark.parametrize(
        'command',
        [
            pytest.param('uv run --directory orchestrator pytest tests/', id='structured'),
            pytest.param('cd a && pytest t1 && cd ../b && pytest t2', id='raw-chain'),
        ],
    )
    def test_the_recovered_command_is_serial_forced(self, command):
        recovered = serial_pytest(parse_config_command(command), ORCH_SHAPED_ADDOPTS)
        assert _is_serial_forced(recovered)
        assert apply_pytest_numprocesses(recovered, '8') is recovered

    def test_a_cli_marker_filter_still_follows_the_re_supplied_one(self):
        """pytest prepends addopts to argv and ``-m`` is last-wins, so the CLI ``-m`` wins."""
        tokens = shlex.split(self._recover('uv run pytest -m warm_lane_bash', ORCH_SHAPED_ADDOPTS))
        cli_marker_at = tokens.index('-m')
        assert tokens[cli_marker_at : cli_marker_at + 2] == ['-m', 'warm_lane_bash']
        assert addopts_values(tokens) == ["-m 'not warm_lane_bash'"]


class TestRawRewriteDoesNotSwallowSubshellTerminator:
    """The raw-retained rewrite must append INSIDE a subshell, not after its `)`.

    Task 3478. Both raw-path mutators — ``serial_pytest`` and
    ``apply_pytest_numprocesses`` — share one rewrite closure,
    ``_append_to_raw_pytest_invocations``, whose span regex was then
    ``\\bpytest\\b[^&|;]*``. That character class excluded the chain
    operators ``&``/``|``/``;`` but NOT ``)``, so on a clause like
    ``( [ -d cockpit ] || exit 0; cd cockpit && uv run pytest tests/ )`` the
    match ran PAST the subshell's closing paren and the flags were appended
    after it: ``( ... pytest tests/ ) -p no:xdist``. bash rejected that
    outright with ``syntax error near unexpected token``, so the clause did
    not merely lose its flags — the WHOLE chain became unrunnable.

    This is live today at the shipped defaults, with no knob set, via
    ``serial_pytest``: the committed fleet ``test_command`` contains exactly
    such a cockpit subshell, and ``serial_pytest`` drives both the
    env-transient recovery re-run and the flaky-scoped isolated re-run. So
    the two safety nets that exist to rescue a verify currently hand bash a
    syntax error on this repo's own configured chain.

    ``bash -n`` (parse only, never execute) is the assertion of record here:
    a substring check on flag placement would pass for several wrong
    renderings, whereas syntactic validity is the property that actually
    broke.
    """

    COCKPIT_SUBSHELL = (
        '( [ -d cockpit ] || exit 0; cd cockpit && uv run pytest tests/ --timeout=300 )'
    )

    @staticmethod
    def _assert_valid_bash(rendered: str) -> None:
        """Fail with the rendered command when bash cannot even PARSE it."""
        import subprocess

        result = subprocess.run(
            ['bash', '-n', '-c', rendered], capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, (
            f'rendered command is not valid bash:\n{rendered}\n{result.stderr}'
        )

    def test_dash_n_lands_inside_the_subshell_not_after_its_paren(self):
        rendered = render(
            apply_pytest_numprocesses(parse_config_command(self.COCKPIT_SUBSHELL), '4'),
        )
        self._assert_valid_bash(rendered)
        assert rendered.endswith(')'), f'the subshell must still close last: {rendered}'
        assert '-n 4 )' in rendered or '-n 4)' in rendered

    def test_serial_flags_land_inside_the_subshell_not_after_its_paren(self):
        rendered = render(serial_pytest(parse_config_command(self.COCKPIT_SUBSHELL)))
        self._assert_valid_bash(rendered)
        assert rendered.endswith(')'), f'the subshell must still close last: {rendered}'
        assert 'no:xdist' in rendered

    def test_committed_fleet_chain_survives_serial_recovery_as_valid_bash(self):
        """The live-today regression: default config, no knob, recovery path.

        Read from the committed YAML rather than hand-copied so this cannot
        drift from the chain the fleet actually runs.
        """
        fleet = load_config_scalar(DF_CONFIG_PATH, 'test_command')
        self._assert_valid_bash(render(serial_pytest(parse_config_command(fleet))))

    def test_committed_fleet_chain_survives_a_numeric_dash_n_cap_as_valid_bash(self):
        fleet = load_config_scalar(DF_CONFIG_PATH, 'test_command')
        self._assert_valid_bash(
            render(apply_pytest_numprocesses(parse_config_command(fleet), '4')),
        )

    def test_nested_subshells_keep_every_terminator_after_the_flags(self):
        nested = '( ( cd a && uv run pytest tests/ ) )'
        rendered = render(apply_pytest_numprocesses(parse_config_command(nested), '4'))
        self._assert_valid_bash(rendered)
        assert rendered.rstrip().endswith(')')
        assert rendered.count(')') == 2

    def test_a_balanced_paren_inside_an_argument_is_not_peeled(self):
        """Guard against over-correcting: only an UNBALANCED trailing `)` moves.

        ``-k 'test_a and (b or c)'`` ends in a paren that belongs to the
        argument, not to a subshell. Peeling it — or ending the span at a
        paren, the other tempting fix — would splice the flags into the
        middle of the ``-k`` expression. The suffix belongs at the END here.
        """
        expr = "uv run pytest tests/ -k 'test_a and (b or c)'"
        rendered = render(apply_pytest_numprocesses(parse_config_command(expr), '4'))
        self._assert_valid_bash(rendered)
        assert "'test_a and (b or c)'" in rendered, (
            f'the -k expression must survive intact: {rendered}'
        )

# Module level (not class level) so the cross-product comprehension below
# can see both names from its nested `for` clause — a comprehension nested
# inside a class body cannot see other class-body names except through the
# OUTERMOST iterable, so this table lives here instead of as class attributes.
#
# The two raw-chain mutators sharing `_append_to_raw_pytest_invocations`,
# each with its own suffix. Kept separate from
# `TestSubshellClauseIntegrity.test_cockpit_subshell_stays_parseable`'s own
# inline parametrize list (which additionally carries a `corrupt_marker` per
# row) rather than unifying the two, to avoid touching that already-passing
# test for an unrelated finding.
_SUBSHELL_MUTATORS = [
    ('serial', lambda cmd: serial_pytest(cmd), " -p no:xdist -o addopts=''"),
    ('numprocesses', lambda cmd: apply_pytest_numprocesses(cmd, '4'), ' -n 4'),
]

# (case_label, raw, expected_template) — `{suffix}` in the template is
# substituted per mutator in `_SUBSHELL_MUTATORS` above. Every `raw` must
# force the raw-chain (`_append_to_raw_pytest_invocations`) appender
# path this task changes, i.e. `cmd.raw is not None` — verified by the test
# itself rather than assumed, since a bare `cd x && ` prefix does NOT do
# that for the first two cases (measured: `_parse_single_segment` peels off
# exactly that "leading cd &&" structured form, after which no chain
# operator remains), whereas appending `&& true` does force the chain path.
_PAREN_PRESERVING_CASES = [
    (
        'keyword-expression',
        'pytest -k "not (slow or integration)" tests/ && true',
        'pytest -k "not (slow or integration)" tests/{suffix} && true',
    ),
    (
        'command-substitution',
        'pytest $(cat args.txt) tests/ && true',
        'pytest $(cat args.txt) tests/{suffix} && true',
    ),
    (
        'no-space-before-paren',
        '(cd x && pytest tests/)',
        '(cd x && pytest tests/{suffix})',
    ),
    (
        # A ')' at depth 0 INSIDE a quoted -k expression — not a subshell
        # closer. Regression pin for the finding recorded in
        # `_split_at_unbalanced_close`'s docstring: a quote-BLIND scanner
        # mistakes this for an unbalanced close and splices the recovery
        # flags inside the quotes, orphaning `tests/` outside the
        # invocation — `bash -n` still exits 0, i.e. a SILENT wrong-tests-run
        # rather than the loud syntax error this whole task exists to fix.
        'quoted-close-paren',
        'pytest -k "a)" tests/ && true',
        'pytest -k "a)" tests/{suffix} && true',
    ),
    (
        # The MIRROR of quoted-close-paren, and the case that decided the
        # task 3650 / task 3478 merge. A quoted '(' is not a structural open,
        # so the subshell's ')' here IS unbalanced and must be peeled. A
        # quote-blind counter (task 3478's competing fix scored
        # `count(')') > count('(')` over the whole span) sees this span as
        # balanced, never peels, and leaves `... tests/ ) -n 4` — the very
        # bash syntax error both tasks set out to fix, silently unrepaired.
        # quoted-close-paren alone cannot catch that direction: it pins a
        # quoted ')' being wrongly treated AS a closer, not a quoted '('
        # masking a real one.
        'quoted-open-paren',
        '( cd x && pytest -k "foo(" tests/ )',
        '( cd x && pytest -k "foo(" tests/{suffix} )',
    ),
    (
        # Two independently-parenthesised pytest invocations in one chain —
        # the appender rewrites each span independently, so both must land
        # inside their OWN parens, not just the first.
        'two-subshells',
        '( cd a && pytest t1 ) && ( cd b && pytest t2 )',
        '( cd a && pytest t1{suffix} ) && ( cd b && pytest t2{suffix} )',
    ),
]

_PAREN_PRESERVING_PARAMS = [
    pytest.param(
        mutate,
        raw,
        template.format(suffix=suffix),
        id=f'{mutator_label}-{case_label}',
    )
    for mutator_label, mutate, suffix in _SUBSHELL_MUTATORS
    for case_label, raw, template in _PAREN_PRESERVING_CASES
]

# (case_label, raw, corrupt_prefix, expected_template) — raw-retained pytest
# chains (`cmd.raw is not None`, asserted per case rather than assumed) whose
# chain operator `&&`/`|`/`;` sits INSIDE a quoted `-k`/`--deselect` argument,
# or is backslash-escaped (`x\;y`), the third POSIX quoting form.
#
# `corrupt_prefix` is the measured splice point of the retired quote-blind
# `\bpytest\b[^&|;]*` span (rstripped). `corrupt_prefix + suffix` is the exact
# corrupt substring that scanner produced (`pytest -k 'a -n 4`, or
# `pytest --deselect x\ -n 4;y`), so the negative assertion below names the
# real defect rather than a generic "flags appeared somewhere". `{suffix}` in
# `expected_template` is substituted per mutator, as `_PAREN_PRESERVING_CASES`
# does.
_QUOTED_CHAIN_OPERATOR_CASES = [
    (
        'quoted-and-single',
        "pytest -k 'a && b' tests/ && true",
        "pytest -k 'a",
        "pytest -k 'a && b' tests/{suffix} && true",
    ),
    (
        'quoted-and-double',
        'pytest -k "a && b" tests/ && true',
        'pytest -k "a',
        'pytest -k "a && b" tests/{suffix} && true',
    ),
    (
        'quoted-pipe',
        "pytest -k 'a | b' tests/ && true",
        "pytest -k 'a",
        "pytest -k 'a | b' tests/{suffix} && true",
    ),
    (
        'quoted-semicolon',
        "pytest --deselect 'x;y' tests/ && true",
        "pytest --deselect 'x",
        "pytest --deselect 'x;y' tests/{suffix} && true",
    ),
    (
        'uv-run-prefix',
        "uv run pytest -k 'a && b' tests/ && true",
        "pytest -k 'a",
        "uv run pytest -k 'a && b' tests/{suffix} && true",
    ),
    (
        'inside-subshell',
        "( cd x && pytest -k 'a && b' tests/ )",
        "pytest -k 'a",
        "( cd x && pytest -k 'a && b' tests/{suffix} )",
    ),
    (
        'two-invocations',
        "pytest -k 'a && b' t1/ && pytest t2/",
        "pytest -k 'a",
        "pytest -k 'a && b' t1/{suffix} && pytest t2/{suffix}",
    ),
    (
        'escaped-semicolon',
        'pytest --deselect x\\;y tests/ && true',
        'pytest --deselect x\\',
        'pytest --deselect x\\;y tests/{suffix} && true',
    ),
]

_QUOTED_CHAIN_OPERATOR_PARAMS = [
    pytest.param(
        mutate,
        raw,
        f'{corrupt_prefix}{suffix}',
        template.format(suffix=suffix),
        id=f'{mutator_label}-{case_label}',
    )
    for mutator_label, mutate, suffix in _SUBSHELL_MUTATORS
    for case_label, raw, corrupt_prefix, template in _QUOTED_CHAIN_OPERATOR_CASES
]

# (case_label, raw, expected_template) — task 4121 amendment. The word
# `pytest` inside ANOTHER command's quoted argument (the second one in
# 'pytest tests/ && echo "pytest done"') is not an invocation:
# `_pytest_invocation_spans` skips a token that starts inside quotes.
#
# These chains' REAL invocation is a perfectly clean, spliceable span, so
# refusing here would disable serial recovery (and the `-n` cap, which refuses
# identically) for a command that never had the defect. `{suffix}` is
# substituted per mutator, exactly as `_PAREN_PRESERVING_CASES` does; the
# quoted `pytest` word must come back BYTE-identical, which also pins that the
# appender no longer appends junk args to the unrelated `echo` (the pre-4121
# collateral damage).
_FALSE_MATCH_CASES = [
    (
        'quoted-pytest-word-after',
        'pytest tests/ && echo "pytest done"',
        'pytest tests/{suffix} && echo "pytest done"',
    ),
    (
        'quoted-pytest-word-before',
        'echo "running pytest" && pytest tests/',
        'echo "running pytest" && pytest tests/{suffix}',
    ),
    (
        'quoted-pytest-word-mid-chain',
        'pytest tests/ && echo "all pytest suites ok" && ruff check src/',
        'pytest tests/{suffix} && echo "all pytest suites ok" && ruff check src/',
    ),
]

_FALSE_MATCH_PARAMS = [
    pytest.param(
        mutate,
        raw,
        template.format(suffix=suffix),
        id=f'{mutator_label}-{case_label}',
    )
    for mutator_label, mutate, suffix in _SUBSHELL_MUTATORS
    for case_label, raw, template in _FALSE_MATCH_CASES
]


class TestSubshellClauseIntegrity:
    """A mutator that appends flags to a raw-retained pytest chain must place

    them INSIDE the pytest invocation's own arguments — never after a
    subshell-closing ``)`` — so the rewritten chain is still a parseable
    shell command. Regression coverage for task 3650: the committed fleet
    ``test_command``'s cockpit clause (``dark-factory-orchestrator.yaml``'s
    ``( [ -d cockpit ] || exit 0; cd cockpit && uv run pytest tests/
    --timeout=300 )``) was corrupted by both raw-chain mutators into
    ``... --timeout=300 ) -p no:xdist ...`` / ``... --timeout=300 ) -n 4
    ...`` — a bash syntax error (``bash -n`` exit 2) on the ENV_TRANSIENT
    verify recovery path (verify.py:4945-4956).
    """

    # The cockpit clause's fixed portion, shared by both parametrized cases —
    # only the appended suffix (and its position relative to the closing
    # ')') differs between serial_pytest and apply_pytest_numprocesses.
    _COCKPIT_CLAUSE_PREFIX = (
        '( [ -d cockpit ] || exit 0; cd cockpit && uv run pytest tests/ --timeout=300'
    )

    @pytest.mark.parametrize(
        ('label', 'mutate', 'suffix', 'corrupt_marker'),
        [
            (
                'serial',
                lambda cmd: serial_pytest(cmd),
                " -p no:xdist -o addopts=''",
                ') -p no:xdist',
            ),
            (
                'numprocesses',
                lambda cmd: apply_pytest_numprocesses(cmd, '4'),
                ' -n 4',
                ') -n 4',
            ),
        ],
        ids=['serial', 'numprocesses'],
    )
    def test_cockpit_subshell_stays_parseable(self, label, mutate, suffix, corrupt_marker):
        cmd = parse_config_command(ROOT_TEST_COMMAND)
        # Guards that this fixture still exercises the raw-retained (chain)
        # branch rather than silently drifting to the structured branch,
        # which would make the rest of this test vacuous.
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.raw is not None

        result = render(mutate(cmd))
        _assert_bash_parses(result, what=f'{label} on ROOT_TEST_COMMAND')

        # The suffix must land INSIDE the subshell, before its closing ')' —
        # anchored on an exact substring of the repaired cockpit clause, not
        # a loose `in` check on the flags alone, so this distinguishes
        # "flags present somewhere" from "flags in the right place".
        repaired_clause = f'{self._COCKPIT_CLAUSE_PREFIX}{suffix} )'
        assert repaired_clause in result, (
            f"{label}: expected the cockpit clause's flags before its "
            f'closing paren, got: {result!r}'
        )
        assert corrupt_marker not in result, (
            f'{label}: flags leaked after the subshell close: {result!r}'
        )

    def test_segmented_execution_path_is_also_repaired(self):
        """GROUP A: the EXECUTION-layer splitter must not resurrect the bug.

        RED at baseline for the same reason as
        ``test_cockpit_subshell_stays_parseable`` above: at baseline
        ``split_and_chain_segments`` still returns every segment (it has no
        reason to refuse — the chain itself is well-formed `&&`-separated
        shell, just one segment's *content* happens to be unparseable), with
        the cockpit segment individually failing ``bash -n``. So segmenting
        the recovered command does NOT rescue this bug — both the
        single-string and the segmented execution paths were broken, and
        both must be fixed by the one shared-appender change (GREEN after
        step-2, since ``split_and_chain_segments`` itself is untouched).
        """
        recovered = render(serial_pytest(parse_config_command(ROOT_TEST_COMMAND)))
        segments = split_and_chain_segments(recovered)
        assert segments is not None
        assert len(segments) == len(_EXPECTED_ROOT_TEST_SEGMENTS)
        for segment in segments:
            _assert_bash_parses(segment.command, what=f'segment {segment.label!r}')

    # GROUP B — differentiator guards for the rejected alternative fix
    # (widening the retired quote-blind `\bpytest\b[^&|;]*` span's excluded
    # character class to `[^&|;)]*`). `bash -n` alone cannot distinguish the two candidate
    # fixes on the keyword-expression and command-substitution cases below:
    # the widened-class output ALSO exits 0 while having spliced the
    # recovery flags into the middle of a `-k` keyword expression or a
    # `$(...)` command substitution — see `_PYTEST_TOKEN_RE`'s comment
    # and the recorded design decision. Only the exact rendered string tells
    # the two fixes apart, which is why both assertions are required here,
    # not `bash -n` alone.
    #
    # Given bare, the keyword-expression and command-substitution inputs
    # parse to a single STRUCTURED pytest command (measured: `cmd.raw is
    # None`), which would exercise the `base_flags` branch rather than the
    # raw-chain branch this task changes — a vacuous test. A leading
    # `cd x && ` prefix does NOT force raw retention here (measured): it is
    # exactly the one recognised "leading cd &&" structured form
    # `_parse_single_segment` peels off (verify_cmd.py:978), after which no
    # chain operator remains. Appending `&& true` instead genuinely forces
    # the multi-segment chain path (measured: `cmd.raw is not None` for
    # every case in `_PAREN_PRESERVING_CASES`).
    #
    # The no-space-before-paren, quoted-close-paren and two-subshells cases
    # are NOT differentiators the way the first two are — all three are
    # green under BOTH candidate fixes (or, for quoted-close-paren, are
    # exactly the NEW regression the quote-blind first cut of this fix
    # introduced — see `_split_at_unbalanced_close`'s docstring). They earn
    # their place here anyway as coverage of those shapes for the real
    # (quote-aware, paren-depth) fix.
    #
    # Parametrized over BOTH raw-chain mutators (not just `serial_pytest`):
    # `apply_pytest_numprocesses`'s `-n 4` suffix has different splicing
    # consequences than `serial_pytest`'s multi-flag suffix, and shares the
    # same appender, so a placement regression scoped to only one of them
    # would otherwise slip past this suite.
    @pytest.mark.parametrize(('mutate', 'raw', 'expected'), _PAREN_PRESERVING_PARAMS)
    def test_pytest_invocations_own_parens_are_preserved(self, mutate, raw, expected):
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.PYTEST
        # Else the raw-chain path this task changes isn't exercised.
        assert cmd.raw is not None

        result = render(mutate(cmd))
        _assert_bash_parses(result, what=raw)
        assert result == expected


class TestQuotedChainOperatorSpansArePlaced:
    """A chain operator inside a quoted argument does not end the pytest span.

    Task 4121 made the raw-chain appender REFUSE these chains, because the
    span scanner was quote-blind and stopped at the ``&&`` inside ``-k 'a &&
    b'``. Task 4178 made the scanner quote-aware, so the span now reaches the
    real chain operator and the recovery flags land after the closing quote.
    """

    @pytest.mark.parametrize(
        ('mutate', 'raw', 'corrupt_marker', 'expected'), _QUOTED_CHAIN_OPERATOR_PARAMS
    )
    def test_flags_land_after_the_closing_quote(self, mutate, raw, corrupt_marker, expected):
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.PYTEST
        # Else the raw-chain appender is not exercised.
        assert cmd.raw is not None

        result = render(mutate(cmd))
        # Named first so a regression reports the actual corrupt shape rather
        # than a whole-string diff.
        assert corrupt_marker not in result, (
            f'recovery flags spliced into a quoted argument: {result!r}'
        )
        assert result == expected
        _assert_bash_parses(result, what=raw)

    @pytest.mark.parametrize(
        ('label', 'mutate', 'suffix'),
        _SUBSHELL_MUTATORS,
        ids=[label for label, _mutate, _suffix in _SUBSHELL_MUTATORS],
    )
    def test_every_invocation_in_a_quoted_chain_is_flagged(self, label, mutate, suffix):
        """Both invocations, never just the clean one.

        ``_is_serial_forced`` is a plain ``'no:xdist' in cmd.raw`` substring
        test, so a half-flagged chain would still report as fully serial and
        suppress a later ``-n`` injection on a command that is not serial.
        """
        raw = "pytest -k 'a && b' t1/ && pytest t2/"
        cmd = parse_config_command(raw)
        assert cmd.raw is not None

        result = render(mutate(cmd))
        assert result == f"pytest -k 'a && b' t1/{suffix} && pytest t2/{suffix}", (
            f'{label}: {result!r}'
        )

    @pytest.mark.parametrize(
        'raw',
        [case[1] for case in _QUOTED_CHAIN_OPERATOR_CASES],
        ids=[case[0] for case in _QUOTED_CHAIN_OPERATOR_CASES],
    )
    def test_a_quoted_chain_serial_rewrite_is_reported_as_serial(self, raw):
        cmd = parse_config_command(raw)
        assert cmd.raw is not None
        assert _is_serial_forced(serial_pytest(cmd)) is True

    def test_split_refuses_a_span_that_ends_mid_quote(self):
        """The unit-level pin on the discarded flag itself.

        ``None`` means refuse — the convention ``_scan_and_chain(strict=True)``
        already uses for this same ``unterminated`` flag.
        """
        assert _split_at_unbalanced_close("pytest -k 'a ") is None

    @pytest.mark.parametrize(
        ('segment', 'expected'),
        [
            ('pytest -k "a)" tests/ ', ('pytest -k "a)" tests/ ', '')),
            ('pytest tests/ )', ('pytest tests/ ', ')')),
        ],
        ids=['quoted-close-paren', 'subshell-closer'],
    )
    def test_split_still_returns_two_tuples_for_balanced_spans(self, segment, expected):
        """The refusal must not swallow the existing split contract."""
        assert _split_at_unbalanced_close(segment) == expected

    @pytest.mark.parametrize(
        'raw',
        [
            ROOT_TEST_COMMAND,
            *[case[1] for case in _PAREN_PRESERVING_CASES],
        ],
        ids=['ROOT_TEST_COMMAND', *[case[0] for case in _PAREN_PRESERVING_CASES]],
    )
    def test_the_green_corpus_is_not_newly_refused(self, raw):
        """The over-refusal guard, and the reason it reads the live YAML below.

        A refusal that fires too widely silently disables serial recovery
        fleet-wide — the same class of silent capability loss this task is
        fixing, just in the other direction. Every command here was measured
        to produce ZERO unterminated spans, so none of them may change
        behaviour: notably ``-k "a)"`` and ``-k "foo("`` from
        ``_PAREN_PRESERVING_CASES``, whose quotes ARE closed.
        """
        assert _has_unspliceable_pytest_invocation(raw) is False

    @pytest.mark.parametrize(('mutate', 'raw', 'expected'), _FALSE_MATCH_PARAMS)
    def test_a_quoted_pytest_word_elsewhere_does_not_refuse_the_real_invocation(
        self, mutate, raw, expected
    ):
        """The word ``pytest`` in another command's quotes — the over-refusal guard.

        A span started there would be "unterminated" only because it began
        mid-string. Treating it as an unspliceable INVOCATION would refuse a
        chain whose real invocation is a clean, spliceable span — silently
        disabling serial recovery and the ``-n`` cap for a command that never
        had the defect (the first cut of task 4121 did exactly that; see
        ``_pytest_invocation_spans``).

        Asserts both halves: the real invocation DOES get its flags, and the
        quoted ``pytest`` word comes back BYTE-identical — which also pins
        that the appender no longer appends junk arguments to the unrelated
        ``echo``, the collateral damage of the pre-refusal behaviour.
        """
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.raw is not None
        assert _unspliceable_pytest_spans(raw) == []

        result = render(mutate(cmd))
        assert result == expected
        _assert_bash_parses(result, what=raw)

    def test_the_live_fleet_test_command_is_not_newly_refused(self):
        """Read from the committed YAML, not a hand-copied literal.

        A future config edit that would newly trip the refusal (and so
        silently disable serial recovery for the whole fleet) must fail this
        suite rather than drift past it — the same drift-gate rationale
        ``_verify_config_corpus`` exists for.
        """
        assert (
            _has_unspliceable_pytest_invocation(load_config_scalar(DF_CONFIG_PATH, 'test_command'))
            is False
        )

    @pytest.mark.parametrize(
        ('mutate', 'raw', '_corrupt_marker', 'expected'), _QUOTED_CHAIN_OPERATOR_PARAMS
    )
    def test_a_placed_rewrite_is_a_new_command_carrying_the_flags(
        self, mutate, raw, _corrupt_marker, expected
    ):
        """Not the caller's own object: verify.py's ``is`` guard must not fire.

        ``_serial_pytest_str`` and ``_with_pytest_numprocesses_str`` hand back
        the ORIGINAL string whenever the mutator returns *cmd* itself, so an
        identity no-op here would silently drop the flags the render shows.
        Parametrized off the same list as the placement test above, so the
        two cannot drift in ids or filtering.
        """
        cmd = parse_config_command(raw)
        assert cmd.raw is not None

        result = mutate(cmd)
        assert result is not cmd
        assert render(result) == expected

    @pytest.mark.parametrize(
        ('mutate', 'suffix'),
        [
            pytest.param(mutate, suffix, id=label)
            for label, mutate, suffix in _SUBSHELL_MUTATORS
        ],
    )
    def test_the_identity_noop_does_not_over_fire(self, mutate, suffix):
        """A lazy ``return cmd`` in every raw branch must NOT pass.

        ``_PAREN_PRESERVING_CASES``' keyword-expression row is a raw-retained
        chain measured to produce ZERO unterminated spans, so it must still
        be rewritten — a new object, with the flags actually present.
        """
        raw = 'pytest -k "not (slow or integration)" tests/ && true'
        cmd = parse_config_command(raw)
        assert cmd.raw is not None

        result = mutate(cmd)
        assert result is not cmd
        assert render(result) == f'pytest -k "not (slow or integration)" tests/{suffix} && true'


class TestOneSpanPerChainSegment:
    """A second ``pytest`` token inside one chain segment is not a second span.

    The retired ``\\bpytest\\b[^&|;]*`` regex got non-overlap for free:
    ``re.finditer``'s greedy match swallowed any later ``pytest`` token in
    the same segment. A hand-rolled scan has to reproduce that explicitly.
    """

    @pytest.mark.parametrize(
        ('mutate', 'suffix', 'raw', 'expected'),
        [
            pytest.param(mutate, suffix, raw, template.format(suffix=suffix), id=f'{label}-{case}')
            for label, mutate, suffix in _SUBSHELL_MUTATORS
            for case, raw, template in [
                ('repeated-word', 'pytest a pytest b && true', 'pytest a pytest b{suffix} && true'),
                (
                    'word-in-a-path',
                    'pytest tests/ --rootdir=/x/pytest && true',
                    'pytest tests/ --rootdir=/x/pytest{suffix} && true',
                ),
            ]
        ],
    )
    def test_a_second_pytest_token_in_one_segment_is_not_flagged_twice(
        self, mutate, suffix, raw, expected
    ):
        cmd = parse_config_command(raw)
        assert cmd.raw is not None

        result = render(mutate(cmd))
        assert result.count(suffix) == 1, f'suffix appended more than once: {result!r}'
        assert result == expected
        _assert_bash_parses(result, what=raw)

    @pytest.mark.parametrize(
        'raw',
        [
            "pytest -k 'a && b tests/",
            "pytest -k 'a tests/",
            "pytest tests/ && pytest -k 'a b",
            "( cd x && pytest -k 'a b )",
        ],
    )
    def test_an_unterminated_command_never_reaches_the_raw_appender(self, raw):
        """Characterization, green since the quote-aware scan landed.

        Under that scan a span can end inside an open quote only by running
        to end of string, so *raw* itself ends inside the quote. ``shlex``
        refuses such a raw, it parses OPAQUE, and both mutators no-op on the
        tool guard: the appender's own refusal is defence in depth.
        """
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.OPAQUE
        for _label, mutate, _suffix in _SUBSHELL_MUTATORS:
            assert mutate(cmd) is cmd

    def test_the_appender_refusal_contract_survives_for_an_unterminated_raw(self):
        """The True-side twin of ``test_the_green_corpus_is_not_newly_refused``."""
        assert _has_unspliceable_pytest_invocation("pytest -k 'a && b tests/") is True


class TestSeparateTokenValueFlagBinding:
    """A pytest separate-token value flag (-k/-m/-p/-o/-n/...) must bind to its

    following value at PARSE time, as an adjacent ``(flag, value)`` pair
    inside ``base_flags`` — not be severed by the naive dash-prefix split,
    which strands the value in ``targets``. Because every ``base_flags``
    mutator (``apply_pytest_numprocesses``, ``serial_pytest``,
    ``with_junitxml``) appends to the END of ``base_flags``, a bound
    contiguous pair can never have a later flag inserted between it and its
    value (task 2727).

    Mirrors TestSerialPytest's and
    test_verify_admission_pytest_n.py::TestApplyPytestNumprocesses's
    parse -> mutate -> render -> assert style.
    """

    @pytest.mark.parametrize(
        ('flag', 'value'),
        [
            ('-k', 'foo'),
            ('-m', 'slow'),
            ('-p', 'no:cacheprovider'),
            ('-o', 'addopts='),
            ('-n', '4'),
            # The xdist worker-flag family (task 5408). `--dist` is confirmed
            # value-taking by pytest's own diagnostic, measured on this tree:
            # `pytest: error: argument --dist: expected one argument`.
            # `--numprocesses`/`--maxprocesses` are xdist's long spellings for
            # the worker count and its cap, listed with `--dist` because a set
            # that binds `-n` but not `-n`'s own long spelling is the same
            # latent defect one config rename away.
            ('--dist', 'loadgroup'),
            ('--numprocesses', '4'),
            ('--maxprocesses', '4'),
            # The two flags THIS MODULE ITSELF emits (task 5580).
            # ``with_pytest_timeout`` appends ``--timeout <secs>`` and
            # ``with_junitxml`` appends ``--junitxml <path>``, and neither was
            # bound — so a command carrying one, re-parsed at the next rewrite
            # site, stranded the flag and admitted its value as a TEST TARGET.
            ('--timeout', '300'),
            ('--junitxml', '/tmp/j.xml'),
        ],
    )
    def test_value_flag_binds_to_following_token_at_parse_time(self, flag, value):
        cmd = parse_config_command(f'pytest {flag} {value} tests/')
        assert cmd.base_flags == (flag, value)
        assert cmd.targets == ('tests/',)

    def test_round_trip_preserved(self):
        """The pre-existing coincidental round-trip must still hold post-fix."""
        raw = 'pytest -k foo tests/'
        cmd = parse_config_command(raw)
        assert shlex.split(render(cmd)) == shlex.split(raw)

    @pytest.mark.parametrize('flag', ['-k', '-m', '-p'])
    def test_apply_pytest_numprocesses_does_not_split_bound_value_flag(self, flag):
        """Acceptance regression: appending `-n 16` must never land between a

        bound value flag and its value (on main this renders
        `pytest -k -n 16 foo tests/` — the flag consumes -n and the value
        becomes a misplaced positional).
        """
        cmd = parse_config_command(f'pytest {flag} VAL tests/')
        rendered = render(apply_pytest_numprocesses(cmd, '16'))
        tokens = shlex.split(rendered)
        assert tokens[tokens.index(flag) + 1] == 'VAL'
        assert tokens[tokens.index('-n') + 1] == '16'
        assert f'{flag} -n' not in rendered, f'flag/value split corruption in {rendered!r}'

    @pytest.mark.parametrize(
        ('flag', 'value'),
        [
            ('-n', 'auto'),
            ('--dist', 'loadgroup'),
            ('--numprocesses', '4'),
            ('--maxprocesses', '4'),
        ],
    )
    def test_xdist_worker_flag_pair_survives_a_later_base_flags_append(self, flag, value):
        """The contiguity pinned above must still hold AFTER a base_flags append.

        Parse-time binding is only worth having because every mutator appends
        to the END of ``base_flags``. An UNLISTED value flag is not bound, so
        its value is stranded in ``targets`` and the append lands where the
        value should be. Measured on this tree for the live ``scripts``
        test_command before task 5408 listed the family::

            render(with_junitxml(parsed, '/tmp/j.xml'))
            # ... -n auto --dist --junitxml /tmp/j.xml ... loadgroup
            # pytest: error: argument --dist: expected one argument   (rc=4)

        That is the MERGE GATE's own path, not a hypothetical one:
        ``verify.py`` injects ``--junitxml`` whenever a junit path is computed
        (role ``merge`` with ``merge_verify_breadth`` ``full``). ``-n auto``
        is carried as the control — it was already bound, and its staying
        green is what localises a failure here to the newly listed spellings.
        """
        cmd = parse_config_command(f'pytest {flag} {value} tests/x.py')
        rendered = render(with_junitxml(cmd, '/tmp/j.xml'))
        tokens = shlex.split(rendered)
        assert tokens[tokens.index(flag) + 1] == value, (
            f'{flag} lost its value to the --junitxml append in {rendered!r}; '
            f'{flag} is not bound by _PYTEST_VALUE_FLAGS, so {value!r} was '
            f'classified as a test target instead of as the flag value.'
        )
        assert value not in cmd.targets, (
            f'{value!r} is {flag}\'s value, not a test target, but it was '
            f'admitted as one: targets={cmd.targets}'
        )

    def test_self_emitted_value_flag_pair_survives_the_next_rewrite(self):
        """The same defect, but for the two flags this module ITSELF emits.

        The sibling above reproduces it for a flag an OPERATOR wrote into a
        config. This one needs no config at all: it replays the merge gate's
        own production sequence, where every token comes from this module.
        ``confirm_isolated_rerun_verdict`` builds the isolated re-run as a
        STRING (scope -> serial -> ``--timeout``), and ``run_verification``
        then RE-PARSES that string to append ``--junitxml`` (role ``merge``
        with ``merge_verify_breadth`` ``full``). So ``with_pytest_timeout``'s
        own output is fed straight back through the parser — and
        ``_PYTEST_VALUE_FLAGS`` bound neither flag.

        MEASURED on this tree before task 5580 (the exact argv the merge gate
        ran, 350 times)::

            pytest -p no:xdist -o addopts= --timeout --junitxml <path> 300 <node>
            pytest: error: argument --timeout: expected one argument   (rc=4)

        ``300`` is not a test target and ``<path>`` is not the timeout.
        """
        node_id = 'orchestrator/tests/test_x.py::test_y'
        scoped = with_pytest_timeout(
            serial_pytest(
                scope_to(
                    parse_config_command('uv run --project orchestrator pytest'),
                    [node_id],
                ),
            ),
            300,
        )
        reparsed = parse_config_command(render(scoped))
        rendered = render(with_junitxml(reparsed, '/tmp/j.xml'))
        tokens = shlex.split(rendered)

        assert tokens[tokens.index('--timeout') + 1] == '300', (
            f'--timeout lost its value to the --junitxml append in '
            f'{rendered!r}; this module emits --timeout but does not bind '
            f'it, so 300 was re-parsed as a test target.'
        )
        assert tokens[tokens.index('--junitxml') + 1] == '/tmp/j.xml'
        assert '300' not in reparsed.targets, (
            f"300 is --timeout's value, not a test target, but it was "
            f'admitted as one: targets={reparsed.targets}'
        )
        assert reparsed.targets == (node_id,)

    def test_serial_pytest_does_not_split_bound_value_flag(self):
        """Acceptance regression: serial_pytest's appended `-p no:xdist -o

        addopts=` must never land between `-k` and its value `foo`.
        """
        cmd = parse_config_command('pytest -k foo tests/')
        rendered = render(serial_pytest(cmd))
        tokens = shlex.split(rendered)
        assert tokens[tokens.index('-k') + 1] == 'foo'

    @pytest.mark.parametrize('flag', ['-k', '-m', '-p', '-o', '-n'])
    def test_trailing_value_flag_falls_back_to_bare_flag(self, flag):
        """A listed value flag with no following token (e.g. the expression

        omitted from `pytest tests/ -k`) must not index past the end of
        `rest` — _split_pytest_args's `i + 1 < n` guard falls it back to the
        bare-flag classification rather than raising IndexError (see
        _split_pytest_args's docstring). This is the one input shape the fix
        does NOT fully protect against a later base_flags append corrupting
        the command (e.g. a subsequent apply_pytest_numprocesses would still
        render `pytest -k -n 16`, where pytest's -k would swallow -n) — that
        is malformed input the fix does not claim to guard against.
        """
        cmd = parse_config_command(f'pytest tests/ {flag}')
        assert flag in cmd.base_flags
        assert cmd.targets == ('tests/',)

    @pytest.mark.parametrize(
        'token',
        [
            '--maxfail=2',
            '-n=4',
            '--override-ini=addopts=',
        ],
    )
    def test_attached_value_form_does_not_consume_following_token(self, token):
        """A single-token `--flag=value` form is a distinct grammar branch

        from a separate-token value flag: it is NOT a member of
        _PYTEST_VALUE_FLAGS (which lists only separate-token value flags),
        so it correctly falls to the `tok.startswith('-')` bare-flag arm and
        must not consume the following token as though it were a bound
        value-flag pair.
        """
        cmd = parse_config_command(f'pytest {token} tests/')
        assert cmd.base_flags == (token,)
        assert cmd.targets == ('tests/',)


class TestEmittedValueFlagsAreBound:
    """Every value flag this module EMITS must be one the parser BINDS.

    The class above pins the rule for one flag at a time, by listing it.
    Listing is what failed twice: task 2727 wrote the list, task 5408 found
    `--dist` missing from it, task 5580 found `--timeout` and `--junitxml`
    missing — and those last two are flags the module emits ITSELF, from
    ``with_pytest_timeout`` and ``with_junitxml``. A longer list cannot
    enforce anything; a third omission is one new mutator away.

    So the invariant is derived from BEHAVIOUR here rather than restated: run
    each mutator, look at what it actually appended, and require the parser to
    bind it. The table below names only WHICH mutators emit a pair — never
    which flag each one emits, which is the fact that must be allowed to
    change without this file changing with it.

    The last test is the rung that makes the invariant structural rather than
    merely measured: ``_append_value_flag`` is the ONE site that emits a
    ``<flag> <value>`` pair, and it refuses a flag the parser would not bind.
    """

    #: (mutator, extra args) for every mutator that appends a `<flag> <value>`
    #: pair to ``base_flags``. Deliberately not a flag list.
    MUTATORS = [
        (serial_pytest, ()),
        (with_pytest_timeout, (300,)),
        (with_junitxml, ('/tmp/j.xml',)),
        (apply_pytest_numprocesses, ('4',)),
    ]

    @staticmethod
    def _appended(mutator, extra):
        """The tokens *mutator* appended to ``base_flags``, and the mutation."""
        base = parse_config_command('pytest tests/')
        mutated = mutator(base, *extra)
        assert mutated is not base, (
            f'{mutator.__name__} no-opped on a plain structured pytest '
            f'command, so this test would assert nothing'
        )
        return mutated, mutated.base_flags[len(base.base_flags):]

    @pytest.mark.parametrize(('mutator', 'extra'), MUTATORS)
    def test_every_emitted_flag_is_bound_by_the_parser(self, mutator, extra):
        _, added = self._appended(mutator, extra)
        emitted_flags = set(added[0::2])
        assert emitted_flags <= _EMITTED_VALUE_FLAGS, (
            f'{mutator.__name__} emits {sorted(emitted_flags - _EMITTED_VALUE_FLAGS)}, '
            f'which is not declared in _EMITTED_VALUE_FLAGS'
        )
        assert emitted_flags <= _PYTEST_VALUE_FLAGS, (
            f'{mutator.__name__} emits {sorted(emitted_flags - _PYTEST_VALUE_FLAGS)}, '
            f'which the parser does not bind — the next rewrite of this '
            f'command will splice between the flag and its value'
        )

    @pytest.mark.parametrize(('mutator', 'extra'), MUTATORS)
    def test_render_parse_round_trip_is_argv_identical_after_each_mutator(
        self, mutator, extra,
    ):
        """The string seam BETWEEN two rewrites must be lossless.

        verify.py's rewrite helpers each render to a string and the next one
        re-parses it, so a mutator whose output does not survive a round trip
        corrupts the command without anything in between noticing.
        """
        mutated, _ = self._appended(mutator, extra)
        rendered = render(mutated)
        assert shlex.split(render(parse_config_command(rendered))) == shlex.split(rendered)

    @pytest.mark.parametrize(('mutator', 'extra'), MUTATORS)
    def test_no_emitted_value_lands_in_targets(self, mutator, extra):
        """An emitted VALUE is never admitted as a test target.

        This is the defect's observable shape: `300` run as though it were a
        test path, while `--timeout` sits bare and pytest exits rc=4.
        """
        mutated, added = self._appended(mutator, extra)
        reparsed = parse_config_command(render(mutated))
        for flag, value in zip(added[0::2], added[1::2], strict=True):
            assert value not in reparsed.targets, (
                f"{value!r} is {flag}'s value, not a test target, but "
                f'{mutator.__name__} let it be re-parsed as one: '
                f'targets={reparsed.targets}'
            )
            i = reparsed.base_flags.index(flag)
            assert reparsed.base_flags[i + 1] == value

    def test_append_value_flag_rejects_an_unbound_flag(self):
        """The guard a future mutator trips on, rather than the fleet.

        Stays meaningful no matter how long _PYTEST_VALUE_FLAGS grows: the
        emit side cannot name a flag the parse side does not bind.
        """
        cmd = parse_config_command('pytest tests/')
        with pytest.raises(AssertionError):
            _append_value_flag(cmd, '--not-a-listed-flag', 'v')


class TestGovernCpu:
    """govern_cpu(exec_path) wraps the whole rendered command as an outer

    cpu-governed-exec.sh invocation. Migrates test_verify.py::
    TestMaybeGovernMergeCmd's merge-role-wrap and shell-operator-survival
    cases.
    """

    _EXEC = '/abs/scripts/cpu-governed-exec.sh'

    def test_wraps_rendered_command(self):
        cmd = parse_config_command('cargo test --workspace')
        result = render(govern_cpu(cmd, self._EXEC))
        expected = (
            f'{shlex.quote(self._EXEC)} --role merge -- '
            f'/bin/bash -c {shlex.quote(render(cmd))}'
        )
        assert result == expected

    def test_shell_operators_survive_inside_quoted_inner(self):
        """A raw-retained chain's operators (&&) survive intact inside the

        shlex.quote'd inner payload — mirrors _maybe_govern_merge_cmd's
        test_shell_operators_in_cmd_survive.
        """
        raw = 'cargo test && cargo clippy --all -- -D warnings'
        cmd = parse_config_command(raw)
        assert cmd.raw == raw  # a chain; render(cmd) == raw verbatim

        result = render(govern_cpu(cmd, self._EXEC))
        expected = f'{shlex.quote(self._EXEC)} --role merge -- /bin/bash -c {shlex.quote(raw)}'
        assert result == expected

    def test_noop_falsy_exec_path(self):
        cmd = parse_config_command('pytest tests/x.py')
        assert govern_cpu(cmd, '') == cmd
        assert govern_cpu(cmd, None) == cmd

    def test_opaque_command_still_wrapped(self):
        """govern_cpu applies to OPAQUE too — the sole deliberate P1 exemption.

        The historical _maybe_govern_merge_cmd bash-wrapped ANY non-None
        command for role=='merge' regardless of shape; OPAQUE (arbitrary/
        unparseable shell) is exactly the case that safe bash-wrap exists
        for. Dropping merge cpu-governance for OPAQUE would silently starve
        any unrecognised command shape of the merge-weighted cgroup scope
        every other merge verify command gets. (dark_factory's own lint/type
        chains now resolve RUFF/PYRIGHT with raw retained — see
        TestParseChainRecoversLintTypeIdentity — and are covered by the
        sibling test below.)
        """
        cmd = parse_config_command('mypy src/')
        assert cmd.tool is ToolKind.OPAQUE

        result = render(govern_cpu(cmd, self._EXEC))
        expected = f'{shlex.quote(self._EXEC)} --role merge -- /bin/bash -c {shlex.quote("mypy src/")}'
        assert result == expected

    def test_chained_non_pytest_non_cargo_merge_command_still_governed(self):
        """A chained lint-style command (ruff-check && a follow-up script) is

        the real dark_factory.orchestrator.config.yaml lint_command/
        type_check_command shape: multi-clause, non-pytest/non-cargo, so
        parse_config_command resolves it RUFF with raw retained (identity
        only — task 4843). It must still be cpu-governed on merge, matching
        the historical unconditional bash-wrap.
        """
        raw = (
            'uv run ruff check shared escalation && '
            'python3 fused-memory/scripts/check_bare_magicmock_config.py shared/tests'
        )
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.RUFF
        assert cmd.raw == raw

        result = render(govern_cpu(cmd, self._EXEC))
        expected = f'{shlex.quote(self._EXEC)} --role merge -- /bin/bash -c {shlex.quote(raw)}'
        assert result == expected


class TestWithJunitxml:
    """with_junitxml(cmd, junit_path) appends a `--junitxml <path>` flag to a
    structured pytest command's base_flags (task μ, verify-scope-inversion-prd.md).

    Deliberately narrower than apply_pytest_numprocesses/serial_pytest: there
    is NO raw-chain regex-rewrite branch — a raw-retained pytest chain (a
    recognised-but-unstructurable `&&`-chain) is returned byte-identical
    rather than rewritten, and OPAQUE/non-pytest commands no-op (P1). This
    means a merge-role test_command that happens to be a multi-segment chain
    degrades gracefully to no junit collection for that run (B3) rather than
    risking a mis-scoped regex injection into an unstructured shell string.
    """

    def test_structured_single_invocation_appends_junitxml_flag(self):
        cmd = parse_config_command('pytest tests/x.py')
        result = render(with_junitxml(cmd, '/abs/attempt/junit.xml'))
        assert result == 'pytest --junitxml /abs/attempt/junit.xml tests/x.py'

    def test_base_flags_end_with_junitxml_pair(self):
        cmd = parse_config_command('pytest tests/x.py')
        mutated = with_junitxml(cmd, '/abs/attempt/junit.xml')
        assert mutated.base_flags[-2:] == ('--junitxml', '/abs/attempt/junit.xml')
        assert mutated.raw is None

    def test_raw_retained_chain_returned_unchanged(self):
        """A recognised-but-unstructurable pytest chain (raw is not None) is
        NEVER regex-rewritten — the sole deliberate divergence from
        apply_pytest_numprocesses/serial_pytest, which DO rewrite every
        invocation in such a chain. Byte-identical no-op here instead.
        """
        raw = (
            'cd shared && uv run pytest tests/ && '
            'cd ../orchestrator && uv run pytest tests/'
        )
        cmd = parse_config_command(raw)
        assert cmd.tool is ToolKind.PYTEST
        assert cmd.raw == raw

        result = with_junitxml(cmd, '/abs/attempt/junit.xml')
        assert result == cmd
        assert render(result) == raw

    def test_non_pytest_command_returned_unchanged(self):
        cmd = parse_config_command('ruff check .')
        assert with_junitxml(cmd, '/abs/attempt/junit.xml') == cmd

    def test_pyright_command_returned_unchanged(self):
        cmd = parse_config_command('pyright')
        assert with_junitxml(cmd, '/abs/attempt/junit.xml') == cmd

    def test_noop_on_opaque(self):
        cmd = parse_config_command('mypy src/')
        assert with_junitxml(cmd, '/abs/attempt/junit.xml') == cmd


class TestRenderInvariantAsserts:
    """render() defensively asserts P1 and P3 against a hand-constructed

    VerifyCmd that bypasses every mutator's raw-retained no-op guard —
    the mutators (scope_to/strip_cwd/reproject/cargo_scope/serial_pytest/
    govern_cpu) never themselves produce these states; the asserts document
    and enforce that a raw-retained command's cwd_rel/targets stay at their
    parse-time defaults, since render() ignores them (uses `raw` verbatim).
    """

    def test_opaque_with_forced_fields_raises(self):
        """P1: an OPAQUE VerifyCmd whose structural fields were forced

        non-default (uv_project/cwd_rel/targets/wrappers all set, bypassing
        every mutator's OPAQUE no-op guard) makes render() raise —
        OPAQUE must never have been mutated.
        """
        cmd = VerifyCmd(
            tool=ToolKind.OPAQUE,
            raw='mypy src/',
            uv_project='shared',
            cwd_rel='fused-memory',
            targets=('src/foo.py',),
            wrappers=('/abs/exec.sh',),
        )
        with pytest.raises(AssertionError):
            render(cmd)

    def test_raw_retained_chain_with_forced_cwd_and_targets_raises(self):
        """P3: a raw-retained (non-OPAQUE) chain hand-constructed with a

        forced cwd_rel + targets makes render() raise — neither field is
        legitimately settable on a raw-retained command (cargo_scope /
        serial_pytest rewrite `raw` itself instead), so non-empty `targets`
        alongside a non-None `cwd_rel` here can never be worktree-root-
        relative in a way render() should honour.
        """
        raw = 'cargo test && cargo clippy --all -- -D warnings'
        cmd = VerifyCmd(
            tool=ToolKind.CARGO_TEST,
            raw=raw,
            cwd_rel='some/subdir',
            targets=('some/subdir/x',),
        )
        with pytest.raises(AssertionError):
            render(cmd)

    def test_govern_wrapped_chain_is_the_legitimate_case_and_still_renders(self):
        """The contrasting legitimate case: govern_cpu is the only mutator

        that legitimately sets a field (wrappers) on a raw-retained chain;
        cwd_rel/targets stay at their untouched defaults, so render() does
        not raise.
        """
        raw = 'cargo test && cargo clippy --all -- -D warnings'
        cmd = govern_cpu(parse_config_command(raw), '/abs/scripts/cpu-governed-exec.sh')
        assert cmd.cwd_rel is None
        assert cmd.targets == ()
        render(cmd)  # must not raise


class TestSplitTopLevelAnd:
    """split_top_level_and(raw) splits on `&&` only at shell quote depth 0.

    Segments are returned VERBATIM — interior and boundary whitespace is
    untouched — so a caller can re-emit the tail byte-for-byte rather than
    re-rendering it. A quoted `&&` (single or double) is NOT a split point:
    it is an argument value (e.g. pytest's `-k 'a && b'`), not a shell chain
    operator, and splitting there would corrupt the expression.
    """

    @pytest.mark.parametrize(
        ('raw', 'expected'),
        [
            ('a && b && c', ['a ', ' b ', ' c']),
            ("pytest -k 'a && b' tests/", ["pytest -k 'a && b' tests/"]),
            ('ruff check "x && y"', ['ruff check "x && y"']),
            ('ruff check src/ --select E', ['ruff check src/ --select E']),
            ('', ['']),
            (
                'uv run ruff check f.py && python3 check.py',
                ['uv run ruff check f.py ', ' python3 check.py'],
            ),
        ],
        ids=[
            'three-segments-verbatim-whitespace',
            'single-quoted-and-is-not-a-split-point',
            'double-quoted-and-is-not-a-split-point',
            'no-and-single-segment',
            'empty-string',
            'two-segments',
        ],
    )
    def test_segments(self, raw, expected):
        assert split_top_level_and(raw) == expected

    @pytest.mark.parametrize(
        'raw',
        [
            'a && b && c',
            "pytest -k 'a && b' tests/",
            'ruff check "x && y"',
            'ruff check src/ --select E',
            '',
            FM_LINT_COMMAND,
            ROOT_LINT_COMMAND,
            ROOT_TYPE_CHECK_COMMAND,
            ROOT_TEST_COMMAND,
        ],
        ids=[
            'three-segments',
            'single-quoted-and',
            'double-quoted-and',
            'no-and',
            'empty-string',
            'fm-lint',
            'root-lint',
            'root-type-check',
            'root-test',
        ],
    )
    def test_round_trip_reconstructs_input(self, raw):
        """The segments are a lossless decomposition: re-joining on `&&` is exact.

        Equivalently, ``''.join(segments)`` is the input minus exactly its
        top-level `&&` separators — no other byte is consumed or rewritten,
        which is what lets a caller re-emit the tail verbatim.
        """
        segments = split_top_level_and(raw)
        assert '&&'.join(segments) == raw
        assert len(''.join(segments)) == len(raw) - 2 * (len(segments) - 1)


class TestSplitChainTail:
    """split_chain_tail(raw, keyword) -> (prefix, tail): the tail-preservation gate.

    ACCEPT (a sibling-checker chain) returns ``(segments[0], tail)`` where
    ``tail`` is every byte of *raw* after segment 0 — so it carries its own
    leading `&&` and ``prefix + tail == raw`` exactly.

    REJECT returns ``(raw, '')`` — deliberately the WHOLE original string, so
    the caller's existing truncate-at-keyword algorithm runs on an untouched
    input and its output stays byte-identical to today's by construction.
    Rejecting to ``(segments[0], '')`` would silently truncate, which is the
    very class of bug this gate exists to fix.
    """

    @pytest.mark.parametrize(
        ('raw', 'keyword'),
        [
            (FM_LINT_COMMAND, 'ruff check'),
            (ROOT_LINT_COMMAND, 'ruff check'),
            ('ruff check src/ --select E', 'ruff check'),
            (ROOT_TYPE_CHECK_COMMAND, 'pyright'),
            (
                'uv run --project a ruff check src/ && uv run --project b ruff check src/',
                'ruff check',
            ),
            ('echo hi && ruff check src/ && python3 x.py', 'ruff check'),
            (ROOT_TEST_COMMAND, 'pytest'),
            ('ruff check "unterminated && python3 x.py', 'ruff check'),
            ("ruff check -k 'a && b' src/ && python3 x.py", 'ruff check'),
        ],
        ids=[
            'accept-fm-lint',
            'accept-root-lint',
            'reject-no-and',
            'reject-cd-token',
            'reject-keyword-in-two-segments',
            'reject-keyword-absent-from-segment-0',
            'reject-non-and-chain-operator',
            'reject-unbalanced-quote',
            'quoted-and-inside-segment-0',
        ],
    )
    def test_prefix_plus_tail_is_always_the_original(self, raw, keyword):
        """Invariant holding on BOTH dispositions — the gate never loses a byte."""
        prefix, tail = split_chain_tail(raw, keyword)
        assert prefix + tail == raw

    def test_accepts_fused_memory_lint_chain_and_preserves_every_checker(self):
        """The task's headline case: fused-memory/orchestrator.yaml::lint_command.

        The ruff clause is segment 0 (the caller will scope it); every
        `python3 <checker>.py` sibling clause lives in the preserved tail,
        byte-identical to their slice of the config string.

        Labelled by yaml KEY, not line number — the old `:11` label is the
        rot `_verify_config_corpus.py`'s own provenance convention exists to
        avoid, and FM_LINT_COMMAND is pinned against the live yaml by
        `test_verify_config_corpus.py` anyway.
        """
        prefix, tail = split_chain_tail(FM_LINT_COMMAND, 'ruff check')
        assert prefix == ('uv run --directory fused-memory ruff check src/ tests/ ')
        assert tail == (
            '&& python3 fused-memory/scripts/check_bare_magicmock_config.py fused-memory/tests'
            ' && python3 fused-memory/scripts/check_asyncmock_assertion_style.py fused-memory/tests'
            ' && python3 tests/scripts/raw_envelope_literal_guard.py fused-memory'
            ' && uv run --project shared python tests/scripts/git_history_census.py fused-memory/tests'
        )
        assert tail == FM_LINT_COMMAND[len(prefix):]

    def test_accepts_scripts_lint_chain(self):
        """scripts/orchestrator.yaml::lint_command — the envelope-literal guard and the census are its tail."""
        prefix, tail = split_chain_tail(SCRIPTS_LINT_COMMAND, 'ruff check')
        assert prefix == 'uv run --project shared ruff check scripts/ '
        assert tail == (
            '&& python3 tests/scripts/raw_envelope_literal_guard.py scripts'
            ' && uv run --project shared python tests/scripts/git_history_census.py'
            ' tests/scripts scripts/tests'
        )
        assert prefix + tail == SCRIPTS_LINT_COMMAND

    def test_accepts_root_lint_chain(self):
        """dark-factory-orchestrator.yaml::lint_command — one sibling checker clause."""
        prefix, tail = split_chain_tail(ROOT_LINT_COMMAND, 'ruff check')
        assert prefix == ROOT_LINT_RUFF_CLAUSE + ' '
        assert tail == '&& ' + ROOT_LINT_CHECKER_CLAUSE
        assert prefix + tail == ROOT_LINT_COMMAND

    def test_chainless_lint_command_has_no_chain_to_split(self):
        """A CHAINLESS lint command leaves the gate inert.

        A single segment with no `&&` at all, on a synthetic literal because no
        live config is chainless since task 6230. There is no tail to preserve
        or drop, so ``split_chain_tail`` must fall out at its
        ``len(segments) < 2`` guard and echo the command back untouched —
        neither an ACCEPT (nothing to carry) nor a lossy REJECT.
        """
        assert split_top_level_and(_CHAINLESS_LINT_COMMAND) == [_CHAINLESS_LINT_COMMAND]
        assert split_chain_tail(_CHAINLESS_LINT_COMMAND, 'ruff check') == (
            _CHAINLESS_LINT_COMMAND,
            '',
        )

    @pytest.mark.parametrize(
        ('raw', 'keyword'),
        [
            ('ruff check src/ --select E', 'ruff check'),
            (ROOT_TYPE_CHECK_COMMAND, 'pyright'),
            (
                'uv run --project a ruff check src/ && uv run --project b ruff check src/',
                'ruff check',
            ),
            ('echo hi && ruff check src/ && python3 x.py', 'ruff check'),
            (ROOT_TEST_COMMAND, 'pytest'),
            ('ruff check "unterminated && python3 x.py', 'ruff check'),
            ('mypy src/', 'ruff check'),
            ('true', 'ruff check'),
            ('ruff check $(git ls-files && echo x) && python3 y.py', 'ruff check'),
            ('ruff check `ls && echo x` && python3 y.py', 'ruff check'),
            ('(ruff check src/ && echo x) && python3 y.py', 'ruff check'),
            ('ruff check "$(ls && echo x)" && python3 y.py', 'ruff check'),
        ],
        ids=[
            'no-and-at-all',
            'cd-token-shell-cwd-sequencing',
            'keyword-in-more-than-one-segment',
            'keyword-absent-from-segment-0',
            'non-and-chain-operator',
            'unbalanced-quote-shlex-raises',
            'keyword-absent-entirely',
            'no-op-command',
            'command-substitution-dollar-paren',
            'command-substitution-backtick',
            'unspaced-subshell-parens',
            'substitution-nested-in-double-quotes',
        ],
    )
    def test_rejects_return_whole_raw_and_empty_tail(self, raw, keyword):
        """Every reject disposition is ``(raw, '')`` — never a truncated prefix."""
        assert split_chain_tail(raw, keyword) == (raw, '')

    @pytest.mark.parametrize(
        'raw',
        [
            'ruff check $(git ls-files && echo x) && python3 y.py',
            'ruff check `ls && echo x` && python3 y.py',
            '(ruff check src/ && echo x) && python3 y.py',
            'ruff check "$(ls && echo x)" && python3 y.py',
        ],
        ids=['dollar-paren', 'backtick', 'unspaced-subshell', 'dquoted-substitution'],
    )
    def test_nested_and_inside_a_shell_construct_is_never_a_split_point(self, raw):
        """An `&&` hiding inside `$(...)`, backticks or `(...)` must not be lifted.

        ``_NON_AND_CHAIN_TOKENS`` is token-EQUALITY based, so it only catches a
        paren ``shlex`` isolated as its own whitespace-separated token. These
        four inputs slip past it, yet ``split_top_level_and`` (quote state only)
        happily splits at the nested `&&` — and the shlex cross-check agrees
        with it on the count, so nothing downstream catches it either. Carrying
        a tail out of one truncates the head mid-construct and emits an
        unbalanced shell string (a stray `)` / an unpaired backtick), which is
        a bash syntax error: a spurious RED verify, strictly worse than the
        missed sibling checker this whole gate exists to fix. Reject is the
        only safe disposition — it restores the exact pre-gate output.
        """
        assert split_chain_tail(raw, 'ruff check') == (raw, '')

    def test_literal_paren_inside_double_quotes_is_not_a_shell_construct(self):
        """A quoted paren is inert text, so it must NOT trip the grouping gate.

        Guards the conservative character scan against over-rejection: only a
        substitution (``$(`` / backtick) is active inside double quotes, and a
        bare ``(`` there — a ``-k`` selector expression is the real case — is
        literal. This chain is a legitimate sibling-checker chain and must
        still ACCEPT.
        """
        raw = 'ruff check --config "lint(x)" src/ && python3 y.py'
        prefix, tail = split_chain_tail(raw, 'ruff check')
        assert prefix == 'ruff check --config "lint(x)" src/ '
        assert tail == '&& python3 y.py'
        assert prefix + tail == raw

    def test_quoted_and_in_segment_zero_is_never_corrupted(self):
        """A quoted `&&` inside the keyword segment must survive intact.

        The gate cross-checks the quote-aware splitter against
        ``shlex.split``'s `&&` token count precisely so a quoted `&&` can
        never be mistaken for a split point. Whatever disposition is taken,
        segment 0's quoted expression must come back byte-identical.
        """
        raw = "ruff check -k 'a && b' src/ && python3 x.py"
        prefix, tail = split_chain_tail(raw, 'ruff check')
        assert "-k 'a && b'" in prefix
        assert prefix + tail == raw
        # ACCEPT: only the unquoted `&&` is a split point.
        assert prefix == "ruff check -k 'a && b' src/ "
        assert tail == '&& python3 x.py'


class TestChainOperatorTokenCoverage:
    """`&&` is the one chain operator whose tail `split_chain_tail` will carry.

    Every other member of `_CHAIN_OPERATOR_TOKENS` is refused with `(raw, '')`.

    The cases are generated FROM `_CHAIN_OPERATOR_TOKENS` rather than hardcoded,
    so an operator added there — say `&` — is auto-covered here, and the derived
    `_NON_AND_CHAIN_TOKENS` cannot silently disagree with what `split_chain_tail`
    really refuses (a new delimiter missing from the refusal set would get its
    tail carried across control flow it was never safe to cross).

    Driven through the public gate, never by asserting the private constant's
    literal members — a test that restates the definition would pass whatever
    the definition became. That makes the template load-bearing: it must carry a
    FIXED top-level `&&` so the refusal set, not the `len(segments) < 2` guard,
    is the branch under test.
    """

    # The FIXED `&&` is load-bearing: it guarantees a multi-segment chain for
    # every operator, so `split_chain_tail` reaches the `_NON_AND_CHAIN_TOKENS`
    # membership test instead of short-circuiting on its `len(segments) < 2`
    # guard. Without it the refusal cases below pass no matter what the refusal
    # set holds. `test_every_other_operator_is_refused` asserts this invariant
    # rather than trusting the template to keep it.
    _CHAIN = 'ruff check src/ && python3 check.py dir/ {op} echo x'
    _KEYWORD = 'ruff check'

    def test_and_chain_carries_its_tail(self):
        """`&&`: a sibling-checker chain — head scoped, tail preserved verbatim.

        With the template's fixed `&&` this is a THREE-segment chain, so the
        preserved tail spans both trailing checkers (`&& python3 check.py dir/
        && echo x`) — the tail is everything after segment 0, however many
        `&&`-joined siblings follow.
        """
        raw = self._CHAIN.format(op='&&')
        prefix, tail = split_chain_tail(raw, self._KEYWORD)
        assert tail, 'a plain `&&` sibling-checker chain must have its tail preserved'
        assert prefix + tail == raw
        assert 'python3 check.py dir/' in tail

    @pytest.mark.parametrize('operator', sorted(_CHAIN_OPERATOR_TOKENS - {'&&'}))
    def test_every_other_operator_is_refused(self, operator):
        """Every non-`&&` chain operator: refused, raw echoed back unchanged.

        The tail after a `||` / `;` / `|` is not "further independent commands
        that would have run anyway" — it is conditional on, sequenced after, or
        fed by the head, so lifting it out of the chain changes what runs.
        """
        raw = self._CHAIN.format(op=operator)
        assert len(split_top_level_and(raw)) >= 2, (
            'the template must keep a FIXED top-level `&&`: with a single segment '
            'split_chain_tail rejects at the len(segments) < 2 guard and never reaches '
            'the _NON_AND_CHAIN_TOKENS test, making this case vacuous'
        )
        assert split_chain_tail(raw, self._KEYWORD) == (raw, ''), (
            f'{operator!r} is a recognised chain operator, so split_chain_tail must refuse '
            f'to carry a tail across it'
        )


class TestTailPreservationAllowlist:
    """Tail preservation is restricted to an ALLOWLIST of keywords (condition 0).

    Task 3218 part 1. A preserved tail makes the gate's caller return a
    RECOGNISED-BUT-UNSTRUCTURABLE ``VerifyCmd`` (``raw is not None``), and
    ``with_junitxml``/``with_pytest_timeout`` are documented no-ops on that
    shape. For the lint/type slots that costs nothing. For the PYTEST slot it
    silently drops the ``--junitxml`` report that drives
    ``_extract_failing_test_ids_from_junit``, flake confirmation and the
    per-test timeout floor — so ``'pytest'`` is deliberately absent from the
    allowlist and a pytest chain is always rejected to ``(raw, '')``.

    The default for an UNLISTED keyword is no preservation, i.e. exactly the
    pre-task-3061 behaviour: a future verify slot cannot silently acquire the
    degradation by being added, it must opt in explicitly.
    """

    @pytest.mark.parametrize(
        'raw',
        [_SIBLING_CHECKER_TEST_COMMAND, _SIBLING_CHECKER_TEST_COMMAND_UNNAMED],
        ids=['sibling-names-the-tool', 'sibling-does-not-name-the-tool'],
    )
    def test_pytest_chain_is_never_tail_preserved(self, raw):
        """Both spellings reject, and to the WHOLE original — never ``segments[0]``.

        The unnamed-sibling spelling is the one that is ACCEPTED before this
        change; the named-sibling spelling is accepted once step-6 replaces
        condition 7's substring test with argv-head matching. The allowlist
        is what makes the disposition independent of the sibling's filename.
        """
        assert split_chain_tail(raw, 'pytest') == (raw, '')

    @pytest.mark.parametrize(
        ('raw', 'keyword', 'expected_tail'),
        [
            (
                FM_LINT_COMMAND,
                'ruff check',
                '&& python3 fused-memory/scripts/check_bare_magicmock_config.py'
                ' fused-memory/tests'
                ' && python3 fused-memory/scripts/check_asyncmock_assertion_style.py'
                ' fused-memory/tests'
                ' && python3 tests/scripts/raw_envelope_literal_guard.py fused-memory'
                ' && uv run --project shared python tests/scripts/git_history_census.py'
                ' fused-memory/tests',
            ),
            ('npx pyright && python3 y.py', 'pyright', '&& python3 y.py'),
            (ROOT_LINT_COMMAND, 'uv run', '&& ' + ROOT_LINT_CHECKER_CLAUSE),
        ],
        ids=['ruff-check', 'pyright', 'uv-run'],
    )
    def test_allowlisted_keywords_still_preserve(self, raw, keyword, expected_tail):
        """The three allowlisted keywords keep today's ACCEPT disposition exactly.

        ``'uv run'`` is on the list for ``verify._reproject_str``, whose tail
        preservation is load-bearing: without it a chained lint command
        re-parses OPAQUE and the ``--project`` injection is silently dropped,
        which the depless workspace-root project turns into an exit-127
        breakage (task 2036), not a cosmetic diff.
        """
        prefix, tail = split_chain_tail(raw, keyword)
        assert tail == expected_tail
        assert prefix + tail == raw

    @pytest.mark.parametrize(
        ('raw', 'keyword'),
        [
            (_SIBLING_CHECKER_TEST_COMMAND, 'pytest'),
            (_SIBLING_CHECKER_TEST_COMMAND_UNNAMED, 'pytest'),
            (FM_LINT_COMMAND, 'ruff check'),
            (ROOT_LINT_COMMAND, 'uv run'),
            ('npx pyright && python3 y.py', 'pyright'),
        ],
        ids=[
            'reject-pytest-named-sibling',
            'reject-pytest-unnamed-sibling',
            'accept-ruff-check',
            'accept-uv-run',
            'accept-pyright',
        ],
    )
    def test_prefix_plus_tail_is_always_the_original(self, raw, keyword):
        """The CONSTRAINT holds on the new reject path too — no byte is lost."""
        prefix, tail = split_chain_tail(raw, keyword)
        assert prefix + tail == raw

    def test_reject_returns_the_whole_original_not_segment_zero(self):
        """A REJECT must not silently truncate — that is the bug the gate exists to fix."""
        prefix, tail = split_chain_tail(_SIBLING_CHECKER_TEST_COMMAND_UNNAMED, 'pytest')
        assert prefix == _SIBLING_CHECKER_TEST_COMMAND_UNNAMED
        assert tail == ''
        assert prefix != split_top_level_and(_SIBLING_CHECKER_TEST_COMMAND_UNNAMED)[0]

    @pytest.mark.parametrize(
        'raw',
        [
            _SIBLING_CHECKER_TEST_COMMAND,
            _SIBLING_CHECKER_TEST_COMMAND_UNNAMED,
            'uv run --project orchestrator pytest tests/ && python3 x.py',
            'python3 -m pytest tests/ && python3 x.py',
        ],
        ids=[
            'sibling-names-the-tool',
            'sibling-does-not-name-the-tool',
            'uv-project-wrapper',
            'python-dash-m-wrapper',
        ],
    )
    def test_an_allowlisted_keyword_cannot_smuggle_a_tail_onto_a_pytest_clause(self, raw):
        """Condition 0b — the allowlist is keyed on the KEYWORD, the invariant
        it protects is a property of the SLOT, and ``'uv run'`` is where the
        two come apart.

        ``'uv run'`` is allowlisted for ``verify._reproject_str``, but it is a
        WRAPPER phrase: called with that keyword, every command here clears
        condition 0 even though segment 0 runs pytest. Nothing in the gate
        could stop it except the convention that ``_reproject_str`` is only
        ever handed a lint/type command — which is a comment, not a check, and
        would hand the pytest slot back the exact junitxml/timeout no-op task
        3218 closed. So the gate asks what segment 0 actually INVOKES and
        refuses, whatever keyword it was called with.

        Note each input clears the keyword-level allowlist for real — the
        assertion below is not vacuous — because ``'uv run'`` / ``'python3'``
        do occur in segment 0 and no later segment invokes them.
        """
        assert split_chain_tail(raw, 'uv run') == (raw, '')

    @pytest.mark.parametrize(
        ('raw', 'keyword'),
        [
            (ROOT_LINT_COMMAND, 'uv run'),
            ('uv run ruff check src/ && python3 scripts/check_noqa.py src', 'uv run'),
            ('uv run --project orchestrator pyright src/ && python3 x.py', 'uv run'),
        ],
        ids=['root-lint', 'uv-run-ruff', 'uv-run-pyright'],
    )
    def test_condition_0b_leaves_the_reproject_path_untouched(self, raw, keyword):
        """Condition 0b must cost ``_reproject_str`` nothing: its real inputs
        are lint/type commands, whose segment 0 invokes ruff/pyright — never
        pytest — so every one still preserves its tail.

        This is the load-bearing half. Losing preservation here would drop the
        ``--project`` injection and turn a clean tree RED at exit 127 (task
        2036), so the new condition has to be narrower than "no tails for
        ``'uv run'``".
        """
        prefix, tail = split_chain_tail(raw, keyword)
        assert tail, 'the reproject path must keep preserving its sibling checker'
        assert prefix + tail == raw


class TestGateMatchesToolAtArgvHead:
    """A later segment only counts as the same tool when it INVOKES it (task 3218 part 2).

    The pre-3218 test was ``keyword in segment`` — a plain substring. A
    sibling checker whose SCRIPT PATH happens to name the tool
    (``check_pyright_config.py``, ``check_pytest_markers.py``) therefore read
    as a same-tool fan-out and had its clause dropped, so a real check never
    ran: an over-rejection, and the possible-false-GREEN direction.

    Argv-head matching can only UNDER-reject, and only behind a wrapper the
    module does not recognise (``poetry run ruff check b/``) — the
    consequence there is that clause running UNSCOPED, a superset of the
    checks that would otherwise run, never a false GREEN. It also cannot
    misresolve relative paths, because condition 4 already rejects any chain
    containing a ``cd`` token. That asymmetry is what licenses replacing the
    over-conservative test with a precise one.
    """

    # --- ACCEPT: the tool name appears, but nothing invokes the tool --------

    def test_sibling_checker_script_named_after_the_tool_keeps_its_tail(self):
        """The task's headline part-2 case: `check_pyright_config.py`.

        Segment 1's argv head is ``python3`` (no ``-m``), so nothing there
        invokes pyright — the substring inside the script's filename is not
        an invocation.
        """
        raw = 'npx pyright && python3 scripts/check_pyright_config.py src'
        prefix, tail = split_chain_tail(raw, 'pyright')
        assert prefix == 'npx pyright '
        assert tail == '&& python3 scripts/check_pyright_config.py src'
        assert prefix + tail == raw

    def test_ruff_sibling_checker_keeps_its_tail(self):
        raw = 'uv run ruff check src/ && python3 scripts/check_ruff_noqa.py src'
        prefix, tail = split_chain_tail(raw, 'ruff check')
        assert prefix == 'uv run ruff check src/ '
        assert tail == '&& python3 scripts/check_ruff_noqa.py src'
        assert prefix + tail == raw

    def test_tool_name_as_a_flag_value_keeps_its_tail(self):
        """A quoted flag VALUE spelling the keyword is not an invocation either."""
        raw = 'ruff check src/ && python3 lint.py --tool "ruff check"'
        prefix, tail = split_chain_tail(raw, 'ruff check')
        assert prefix == 'ruff check src/ '
        assert tail == '&& python3 lint.py --tool "ruff check"'
        assert prefix + tail == raw

    # --- REJECT: a genuine same-tool fan-out must keep being truncated ------

    @pytest.mark.parametrize(
        ('raw', 'keyword'),
        [
            (
                'uv run --project a ruff check src/ && uv run --project b ruff check src/',
                'ruff check',
            ),
            ('npx pyright && npx pyright other/', 'pyright'),
            ('ruff check src/ && python3 -m ruff check other/', 'ruff check'),
            (
                'uv run --directory a ruff check src/ && uv run --directory b ruff check src/',
                'ruff check',
            ),
            ('ruff check src/ && python3 x.py "unterminated', 'ruff check'),
        ],
        ids=[
            'uv-run-project-peel',
            'npx-peel',
            'python-dash-m-peel',
            'uv-run-directory-peel',
            'unbalanced-quote-is-conservative',
        ],
    )
    def test_same_tool_fan_out_behind_a_known_wrapper_still_rejects(self, raw, keyword):
        """Each recognised wrapper prefix must still expose the tool at an argv head."""
        assert split_chain_tail(raw, keyword) == (raw, '')

    # --- The helper's own contract -----------------------------------------

    @pytest.mark.parametrize(
        ('segment', 'keyword', 'expected'),
        [
            ('ruff check src/', 'ruff check', True),
            ('uv run ruff check src/', 'ruff check', True),
            ('uv run --project a --directory a ruff check src/', 'ruff check', True),
            ('uv run --directory a --project a ruff check src/', 'ruff check', True),
            ('npx pyright src/', 'pyright', True),
            ('python3 -m ruff check other/', 'ruff check', True),
            ('python -m pytest tests/', 'pytest', True),
            ('uv run ruff check src/', 'uv run', True),
            ('python3 scripts/check_pyright_config.py src', 'pyright', False),
            ('python3 lint.py --tool "ruff check"', 'ruff check', False),
            ('poetry run ruff check b/', 'ruff check', False),
            ('python3 -m coverage run -m pytest', 'pytest', False),
            ('echo "unterminated', 'pytest', True),
        ],
        ids=[
            'bare-head',
            'uv-run-head',
            'uv-run-project-then-directory',
            'uv-run-directory-then-project',
            'npx-head',
            'python3-dash-m',
            'python-dash-m',
            'keyword-at-index-0-before-any-peel',
            'tool-named-in-a-script-path',
            'tool-named-in-a-flag-value',
            'unrecognised-wrapper-under-rejects',
            'not-at-a-head-position',
            'undecodable-segment-is-conservative',
        ],
    )
    def test_segment_invokes_tool(self, segment, keyword, expected):
        """``_segment_invokes_tool`` decides argv-head occupancy, nothing else.

        ``'poetry run ruff check b/'`` is the documented UNDER-rejection: an
        unrecognised wrapper, so the clause is preserved and runs unscoped —
        wasteful, never a false GREEN.

        ``'echo "unterminated'`` is the conservative direction: an
        undecodable segment counts as a MATCH, so the gate rejects and the
        pre-3218 disposition is restored.
        """
        from orchestrator.verify_cmd import _segment_invokes_tool

        assert _segment_invokes_tool(segment, keyword) is expected

    def test_index_zero_is_tested_before_any_wrapper_is_peeled(self):
        """The ``'uv run'`` keyword (verify._reproject_str) must match segment 0.

        Peeling ``uv run`` first and only then looking for the keyword would
        make ``'uv run'`` unmatchable — silently changing ``_reproject_str``'s
        gate disposition on every chained lint command.
        """
        from orchestrator.verify_cmd import _segment_invokes_tool

        assert _segment_invokes_tool('uv run --project a ruff check src/', 'uv run') is True

    # --- Corpus non-regression ---------------------------------------------

    @pytest.mark.parametrize(
        ('raw', 'keyword', 'preserves'),
        [
            (FM_LINT_COMMAND, 'ruff check', True),
            (ROOT_LINT_COMMAND, 'ruff check', True),
            (ROOT_TYPE_CHECK_COMMAND, 'pyright', False),
            (ROOT_TEST_COMMAND, 'pytest', False),
        ],
        ids=['fm-lint', 'root-lint', 'root-type-check', 'root-test'],
    )
    def test_real_config_corpus_keeps_its_exact_disposition(self, raw, keyword, preserves):
        """No command in this repo's configs changes disposition — the tightening
        is purely additive capability for the sibling spelling task 3218 predicts.
        """
        prefix, tail = split_chain_tail(raw, keyword)
        assert bool(tail) is preserves
        assert prefix + tail == raw
        if not preserves:
            assert prefix == raw, 'a REJECT returns the whole untouched original'


class TestHasUnpreservedChainClauses:
    """has_unpreserved_chain_clauses(raw, tail) — the DIAGNOSTIC-ONLY predicate.

    Task 3218 part 2b. ``split_chain_tail`` returns ``(raw, '')`` for BOTH
    "single-segment, nothing to preserve" and "multi-segment, gate rejected",
    so a caller cannot tell them apart and a dropped clause is invisible.
    This predicate distinguishes them, and gates a log line — nothing else.
    It deliberately feeds no control-flow decision, which is what makes
    best-effort acceptable: a miss on an exotic spelling costs a missing log
    record, never a behaviour change.
    """

    @pytest.mark.parametrize(
        ('raw', 'tail'),
        [
            (FM_LINT_COMMAND, '&& python3 fused-memory/scripts/check_x.py fused-memory/tests'),
            ('ruff check src/ && python3 y.py', '&& python3 y.py'),
        ],
        ids=['fm-lint-chain', 'two-clause-chain'],
    )
    def test_false_whenever_a_tail_was_preserved(self, raw, tail):
        """Nothing was dropped — even though *raw* is plainly a multi-clause chain."""
        assert has_unpreserved_chain_clauses(raw, tail) is False

    @pytest.mark.parametrize(
        'raw', ['ruff check src/ --select E', ''], ids=['single-clause', 'empty'],
    )
    def test_false_for_a_single_clause_command(self, raw):
        """A REJECT with nothing to preserve must NOT be reported as a drop.

        This is the discrimination the predicate exists for: without it every
        unchained command would log a spurious "clauses dropped" record.
        """
        assert has_unpreserved_chain_clauses(raw, '') is False

    def test_true_for_a_gate_rejected_and_chain(self):
        """The root type-check fan-out — four clauses dropped, silently, today.

        (Four, not five: the retained prefix is ``'cd fused-memory && npx
        pyright'``, two of the six segments. This predicate only answers
        WHETHER anything was dropped — ``describe_dropped_clauses`` does the
        counting — but the prose should not repeat the count that was wrong.)
        """
        assert has_unpreserved_chain_clauses(ROOT_TYPE_CHECK_COMMAND, '') is True

    def test_true_for_the_unspaced_and_form(self):
        """`a&&b` shlex-splits to one token, so token equality misses it.

        Caught by the ``split_top_level_and`` disjunct, which is quote-aware
        and does not care about whitespace around the operator.
        """
        assert has_unpreserved_chain_clauses('a&&b', '') is True
        assert shlex.split('a&&b') == ['a&&b'], 'premise: token equality cannot see this'

    @pytest.mark.parametrize(
        'raw',
        [
            'ruff check src/ || echo fail',
            'ruff check src/ ; echo done',
            'ruff check src/ | tee log',
        ],
        ids=['or', 'semicolon', 'pipe'],
    )
    def test_true_for_non_and_chain_operators(self, raw):
        """Caught by ``_CHAIN_OPERATOR_TOKENS``, which — unlike the gate's
        narrower ``_NON_AND_CHAIN_TOKENS`` — deliberately includes `&&` too.
        """
        assert has_unpreserved_chain_clauses(raw, '') is True

    def test_true_for_an_unbalanced_quote(self):
        """Undecodable: log loudly rather than stay silent.

        The predicate only gates a log record, so the loud direction is free.
        """
        assert has_unpreserved_chain_clauses('ruff check "x && y.py', '') is True

    @pytest.mark.parametrize(
        ('raw', 'keyword'),
        [
            (ROOT_TYPE_CHECK_COMMAND, 'pyright'),
            (ROOT_TEST_COMMAND, 'pytest'),
            (_SIBLING_CHECKER_TEST_COMMAND, 'pytest'),
            (_SIBLING_CHECKER_TEST_COMMAND_UNNAMED, 'pytest'),
            (FM_LINT_COMMAND, 'ruff check'),
            ('ruff check src/ --select E', 'ruff check'),
        ],
        ids=[
            'root-type-check-rejected',
            'root-test-rejected',
            'pytest-named-sibling-rejected',
            'pytest-unnamed-sibling-rejected',
            'fm-lint-accepted',
            'single-clause',
        ],
    )
    def test_agrees_with_the_gate_on_the_real_corpus(self, raw, keyword):
        """Composed against ``split_chain_tail``: True exactly when the gate
        rejected something that HAD clauses to drop.
        """
        prefix, tail = split_chain_tail(raw, keyword)
        dropped = has_unpreserved_chain_clauses(prefix, tail)
        expected = not tail and len(split_top_level_and(raw)) > 1
        assert dropped is expected


# ---------------------------------------------------------------------------
# What a gate REJECT actually dropped — the clauses, and whether they re-invoke
# ---------------------------------------------------------------------------


class TestDescribeDroppedClauses:
    """describe_dropped_clauses(raw, retained, keyword) — the DIAGNOSTIC-ONLY companion.

    ``has_unpreserved_chain_clauses`` answers "was anything dropped at all";
    this answers "WHAT was dropped, and is it the same tool again". Both are
    pure, which is what keeps this module logging-free — the caller
    (``verify_plan._log_dropped_chain_clauses``) turns the answer into a record.

    Two properties are pinned here because the first version of that record
    got both wrong (task 3218, review findings 1 and 2):

    * the COUNT is the top-level `&&` SEGMENT DELTA across *retained*, not
      ``len(split_top_level_and(raw)) - 1``. The caller's truncation point is
      ``head[: idx + len(keyword)]``, which for every ``cd X && <tool>`` config
      in this repo retains segments 0 AND 1 — so counting every clause in the
      whole original over-reports by one. Nor can it be the re-split of the
      dropped TEXT ``raw[len(retained):]``: *retained* normally ends
      MID-segment (``'uv run pytest'`` of ``'uv run pytest tests/ && ...'``),
      so the leftover ``tests/`` would be counted as a second clause when it is
      a truncated ARGUMENT, not a clause;
    * the FAN-OUT flag comes from the dropped clauses themselves, via the same
      ``_segment_invokes_tool`` predicate gate condition 7 uses. Keying it on
      ``keyword == 'pytest'`` instead mislabelled this repo's own root
      ``test_command`` — a pure pytest fan-out with no sibling checker anywhere
      — as a dropped sibling check.
    """

    def test_root_type_check_fan_out(self):
        """The live root ``type_check_command``: every clause past the retained pair is dropped.

        Every top-level `` && `` is a clause boundary for the quote-only
        splitter (the chain carries no quoted `&&`), so the chain has
        ``count + 1`` clauses, the retained ``cd X && npx pyright`` pair is 2,
        and ``dropped`` is ``count - 1``. The record used to report ``count``
        — every clause in the original but one — because the keyword sits in
        segment 1, not segment 0.
        """
        dropped, fan_out = describe_dropped_clauses(
            ROOT_TYPE_CHECK_COMMAND, f'cd {FLEET_TYPE_CHECK_MEMBERS[0]} && npx pyright', 'pyright',
        )
        assert len(dropped) == ROOT_TYPE_CHECK_COMMAND.count(' && ') - 1
        assert fan_out is True
        assert dropped[0] == f'cd ../{FLEET_TYPE_CHECK_MEMBERS[1]}'
        assert dropped[-1] == 'npx pyright'

    def test_root_test_command_fan_out(self):
        """The live root ``test_command``: every clause past the retained pair is dropped.

        Same rule as the type-check fan-out: ``count + 1`` clauses for
        ``count`` top-level `` && `` (the cockpit subshell's interior `&&`
        counts too, since the splitter is quote-only), 2 retained, so
        ``count - 1`` dropped; the over-report regression would read
        ``count``.

        This is the regression case for review finding 2. Every dropped
        ``uv run pytest tests/ --timeout=300`` clause invokes pytest at an
        argv head, so this is a SAME-TOOL FAN-OUT — never a sibling check —
        and it is the highest-frequency pytest-slot drop in this repo.
        """
        dropped, fan_out = describe_dropped_clauses(
            ROOT_TEST_COMMAND, f'cd {FLEET_TEST_MEMBERS[0]} && uv run pytest', 'pytest',
        )
        assert len(dropped) == ROOT_TEST_COMMAND.count(' && ') - 1
        assert fan_out is True

    @pytest.mark.parametrize(
        ('raw', 'expected_clause'),
        [
            (_SIBLING_CHECKER_TEST_COMMAND, 'python3 scripts/check_pytest_markers.py tests'),
            (_SIBLING_CHECKER_TEST_COMMAND_UNNAMED, 'python3 scripts/check_markers.py tests'),
        ],
        ids=['named-sibling', 'unnamed-sibling'],
    )
    def test_pytest_sibling_checker_is_one_clause_and_not_a_fan_out(self, raw, expected_clause):
        """*retained* ends MID-segment-0 here — ``'uv run pytest'`` drops the
        ``tests/`` argument — so the count MUST come from the segment delta.
        Re-splitting ``raw[len(retained):]`` would report 2.
        """
        dropped, fan_out = describe_dropped_clauses(raw, 'uv run pytest', 'pytest')
        assert dropped == (expected_clause,)
        assert fan_out is False

    def test_nothing_dropped_for_an_unchained_command(self):
        """A single-clause command has no clause past the truncation point.

        ``'src/'`` is a leftover ARGUMENT, not a dropped clause: the fallback
        below must not mistake it for one.
        """
        assert describe_dropped_clauses('ruff check src/', 'ruff check', 'ruff check') == ((), False)

    @pytest.mark.parametrize(
        ('raw', 'retained', 'keyword'),
        [
            ('ruff check src/ || python3 x.py', 'ruff check', 'ruff check'),
            ('npx pyright ; python3 y.py', 'npx pyright', 'pyright'),
            ('uv run pytest tests/ | tee log', 'uv run pytest', 'pytest'),
        ],
        ids=['or', 'semicolon', 'pipe'],
    )
    def test_non_and_operator_chain_reports_one_clause(self, raw, retained, keyword):
        """The segment view cannot see a `||` / `;` / `|` chain — one `&&` segment.

        Without the remainder fallback the record would read "dropped 0
        trailing chain clause(s)" on a path only reached because
        ``has_unpreserved_chain_clauses`` reported a REAL drop — a record that
        contradicts itself.
        """
        dropped, fan_out = describe_dropped_clauses(raw, retained, keyword)
        assert len(dropped) == 1
        assert fan_out is False

    def test_undecodable_dropped_clause_counts_as_a_fan_out(self):
        """Mirrors ``_segment_invokes_tool``'s ValueError->True.

        An unbalanced quote makes the clause undecodable, so it cannot be
        shown NOT to re-invoke the tool. Treat it as the quiet fan-out case
        rather than shouting a sibling-check claim that may be false.
        """
        dropped, fan_out = describe_dropped_clauses(
            'ruff check src/ && python3 "x.py', 'ruff check', 'ruff check',
        )
        assert dropped == ('python3 "x.py',)
        assert fan_out is True


# ---------------------------------------------------------------------------
# split_and_chain_segments — the EXECUTION-layer sibling of split_chain_tail
# (task 3338 / esc-3062-2).
# ---------------------------------------------------------------------------


class TestSplitAndChainSegments:
    """split_and_chain_segments(raw) -> list[ChainSegment] | None — the ACCEPT contract.

    Where ``split_chain_tail`` decides WHICH command a scoper renders (the
    DECISION layer, tasks 3061/3218), this decides HOW an already-decided
    chain is EXECUTED: as N independently-run commands instead of one
    shell-short-circuited string. Segments are emitted as verbatim byte-slices
    of the input — nothing is re-rendered — and literal `cd X` clauses are
    folded into a running relative cwd rather than executed.
    """

    def test_root_test_command_yields_one_segment_per_subproject(self):
        """The committed fleet chain decomposes into its runnable clauses.

        One `cd <subproject> && pytest` pair per member, then the clauses run
        at the root after `cd ..`: the cockpit subshell, the `tests/scripts/`
        clause — the one esc-3062-2 reports never ran because an earlier
        subproject's red short-circuited the shell — and `tests/repo_guards/`.
        """
        segments = split_and_chain_segments(ROOT_TEST_COMMAND)
        assert segments is not None
        assert [(s.cwd_rel, s.command) for s in segments] == list(_EXPECTED_ROOT_TEST_SEGMENTS)

    def test_cockpit_subshell_is_one_atomic_segment(self):
        """The `( ... )` group is never split on its interior `&&`."""
        segments = split_and_chain_segments(ROOT_TEST_COMMAND)
        assert segments is not None
        positions = [i for i, s in enumerate(segments) if s.command == FLEET_COCKPIT_TEST_CLAUSE]
        assert len(positions) == 1, f'expected exactly one cockpit segment, at {positions}'
        (cockpit,) = positions
        assert segments[cockpit].cwd_rel == '.'
        # A subshell's own `cd cockpit` never escapes it, so the NEXT segment
        # is still at the worktree root.
        assert cockpit + 1 < len(segments), 'the cockpit subshell must not end the chain'
        assert segments[cockpit + 1].cwd_rel == '.'

    def test_tests_scripts_segment_is_recovered_intact(self):
        """The clause esc-3062-2 is about, addressable on its own."""
        segments = split_and_chain_segments(ROOT_TEST_COMMAND)
        assert segments is not None
        assert [s.command for s in segments if 'tests/scripts/' in s.command] == [
            FLEET_SCRIPTS_TEST_CLAUSE,
        ]

    @pytest.mark.parametrize(
        'raw',
        [ROOT_TEST_COMMAND, ROOT_LINT_COMMAND, ROOT_TYPE_CHECK_COMMAND],
        ids=['root-test', 'root-lint', 'root-type-check'],
    )
    def test_every_command_is_a_verbatim_byte_slice_in_order(self, raw):
        """No re-rendering: each command occurs VERBATIM in *raw*, in order.

        Leans on ``split_top_level_and``'s documented losslessness — the
        decomposition consumes nothing but the `&&` separators (and the folded
        `cd` clauses), so a segment can be handed to the shell exactly as the
        operator wrote it.
        """
        segments = split_and_chain_segments(raw)
        assert segments is not None
        cursor = 0
        for segment in segments:
            found = raw.find(segment.command, cursor)
            assert found >= cursor, (
                f'{segment.command!r} is not a verbatim slice of the input at or '
                f'after offset {cursor}'
            )
            cursor = found + len(segment.command)

    def test_labels_are_unique_and_filename_safe(self):
        """Labels become per-segment streamed-log filenames, so they must not collide.

        Every clause after `cd ..` shares cwd `.` (the cockpit subshell,
        `tests/scripts/`, `tests/repo_guards/`), so the position suffix is what
        keeps ``attempt-N.__fallback__.test.<label>.log`` distinct.
        """
        segments = split_and_chain_segments(ROOT_TEST_COMMAND)
        assert segments is not None
        labels = [s.label for s in segments]
        assert len(set(labels)) == len(labels)
        for position, label in enumerate(labels, start=1):
            assert label.endswith(f'-{position}'), f'{label!r} lacks its position suffix'
            assert re.fullmatch(r'[A-Za-z0-9._-]+', label), f'{label!r} is not filename-safe'
        root_labels = [s.label for s in segments if s.cwd_rel == '.']
        assert len(root_labels) >= 2, (
            'the fleet chain must have several segments at cwd . for this test to mean anything'
        )

    def test_label_is_the_cwd_name_then_the_position(self):
        """The label FORMAT: cwd name (`root` at the worktree root), then `-<1-based position>`."""
        segments = split_and_chain_segments(
            'cd a && pytest x && cd ../b-c && pytest y && cd .. && pytest z && pytest w'
        )
        assert segments is not None
        assert [s.label for s in segments] == ['a-1', 'b-c-2', 'root-3', 'root-4']

    def test_root_lint_command_yields_two_root_cwd_segments(self):
        """A chain with no `cd` at all still segments — both clauses at the root."""
        segments = split_and_chain_segments(ROOT_LINT_COMMAND)
        assert segments is not None
        assert [s.cwd_rel for s in segments] == ['.', '.']
        assert [s.label for s in segments] == ['root-1', 'root-2']
        assert segments[0].command.startswith('uv run ruff check ')
        assert segments[1].command.startswith('python3 fused-memory/scripts/')

    def test_root_type_check_command_folds_relative_cds(self):
        """`cd ../orchestrator` resolves against the accumulated cwd, not the root."""
        segments = split_and_chain_segments(ROOT_TYPE_CHECK_COMMAND)
        assert segments is not None
        assert [s.cwd_rel for s in segments] == list(FLEET_TYPE_CHECK_MEMBERS)
        assert [s.command for s in segments] == ['npx pyright'] * len(FLEET_TYPE_CHECK_MEMBERS)

    def test_chain_segment_is_a_frozen_dataclass(self):
        """Segments are inert value objects — the runner must not mutate them."""
        assert dataclasses.is_dataclass(ChainSegment)
        segment = ChainSegment(cwd_rel='shared', command='uv run pytest tests/', label='shared-1')
        with pytest.raises(dataclasses.FrozenInstanceError):
            segment.cwd_rel = 'escalation'  # type: ignore[misc]


class TestSplitAndChainSegmentsRefuses:
    """The REFUSE contract — ``None`` on anything not faithfully reproducible.

    Paired with ``TestSplitAndChainSegments`` in the same accept/reject shape
    ``TestSplitChainTail`` uses, and for the same reason: a REFUSE costs only
    the status quo (the caller runs the raw chain exactly as today, `&&`
    short-circuit and all), while a false ACCEPT runs a CORRUPTED command — a
    spurious RED that is strictly worse than the bug task 3338 fixes.

    Note what is deliberately NOT a refusal: the control operators `||`, `;`
    and `&&` INSIDE a balanced `( ... )` group, which the committed fleet
    chain's cockpit clause depends on.
    """

    @pytest.mark.parametrize(
        'raw',
        [
            'cd shared && uv run pytest "tests/ && cd ../orchestrator && npx pyright',
            "cd shared && uv run pytest 'tests/ && cd ../orchestrator && npx pyright",
            'cd shared && ( uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd shared && uv run pytest tests/ ) && cd ../orchestrator && npx pyright',
        ],
        ids=[
            'unbalanced-double-quote',
            'unbalanced-single-quote',
            'unbalanced-open-paren',
            'unbalanced-close-paren',
        ],
    )
    def test_refuses_unbalanced_quote_or_paren(self, raw):
        """A string this cannot even scan was never safely decomposable."""
        assert split_and_chain_segments(raw) is None

    @pytest.mark.parametrize(
        'raw',
        [
            'cd shared && uv run pytest a/ ; uv run pytest b/ && cd ../orchestrator && npx pyright',
            'cd shared && uv run pytest a/ || true && cd ../orchestrator && npx pyright',
            'cd shared && uv run pytest a/ | tee out.log && cd ../orchestrator && npx pyright',
            'cd shared && uv run pytest a/ & sleep 1 && cd ../orchestrator && npx pyright',
        ],
        ids=['semicolon', 'or-list', 'pipe', 'lone-ampersand-background'],
    )
    def test_refuses_depth_zero_control_operators(self, raw):
        """`;`, `||`, `|` and a lone `&` at depth 0 break per-segment rc attribution.

        Each one means a clause's exit status is no longer the clause's own —
        so running it as an independent segment would report the wrong verdict.
        Same reject vocabulary ``_NON_AND_CHAIN_TOKENS`` supplies to
        ``split_chain_tail``.
        """
        assert split_and_chain_segments(raw) is None

    def test_control_operators_inside_a_paren_group_are_not_refusals(self):
        """The cockpit clause's own `||` and `;` live at depth 1 — accepted, atomic."""
        raw = f'cd shared && uv run pytest tests/ && cd .. && {FLEET_COCKPIT_TEST_CLAUSE}'
        segments = split_and_chain_segments(raw)
        assert segments is not None
        assert [s.cwd_rel for s in segments] == ['shared', '.']
        assert segments[1].command == FLEET_COCKPIT_TEST_CLAUSE

    def test_quoted_control_operators_are_not_refusals(self):
        """A `|`/`;`/`&&` inside quotes is an ARGUMENT, never an operator."""
        raw = (
            "cd shared && uv run pytest tests/ -k 'a|b' && cd ../orchestrator"
            ' && npx pyright --outputjson "a;b"'
        )
        segments = split_and_chain_segments(raw)
        assert segments is not None
        assert [s.cwd_rel for s in segments] == ['shared', 'orchestrator']
        assert segments[0].command == "uv run pytest tests/ -k 'a|b'"

    @pytest.mark.parametrize(
        'raw',
        [
            'cd $SUBPROJECT && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd "$D" && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd shared* && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd share? && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd $(cat where.txt) && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd `cat where.txt` && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd - && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd -- && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd ~/proj && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd ~ && uv run pytest tests/ && cd ../orchestrator && npx pyright',
        ],
        ids=[
            'bare-variable',
            'quoted-variable',
            'star-glob',
            'question-glob',
            'command-substitution',
            'backtick-substitution',
            'dash-oldpwd',
            'double-dash-home',
            'tilde-path',
            'bare-tilde',
        ],
    )
    def test_refuses_non_literal_cd_argument(self, raw):
        """A cwd this cannot resolve LITERALLY would run a segment in the wrong dir.

        Refusing is the only safe disposition: the alternative is expanding the
        shell's own semantics here, which is exactly the parser this helper
        exists to avoid writing.

        The `-` / `--` / `~` cases (task 3338 amendment) are the ones that LOOK
        literal: bash sends `cd -` to $OLDPWD and `cd --` to $HOME, and no
        tilde is expanded when a path is handed to ``_run_cmd`` as ``cwd=``.
        Folding any of them in would spawn every later segment against a
        non-existent directory, which ``_run_cmd`` swallows into
        ``1, 'Command failed: ...'`` — a spurious red attributed to the
        SUBPROJECT rather than to the mis-resolved cwd.
        """
        assert split_and_chain_segments(raw) is None

    @pytest.mark.parametrize(
        'raw',
        [
            'export UV_CACHE_DIR=/tmp/c && cd shared && uv run pytest tests/'
            ' && cd ../orchestrator && uv run pytest tests/',
            'source .venv/bin/activate && uv run pytest a/ && uv run pytest b/',
            '. .venv/bin/activate && uv run pytest a/ && uv run pytest b/',
            'set -e && uv run pytest a/ && uv run pytest b/',
            'unset PYTHONPATH && uv run pytest a/ && uv run pytest b/',
            'shopt -s globstar && uv run pytest a/ && uv run pytest b/',
            'umask 022 && uv run pytest a/ && uv run pytest b/',
            'trap cleanup EXIT && uv run pytest a/ && uv run pytest b/',
            'alias p=pytest && uv run pytest a/ && uv run pytest b/',
            'eval setup-env && uv run pytest a/ && uv run pytest b/',
            'pushd shared && uv run pytest a/ && popd && uv run pytest b/',
            'FOO=1 cd shared && uv run pytest a/ && uv run pytest b/',
            'UV_CACHE_DIR=/tmp/c uv run pytest a/ && uv run pytest b/',
        ],
        ids=[
            'export', 'source', 'dot-source', 'set', 'unset', 'shopt', 'umask',
            'trap', 'alias', 'eval', 'pushd', 'assignment-prefix-hiding-a-cd',
            'assignment-prefix-alone',
        ],
    )
    def test_refuses_clauses_that_mutate_shell_state(self, raw):
        """State set for LATER clauses cannot survive one-`bash -c`-per-segment.

        Task 3338 amendment. Every segment is spawned in its OWN shell, so an
        `export`/`source`/`set -e` clause's effect is DISCARDED and each later
        segment runs in an environment the operator never configured — a
        spurious red, or (for an env-tightening clause) a wrong verdict, with
        no signal that the command had been reinterpreted. The committed
        dark-factory chain has none of these shapes, but ``segment_chained_test``
        is passed on the generic fallback path, which runs whatever
        ``test_command`` ANY targeted project's config carries.

        ``FOO=1 cd shared`` is the sharpest case: the assignment prefix hides
        the `cd` from ``_literal_cd_target``, so without this guard the clause
        became a no-op SEGMENT and every later segment silently ran at the
        worktree ROOT instead of ``shared/``.
        """
        assert split_and_chain_segments(raw) is None

    def test_state_mutation_inside_a_paren_group_is_not_a_refusal(self):
        """A subshell's own `export` cannot escape it, so the group stays runnable.

        Guards the leading-word scope of the check: scanning the WHOLE clause
        text for a builtin would refuse the committed fleet chain's cockpit
        group on sight, costing the fix for no safety gain.
        """
        raw = 'cd shared && uv run pytest a/ && ( export FOO=1 && uv run pytest b/ )'
        segments = split_and_chain_segments(raw)
        assert segments is not None
        assert [s.cwd_rel for s in segments] == ['shared', 'shared']
        assert segments[1].command == '( export FOO=1 && uv run pytest b/ )'

    @pytest.mark.parametrize(
        'raw',
        [
            './run-tests.sh && uv run pytest a/ && uv run pytest b/',
            'cdk deploy && uv run pytest a/ && uv run pytest b/',
            'uv run pytest a/ --export-junit && uv run pytest b/',
        ],
        ids=['dot-slash-script', 'cdk-not-cd', 'export-as-a-flag'],
    )
    def test_leading_word_match_is_exact_not_a_prefix(self, raw):
        """`./run.sh` is not the `.` builtin and `--export-junit` is not `export`."""
        assert split_and_chain_segments(raw) is not None

    @pytest.mark.parametrize(
        'raw',
        [
            'cd && uv run pytest tests/ && cd ../orchestrator && npx pyright',
            'cd shared orchestrator && uv run pytest tests/ && cd ../x && npx pyright',
        ],
        ids=['cd-no-argument', 'cd-two-arguments'],
    )
    def test_refuses_cd_with_wrong_arity(self, raw):
        """A bare `cd` goes $HOME and `cd a b` is a substitution — neither is foldable."""
        assert split_and_chain_segments(raw) is None

    def test_refuses_absolute_cd(self):
        """Segments run under ``worktree / cwd_rel``; an absolute cwd escapes it."""
        raw = 'cd /tmp && uv run pytest tests/ && cd /var && uv run pytest other/'
        assert split_and_chain_segments(raw) is None

    def test_refuses_cwd_escaping_above_the_worktree_root(self):
        """The accumulated cwd must never normalise to something above the root."""
        raw = 'cd shared && uv run pytest tests/ && cd ../.. && uv run pytest elsewhere/'
        assert split_and_chain_segments(raw) is None

    @pytest.mark.parametrize(
        'raw',
        [
            'uv run pytest tests/ --timeout=300',
            'cd shared && uv run pytest tests/',
            "uv run pytest tests/ -k 'a && b'",
        ],
        ids=['no-and-at-all', 'one-runnable-clause-after-cd-fold', 'and-only-inside-quotes'],
    )
    def test_refuses_fewer_than_two_runnable_segments(self, raw):
        """Nothing is gained by "segmenting" a single command.

        The whole point is running LATER clauses a red earlier one would skip,
        so a chain with one runnable clause has no short-circuit to fix and the
        status quo is already correct. The quoted case doubles as proof that
        `&&` inside quotes is never a split point.
        """
        assert split_and_chain_segments(raw) is None

    def test_refuse_neither_mutates_nor_partially_consumes_the_input(self):
        """A REFUSE is total and side-effect free — no half-decomposed state.

        Pinned by re-running a REFUSE and then an ACCEPT through the same
        helper: the reject must leave no residue that changes the next answer.
        """
        bad = 'cd shared && uv run pytest a/ ; uv run pytest b/ && cd ../orchestrator && npx pyright'
        before = str(bad)
        assert split_and_chain_segments(bad) is None
        assert bad == before
        assert split_and_chain_segments(bad) is None
        good = split_and_chain_segments(ROOT_TEST_COMMAND)
        assert good is not None
        assert len(good) == len(_EXPECTED_ROOT_TEST_SEGMENTS)


class TestSplitAndChainSegmentsLiveConfigDrift:
    """The LIVE root ``test_command`` must stay segmentable, whatever it becomes.

    Distinct from the corpus drift gate: ``test_verify_config_corpus.py``
    pins ``ROOT_TEST_COMMAND == dark-factory-orchestrator.yaml::test_command``
    (task 3220), so "the constant is still the live value" is asserted there,
    once, for every corpus scalar. What is NOT covered there — and is asserted
    here — is a property of the live STRING rather than of the copy: the
    fallback verify runs the live chain, so if a future yaml edit made it
    unsegmentable the ACCEPT tests above would keep passing on the corpus
    constant while the real chain silently regained the `&&` short-circuit
    esc-3062-2 reports.
    """

    @staticmethod
    def _live_test_command() -> str:
        return load_config_scalar(DF_CONFIG_PATH, 'test_command')

    def test_live_chain_stays_segmentable(self):
        """A future yaml edit must not return the fallback chain to an opaque one.

        The fallback runs the LIVE string, so this — not the corpus constant —
        is what pins that a task's own tests can still be reached when an
        earlier subproject is red.
        """
        segments = split_and_chain_segments(self._live_test_command())
        assert segments is not None, (
            'dark-factory-orchestrator.yaml:test_command is no longer segmentable, '
            'so the fallback verify would run it as one &&-chain again and an '
            "earlier subproject's red would skip every later subproject (task 3338)."
        )
        assert len(segments) >= 2
        assert any('tests/scripts/' in s.command for s in segments), (
            "the live chain no longer carries a 'tests/scripts/' clause the "
            'segmenter can run independently (esc-3062-2)'
        )


class TestLiveModuleTestCommandTargetsExistOnDisk:
    """Every target a LIVE module ``test_command`` parses to must be a real path.

    Task 5408. Sibling in kind to
    ``TestSplitAndChainSegmentsLiveConfigDrift`` above — a property of the
    live config STRINGS rather than of the corpus copies — but swept across
    every module config rather than pinned on the root one, because a module
    config is where a new pytest flag actually gets written.

    WHAT IT CATCHES. ``_split_pytest_args`` binds a value flag to its value
    only when the flag is listed in ``_PYTEST_VALUE_FLAGS``. An unlisted
    value-taking flag therefore donates its VALUE to ``targets`` as a
    "phantom target", and leaves the flag itself value-less as soon as a
    later ``base_flags`` append renders between them. Measured on this tree
    on the live ``scripts`` command before the fix::

        parse_config_command(tc).targets
        # ('tests/scripts/', 'scripts/tests/', 'loadgroup')

    WHY NOT THE ROUND-TRIP CHECK. The obvious guard — "the rendered argv is
    unchanged modulo ordering" — was measured VACUOUS. Stranding a value does
    not change the token MULTISET; ``loadgroup`` is merely reclassified from
    flag-value to target. So
    ``sorted(shlex.split(render(parse(cmd)))) == sorted(shlex.split(cmd))``
    evaluates TRUE on the broken tree, with and without the ``--junitxml``
    injection, and would pin nothing. On-disk existence is decisive instead,
    and it generalises to the whole unlisted-value-flag class rather than to
    ``--dist`` alone. The shape is already established in-repo:
    ``tests/scripts/test_skills_module_config_decision.py::_pytest_targets``.
    """

    @staticmethod
    def _swept() -> list[tuple[str, str, VerifyCmd]]:
        """``[(prefix, test_command, parsed)]`` for every module config with one."""
        swept = []
        for prefix, module_config in _discover_module_configs(REPO_ROOT).items():
            command = module_config.test_command
            if not command:
                continue
            swept.append((prefix, command, parse_config_command(command)))
        return swept

    def test_every_parsed_target_exists_on_disk(self):
        """A parsed target names a path pytest will open, so it must be one."""
        swept = self._swept()
        for prefix, command, parsed in swept:
            # Resolve against the command's OWN cwd, not bare REPO_ROOT: a
            # `uv run --directory <module>` command names targets relative to
            # that module. `parse_config_command` has already extracted it as
            # `cwd_rel` (None for a root-bound command, e.g. `scripts`), which
            # is the structured equivalent of the --directory scan the
            # test_skills_module_config_decision.py precedent does by hand.
            base = REPO_ROOT / (parsed.cwd_rel or '')
            for target in parsed.targets:
                path = base / target.split('::', 1)[0]
                assert path.exists(), (
                    f"the {prefix!r} module's test_command names target "
                    f'{target!r}, which does not exist under {base} '
                    f'(task 5408). Either that config carries a stale target '
                    f'— which makes pytest exit non-zero on every verify leg '
                    f'that runs it — or a value-taking flag is missing from '
                    f'verify_cmd._PYTEST_VALUE_FLAGS and this is its VALUE '
                    f'admitted as a target, in which case the flag is also '
                    f'rendering value-less. Add the flag to that set; do not '
                    f'filter the phantom out here.\n'
                    f'  command: {command!r}\n'
                    f'  targets: {parsed.targets}'
                )

    def test_the_sweep_reaches_every_module_test_command(self):
        """No module's command may escape the check by parsing to nothing.

        The sweep asserts a property of ``targets``, so a command that comes
        back raw-retained (unstructurable ``&&`` chain) or classified as some
        other tool would pass it VACUOUSLY — zero targets, zero assertions.
        Measured today: all nine discovered module configs parse structured
        and PYTEST. Pinning that here means such a change reds loudly instead
        of silently dropping a module out of the guard above.
        """
        swept = self._swept()
        assert swept, (
            f'no module config under {REPO_ROOT} declares a test_command, so '
            f'the target-existence sweep above is vacuous (task 5408).'
        )
        unstructured = [
            (prefix, command)
            for prefix, command, parsed in swept
            if parsed.tool is not ToolKind.PYTEST or parsed.raw is not None
        ]
        assert not unstructured, (
            f'these module test_commands no longer parse to a structured '
            f'pytest command, so their targets are unchecked by '
            f'test_every_parsed_target_exists_on_disk: {unstructured}. '
            f'Either restore a structurable single-tool command, or extend '
            f'that test to state what its targets mean for the new shape.'
        )


# ---------------------------------------------------------------------------
# Versioned npx package spec (task 3931 / esc-3805-1)
# ---------------------------------------------------------------------------

# The pinned spelling this task introduces into dark-factory-orchestrator.yaml's
# type_check_command. Kept as a LOCAL literal rather than derived from the
# corpus so these guards state the parse/render contract independently of
# whichever version the fleet chain happens to pin today.
_PINNED = 'npx pyright@1.1.408'


class TestVersionedNpxPyrightSpec:
    """``npx pyright@<version>`` must parse, render and classify as pyright.

    Task 3931 / esc-3805-1. Pinning the npx package version in the YAML is
    load-bearing only if the pin SURVIVES this module's parse/render pipeline.
    It does not today, and the failure is silent.

    MEASURED on this branch, before the step-4 change:

        parse_config_command('npx pyright@1.1.408')
            -> tool=ToolKind.NPX, wrappers=(), targets=('pyright@1.1.408',)

    Two consequences, both wrong:

      * the command is no longer recognised as a pyright invocation at all, so
        every pyright-keyed code path (``_segment_invokes_tool`` and through it
        ``split_chain_tail``) stops matching it;
      * ``scope_to`` treats the version token as a TARGET and REPLACES it —
        ``render(scope_to(parse_config_command(_PINNED), ['a/b.py']))``
        measured as ``'npx a/b.py'``, i.e. the pyright invocation is deleted
        outright and the gate silently runs bare ``npx`` against a file.

    ``render`` round-tripping the pinned string is therefore NOT on its own
    evidence of correctness — it round-trips today only because ToolKind.NPX
    carries the whole spec through ``targets`` verbatim. The guard is the
    CONJUNCTION of the round-trip with the tool classification, which is how
    each test below is written.

    The change these pin is strictly ADDITIVE: the bare ``npx pyright``
    spelling must keep parsing, rendering and scoping exactly as today (the
    last test), so the ~65 existing bare-spelling assertions in this repo stay
    green.
    """

    def test_versioned_spec_parses_as_pyright_behind_npx(self):
        cmd = parse_config_command(_PINNED)
        assert cmd.tool is ToolKind.PYRIGHT, (
            f'{_PINNED!r} parsed as {cmd.tool!r}, not ToolKind.PYRIGHT (task '
            '3931) — _parse_single_segment matches the npx package token by '
            "EXACT equality (rest[1:2] == ['pyright']), so any @version "
            'suffix falls through to the ToolKind.NPX branch and the command '
            'stops being recognised as pyright'
        )
        assert cmd.wrappers == ('npx',)
        assert cmd.tool_version == '1.1.408', (
            f'{_PINNED!r} parsed without carrying its package version (task '
            '3931) — the version must be recoverable on the VerifyCmd or '
            'render() cannot reproduce it from _TOOL_HEAD'
        )
        assert cmd.targets == ()
        assert cmd.raw is None

    def test_versioned_spec_round_trips_as_a_pyright_command(self):
        """Byte-identical render, FROM a pyright-classified VerifyCmd."""
        for raw in (_PINNED, f'{_PINNED} some/file.py'):
            cmd = parse_config_command(raw)
            assert cmd.tool is ToolKind.PYRIGHT, (
                f'{raw!r} must classify as pyright for this round-trip to mean '
                'anything — ToolKind.NPX round-trips it vacuously by carrying '
                'the whole spec in targets (task 3931)'
            )
            assert render(cmd) == raw, (
                f'render(parse_config_command({raw!r})) == {render(cmd)!r} '
                '(task 3931) — render rebuilds the head from '
                "_TOOL_HEAD[ToolKind.PYRIGHT] = 'pyright', so the @version is "
                'unrecoverable unless render consults the parsed version'
            )

    def test_scope_to_keeps_the_version_and_replaces_only_targets(self):
        cmd = parse_config_command(_PINNED)
        scoped = render(scope_to(cmd, ['a/b.py']))
        assert scoped == f'{_PINNED} a/b.py', (
            f'scope_to on the pinned spec rendered {scoped!r} (task 3931). '
            "MEASURED before the fix: 'npx a/b.py' — classified as "
            'ToolKind.NPX, the version token sits in targets and scope_to '
            'REPLACES it, deleting the pyright invocation entirely and '
            'running bare npx against the touched file'
        )

    def test_pinned_and_unpinned_chains_get_the_same_tail_verdict(self):
        """The pin must not flip ``split_chain_tail``'s accept/reject decision.

        The fleet TYPE chain is a cwd-sequenced same-tool fan-out, which the
        gate REJECTS (``_verify_config_corpus``'s
        ``test_real_config_corpus_keeps_its_exact_disposition``, root-type-check
        -> preserves=False). Pinning the version must not turn that into an
        ACCEPT: a rejected chain falls through to the caller's
        truncate-at-keyword path, an accepted one preserves a tail, and
        silently swapping between them would change what the gate actually
        runs.
        """
        pinned_chain = ROOT_TYPE_CHECK_COMMAND.replace('npx pyright', _PINNED)
        assert pinned_chain != ROOT_TYPE_CHECK_COMMAND, (
            'the pinned-chain fixture rewrote nothing (task 3931) — this '
            'parity guard would compare a string against itself'
        )

        assert _segment_invokes_tool(_PINNED, 'pyright') is True, (
            f'_segment_invokes_tool({_PINNED!r}, "pyright") is False (task '
            '3931) — the npx-head check compares the package token by exact '
            'equality, so a pinned clause reads as "does not invoke pyright" '
            "and split_chain_tail's later-segment scan stops seeing it"
        )
        assert _segment_invokes_tool(f'{_PINNED} src/', 'pyright') is True

        unpinned_prefix, unpinned_tail = split_chain_tail(ROOT_TYPE_CHECK_COMMAND, 'pyright')
        pinned_prefix, pinned_tail = split_chain_tail(pinned_chain, 'pyright')
        assert bool(pinned_tail) is bool(unpinned_tail) is False
        assert pinned_prefix == pinned_chain
        assert unpinned_prefix == ROOT_TYPE_CHECK_COMMAND

    def test_bare_spelling_is_unchanged(self):
        """Regression floor: the unpinned spelling parses/renders exactly as today.

        Deliberately asserts ONLY properties that already hold before step-4,
        so it is GREEN today and can only go red if that change stopped being
        additive.
        """
        cmd = parse_config_command('npx pyright')
        assert cmd.tool is ToolKind.PYRIGHT
        assert cmd.wrappers == ('npx',)
        assert render(cmd) == 'npx pyright'
        assert render(scope_to(cmd, ['a/b.py'])) == 'npx pyright a/b.py'
        assert _segment_invokes_tool('npx pyright', 'pyright') is True

    def test_bare_spelling_carries_no_version(self):
        """The new field defaults to None, so VerifyCmd equality/replace() is preserved.

        Separated from the regression floor above precisely because it is NOT
        a property that holds today: ``tool_version`` does not exist yet, so
        this is RED for the missing-field reason while the floor stays green.
        """
        assert parse_config_command('npx pyright').tool_version is None
        assert parse_config_command('pyright src/').tool_version is None
        assert VerifyCmd(tool=ToolKind.PYRIGHT).tool_version is None
