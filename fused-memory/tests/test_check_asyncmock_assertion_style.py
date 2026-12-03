"""Tests for check_asyncmock_assertion_style.py lint checker.

Tests for the AST-based lint check that flags assert_not_called() when the same function
also contains assert_not_awaited(). See task 673 (lint guard replacing task-571 meta-test).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _fm_helpers import load_script_module

pytestmark = pytest.mark.medium

# Load the checker script via importlib to avoid sys.path pollution.
# fused-memory/scripts/ is not on PYTHONPATH per pyproject.toml (pythonpath=['src']).
SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'check_asyncmock_assertion_style.py'


_checker = load_script_module(SCRIPT_PATH, mod_name='check_asyncmock_assertion_style')
find_violations = _checker.find_violations


class TestFindViolationsBasicDetection:
    """Core detection: flag assert_not_called in functions that also use assert_not_awaited."""

    def test_flags_assert_not_called_when_same_function_has_assert_not_awaited(self):
        """Single assert_not_called alongside assert_not_awaited in the same function."""
        source = '''\
class TestMyClass:
    async def test_mixed_assertions(self):
        backend = object()
        backend.foo.assert_not_called()
        backend.bar.assert_not_awaited()
'''
        violations = find_violations(source, 'test_example.py')
        assert len(violations) == 1
        v = violations[0]
        assert v.filename == 'test_example.py'
        assert v.lineno == 4  # line of assert_not_called
        assert 'assert_not_awaited' in v.message


class TestFindViolationsNegativeCases:
    """Precision tests: no violations when both styles do NOT coexist in the same function."""

    def test_ignores_assert_not_called_when_function_has_no_assert_not_awaited(self):
        """Function with only assert_not_called — no violation."""
        source = '''\
def test_only_not_called():
    mock_a.method.assert_not_called()
    mock_b.other.assert_not_called()
'''
        violations = find_violations(source, 'test_only_not_called.py')
        assert violations == []

    def test_ignores_assert_not_awaited_when_function_has_no_assert_not_called(self):
        """Function with only assert_not_awaited — no violation."""
        source = '''\
async def test_only_not_awaited():
    backend.get_all_valid_edges.assert_not_awaited()
    backend.search.assert_not_awaited()
'''
        violations = find_violations(source, 'test_only_not_awaited.py')
        assert violations == []


class TestFindViolationsPerFunctionScoping:
    """Rule is per-function, not per-class or per-module."""

    def test_scopes_per_function_not_per_class_or_module(self):
        """Two methods in the same class — each style in a different method — no violation."""
        source = '''\
class TestMyClass:
    def method_a(self):
        backend.get_edges.assert_not_awaited()

    def method_b(self):
        backend.get_nodes.assert_not_called()
'''
        violations = find_violations(source, 'test_scoped.py')
        assert violations == []

    def test_module_level_functions_scoped_independently(self):
        """Module-level assert_not_awaited in func_a + assert_not_called in func_b — no violation."""
        source = '''\
def func_a():
    mock.foo.assert_not_awaited()

def func_b():
    mock.bar.assert_not_called()
'''
        violations = find_violations(source, 'test_module_scoped.py')
        assert violations == []


class TestFindViolationsNestedFunctions:
    """Inner function assertions must not leak into the outer function's tally."""

    def test_inner_assert_not_awaited_does_not_pollute_outer_scope(self):
        """Outer has assert_not_called only; inner nested has assert_not_awaited only — no violation."""
        source = '''\
async def outer():
    mock.a.assert_not_called()

    async def inner():
        mock.b.assert_not_awaited()
'''
        violations = find_violations(source, 'test_nested.py')
        assert violations == []

    def test_inner_assert_not_called_does_not_pollute_outer_scope(self):
        """Outer has assert_not_awaited only; inner nested has assert_not_called only — no violation."""
        source = '''\
async def outer():
    mock.a.assert_not_awaited()

    async def inner():
        mock.b.assert_not_called()
'''
        violations = find_violations(source, 'test_nested_flip.py')
        assert violations == []

    def test_nested_function_itself_can_violate(self):
        """Inner function mixing both styles produces a violation scoped to the inner function."""
        source = '''\
def outer():
    mock.a.assert_not_awaited()

    def inner():
        mock.b.assert_not_called()
        mock.c.assert_not_awaited()
'''
        violations = find_violations(source, 'test_inner_violation.py')
        # inner() mixes both styles; outer() only has assert_not_awaited — outer is clean
        assert len(violations) == 1
        assert violations[0].lineno == 5  # assert_not_called in inner()


class TestFindViolationsMultipleCallsPerFunction:
    """Every assert_not_called in a mixed function is flagged, not just the first."""

    def test_reports_multiple_assert_not_called_violations_in_same_function(self):
        """Three assert_not_called calls in one function with assert_not_awaited → 3 violations."""
        source = '''\
async def test_three_not_called():
    backend.get_all_valid_edges.assert_not_awaited()
    backend.a.assert_not_called()
    backend.b.assert_not_called()
    backend.c.assert_not_called()
'''
        violations = find_violations(source, 'test_multi.py')
        assert len(violations) == 3
        line_numbers = [v.lineno for v in violations]
        assert 3 in line_numbers  # backend.a.assert_not_called()
        assert 4 in line_numbers  # backend.b.assert_not_called()
        assert 5 in line_numbers  # backend.c.assert_not_called()
        for v in violations:
            assert v.filename == 'test_multi.py'
            assert 'assert_not_awaited' in v.message


# ---------------------------------------------------------------------------
# CLI integration tests (steps 11-16)
# ---------------------------------------------------------------------------

_MIXED_STYLE_SOURCE = '''\
async def test_mixed():
    backend.get_all_valid_edges.assert_not_awaited()
    backend.foo.assert_not_called()
'''

_CLEAN_SOURCE_DIFFERENT_FUNCS = '''\
def func_a():
    mock.a.assert_not_awaited()

def func_b():
    mock.b.assert_not_called()
'''


def _assert_violation_output(stdout: str, bad_file: Path) -> None:
    """Assert that checker stdout matches the violation-report contract.

    Checks: full bad_file path present, anchored line-3 reference present,
    assert_not_awaited keyword present, assert_not_called keyword present.

    Shared by TestCliExitCodes (sys.executable) and TestHooksIntegration
    Case 3 (python3 -I -S) so both tests track the same output contract
    from a single source of truth.
    """
    assert str(bad_file) in stdout, (
        f'Expected bad_file path in violation output, got: {stdout!r}'
    )
    assert f'{bad_file}:3:' in stdout, (
        f'Expected anchored line-3 reference in violation output, got: {stdout!r}'
    )
    assert 'assert_not_awaited' in stdout, (
        f'Expected assert_not_awaited in violation output, got: {stdout!r}'
    )
    assert 'assert_not_called' in stdout, (
        f'Expected assert_not_called in violation output, got: {stdout!r}'
    )


class TestCliExitCodes:
    """CLI exit-code contract: 1 on violations, 0 on clean input."""

    def test_cli_main_exits_nonzero_and_prints_violations_on_bad_file(self, tmp_path: Path):
        """Violations file → returncode 1, stdout contains path/lineno/keywords."""
        bad_file = tmp_path / 'test_bad.py'
        bad_file.write_text(_MIXED_STYLE_SOURCE)
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(bad_file)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        _assert_violation_output(result.stdout, bad_file)

    def test_cli_main_exits_zero_on_clean_file(self, tmp_path: Path):
        """Clean file (styles in different functions) → returncode 0, stdout empty."""
        clean_file = tmp_path / 'test_clean.py'
        clean_file.write_text(_CLEAN_SOURCE_DIFFERENT_FUNCS)
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(clean_file)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert result.stdout == ''


class TestCliDirectoryScan:
    """Directory-mode scans test_*.py and conftest.py recursively, ignores other .py files."""

    def test_cli_main_recursively_scans_directory_for_test_files_and_conftest(
        self, tmp_path: Path
    ):
        """Dir scan: test_example.py + conftest.py flagged; other_file.py ignored."""
        subdir = tmp_path / 'sub'
        subdir.mkdir()

        # Should be scanned and violate
        (subdir / 'test_example.py').write_text(_MIXED_STYLE_SOURCE)
        (subdir / 'conftest.py').write_text(_MIXED_STYLE_SOURCE)
        # Should NOT be scanned (not a test_*.py or conftest.py)
        (subdir / 'other_file.py').write_text(_MIXED_STYLE_SOURCE)

        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        output = result.stdout
        assert 'test_example.py' in output
        assert 'conftest.py' in output
        assert 'other_file.py' not in output


class TestRealTestsDirectoryIsClean:
    """Regression guard: fused-memory/tests/ must produce zero violations."""

    def test_real_fused_memory_tests_directory_is_clean_under_check(self):
        """fused-memory/tests/ contains no mixed assert_not_called/assert_not_awaited functions."""
        tests_dir = Path(__file__).parent
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), str(tests_dir)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f'Unexpected violations in fused-memory/tests/:\n{result.stdout}'
        )
        assert result.stdout == ''


class TestHooksIntegration:
    """hooks/project-checks must invoke the asyncmock style checker."""

    def test_hook_invokes_check_with_python3_not_uv_run(self):
        """The asyncmock check invocation must use a python3 token, not uv run, and target fused-memory/tests.

        Word-boundary regex r'\\bpython3(?:\\.\\d+)?\\b' accepts plain `python3`, versioned
        `python3.11`, and absolute paths like `/usr/bin/python3` or `/usr/bin/env python3`,
        while rejecting bare `python` (Python 2) or `mypython3` (word-boundary failure).

        The filter checks `'check_asyncmock_assertion_style.py' in line.split('#')[0]` so that
        the script name must appear in the non-comment portion of the line. This excludes both
        full-line bash comments (`# See check_asyncmock_assertion_style.py`) and inline comments
        (`echo ok # run check_asyncmock_assertion_style.py`). Without this, either comment form
        would land in invocation_lines and fail the python3/no-uv-run assertions on a benign edit.

        The `fused-memory/tests` scan-target assertion checks each line's non-comment portion
        (`line.split('#')[0]`) so that a comment-only occurrence like
        `# asyncmock assertion-style check (fused-memory/tests only)` does not satisfy it.
        The check is still at file level (not requiring the literal on the same line as the
        python3 invocation), so a future shell-variable refactor like
        `TESTS_DIR=fused-memory/tests; python3 .../check.py "$TESTS_DIR"` still passes —
        the literal appears in the hook file's non-comment code, just not on the python3 line.
        """
        hooks_path = Path(__file__).parent.parent.parent / 'hooks' / 'project-checks'
        content = hooks_path.read_text(encoding='utf-8')
        invocation_lines = [
            line for line in content.splitlines()
            if 'check_asyncmock_assertion_style.py' in line.split('#')[0]
        ]
        assert invocation_lines, 'No invocation of check_asyncmock_assertion_style.py found in hooks/project-checks'
        assert any('fused-memory/tests' in line.split('#')[0]  # Naive comment strip — safe for this literal
                   for line in content.splitlines()), (
            'Expected fused-memory/tests scan target in non-comment code in hooks/project-checks'
        )
        for line in invocation_lines:
            assert re.search(r'\bpython3(?:\.\d+)?\b', line), (
                f'Expected a python3 token (plain, versioned, or absolute path), got: {line!r}'
            )
            assert 'uv run' not in line, (
                f'Found uv run in asyncmock check invocation (should use plain python3): {line!r}'
            )

    def test_script_runs_under_isolated_python3_proves_stdlib_only(self, tmp_path: Path):
        """Running the script under python3 -I -S proves it imports only stdlib modules.

        `python3 -I` alone does NOT block venv site-packages on this machine (python 3.14,
        uv-managed venv): `-I` only disables *user* site-packages (implies `-s`), not system
        or venv site-packages.  `-I -S` additionally skips site.py, so venv site-packages are
        never added to sys.path — any accidental third-party import in the script would raise
        ModuleNotFoundError at interpreter startup, loudly failing this test.

        Requires `python3` on PATH — this mirrors the hook's runtime assumption
        (hooks/project-checks invokes the script via `python3 ...` without a full path).
        The test skips cleanly when `python3` is not found so CI environments without it
        surface 'skipped' rather than a confusing FileNotFoundError.

        Three cases are exercised under isolation:
          1. Empty directory: no test_*.py → zero targets → exit 0, empty stdout.
             Proves the stdlib-only invariant at interpreter startup.
          2. Non-empty directory: a clean test file → parse/scan runs → exit 0, empty stdout.
             Proves the parse/find_violations code paths also stay stdlib-only; a
             third-party import added inside a scan-triggered code path would still fail loudly.
          3. Violation file: bad test file → parse/scan runs → exit 1, stdout has violation.
             Proves the print-violations branch (script lines 172-173) also stays stdlib-only;
             a third-party import added only inside the violation-formatting code path would
             slip past Cases 1 and 2 but fail loudly here.
        """
        if shutil.which('python3') is None:
            pytest.skip('python3 not found on PATH — cannot verify hook runtime assumption')

        # --- Case 1: empty directory (startup + import isolation) ---
        # Uses PATH python3 (not sys.executable) on purpose: mirrors the hook's runtime.
        result = subprocess.run(
            ['python3', '-I', '-S', str(SCRIPT_PATH), str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f'Script exited non-zero under python3 -I -S (unexpected import or logic error):\n'
            f'  stdout: {result.stdout!r}\n'
            f'  stderr: {result.stderr!r}'
        )
        assert result.stdout == '', (
            f'Expected empty stdout (no scan targets in empty dir), got: {result.stdout!r}'
        )

        # --- Case 2: non-empty directory (parse/scan path isolation) ---
        # Ensures find_violations and AST-parsing paths also stay stdlib-only: a third-party
        # import inside a code path triggered only during scanning would slip past Case 1.
        clean_file = tmp_path / 'test_clean.py'
        clean_file.write_text(_CLEAN_SOURCE_DIFFERENT_FUNCS)
        result2 = subprocess.run(
            ['python3', '-I', '-S', str(SCRIPT_PATH), str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert result2.returncode == 0, (
            f'Script exited non-zero (non-empty scan) under python3 -I -S:\n'
            f'  stdout: {result2.stdout!r}\n'
            f'  stderr: {result2.stderr!r}'
        )
        assert result2.stdout == '', (
            f'Expected empty stdout (clean file, no violations), got: {result2.stdout!r}'
        )

        # --- Case 3: violation file (print-violations branch isolation) ---
        # Scans bad_file directly (not tmp_path) so this case is self-contained and
        # does not depend on Case 2's test_clean.py artifact remaining in tmp_path.
        bad_file = tmp_path / 'test_bad.py'
        bad_file.write_text(_MIXED_STYLE_SOURCE)
        result3 = subprocess.run(
            ['python3', '-I', '-S', str(SCRIPT_PATH), str(bad_file)],
            capture_output=True,
            text=True,
        )
        assert result3.returncode == 1, (
            f'Script should exit 1 (violations found) under python3 -I -S, got {result3.returncode}:\n'
            f'  stdout: {result3.stdout!r}\n'
            f'  stderr: {result3.stderr!r}'
        )
        _assert_violation_output(result3.stdout, bad_file)


class TestCliErrorHandling:
    """main() path/read-error handling: fail fast on missing explicit paths,
    accumulate mid-scan OSErrors without dropping already-collected violations.
    """

    def test_missing_explicit_file_path_fails_fast_with_exit_2(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        """A missing explicit path → exit 2, no scan work done (no read_text calls).

        bad_file is listed FIRST to prove Phase 1 validation runs across ALL
        paths before Phase 2 starts — even a valid-first ordering must skip
        the scan when a later explicit path is missing. The strongest
        "no scan work done" guarantee is that ``Path.read_text`` is NEVER
        invoked during a failed Phase 1, which we verify via a spy.
        """
        bad_file = tmp_path / 'test_bad.py'
        bad_file.write_text(_MIXED_STYLE_SOURCE)
        missing = tmp_path / 'nonexistent.py'  # deliberately NOT created

        real_read_text = Path.read_text
        read_text_calls: list[str] = []

        def spy_read_text(self, *args, **kwargs):
            read_text_calls.append(self.name)
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, 'read_text', spy_read_text)

        exit_code = _checker.main([str(bad_file), str(missing)])

        captured = capsys.readouterr()
        assert exit_code == 2
        assert 'nonexistent.py' in captured.err
        # No violations printed — Phase 2 never ran.
        assert captured.out == ''
        # Hard "no scan work done" guarantee: read_text was never called on
        # any scan target. Current broken main() fails this because it reads
        # bad_file before hitting the FileNotFoundError on the missing path.
        assert read_text_calls == [], (
            f'Phase 1 should fail fast before any read_text call, '
            f'but read_text was invoked on: {read_text_calls}'
        )

    def test_transient_os_error_does_not_hide_violations_from_other_files(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        """A mid-scan OSError on one file must not discard violations from other files.

        Both files are discovered via directory mode (rglob) so the failure
        routes through Phase 2, not Phase 1's explicit-path check.
        """
        good_file = tmp_path / 'test_good.py'
        good_file.write_text(_MIXED_STYLE_SOURCE)
        broken_file = tmp_path / 'test_broken.py'
        broken_file.write_text('# placeholder — read_text will be monkeypatched to raise')

        real_read_text = Path.read_text

        def fake_read_text(self, *args, **kwargs):
            if self.name == 'test_broken.py':
                raise OSError('simulated transient read error')
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, 'read_text', fake_read_text)

        exit_code = _checker.main([str(tmp_path)])

        captured = capsys.readouterr()
        # Read error → fatal exit precedence over plain violations exit (1).
        assert exit_code == 2
        # Violation from the readable file IS still reported.
        assert 'test_good.py' in captured.out
        assert 'assert_not_awaited' in captured.out
        # Read failure from the broken file is reported on stderr.
        assert 'test_broken.py' in captured.err
        assert 'simulated transient read error' in captured.err

    def test_undecodable_file_reports_on_stderr_and_keeps_other_violations(
        self, tmp_path: Path, capsys
    ):
        """Undecodable bytes are a read error (exit 2), not a traceback.

        The bad file is named to sort first, so an implementation that returned
        early on the read error would print no violations at all.
        """
        (tmp_path / 'test_a_unreadable.py').write_bytes(b'\xff\xfe not utf-8 at all\n')
        (tmp_path / 'test_b_violating.py').write_text(_MIXED_STYLE_SOURCE)

        assert _checker.main([str(tmp_path)]) == 2
        captured = capsys.readouterr()
        assert 'test_a_unreadable.py' in captured.err
        assert 'test_b_violating.py' in captured.out, (
            'a read error discarded violations collected from other files'
        )

    def test_violations_are_reported_in_sorted_file_and_line_order(
        self, tmp_path: Path, capsys
    ):
        """Output is sorted by (file, line) across files, whatever the argument order.

        The nested function's violation sits ABOVE the outer function's in the
        source, but ast.walk is breadth-first and reaches the outer one first.
        """
        z = tmp_path / 'test_z.py'
        z.write_text(
            'def outer():\n'
            '    def inner():\n'
            '        m.x.assert_not_called()\n'
            '        m.x.assert_not_awaited()\n'
            '    m.y.assert_not_awaited()\n'
            '    m.y.assert_not_called()\n'
        )
        a = tmp_path / 'test_a.py'
        a.write_text(_MIXED_STYLE_SOURCE)

        assert _checker.main([str(z), str(a)]) == 1
        printed = [
            (m.group(1), int(m.group(2)))
            for m in re.finditer(r'^(.+?):(\d+):\d+: ', capsys.readouterr().out, re.MULTILINE)
        ]
        assert printed == [(str(a), 3), (str(z), 3), (str(z), 6)]

    def test_explicit_non_test_file_is_still_scanned(self, tmp_path: Path, capsys):
        """An explicit path bypasses the directory globs.

        hooks/project-checks passes every staged .py under fused-memory/tests,
        helper modules included, so a helper must be scanned when named.
        """
        helper = tmp_path / '_helper.py'
        helper.write_text(_MIXED_STYLE_SOURCE)

        assert _checker.main([str(helper)]) == 1
        assert str(helper) in capsys.readouterr().out
