"""Stale debt rows in the package lint: deleting or renaming a baselined test file fails its own package's lint.

check_bare_magicmock_config.py's per-file budgets see only files that exist.
Its ``DEBT_AUDITS`` make each package's directory scan also report a Rule C or
Rule D row whose file the scan did not read, naming that row's deletion.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from _fm_helpers import load_script_module
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

_SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts'
_CHECKOUT_ROOT = Path(__file__).resolve().parents[2]

# Default module names, so the checker's own sibling imports share these module objects.
_lint_cli = load_script_module(_SCRIPTS / '_lint_cli.py')
_timing = load_script_module(_SCRIPTS / '_timing_dependence.py')
_checker = load_script_module(_SCRIPTS / 'check_bare_magicmock_config.py', mod_name='check_bare_magicmock_config')

_GONE = 'pkg/tests/test_gone.py'
_GONE_ENTRY = _lint_cli.DebtEntry(_GONE, 3)
_RULE_C = _checker.WALL_CLOCK_DEADLINE_AUDIT
_RULE_D = _timing.TIMING_DEPENDENCE_AUDIT


def _assert_offers_only_the_deletion(message: str) -> None:
    """Neither the overrun remedy ("Do NOT raise ...") nor the slack one ("lower ... from") applies to a stale row."""
    assert 'delete' in message
    assert 'Do NOT raise' not in message, message
    assert not re.search(r'\blower\b.*\bfrom\b', message), message


def _tmp_package(root: Path) -> None:
    (root / 'pkg' / 'tests').mkdir(parents=True)
    (root / 'pkg' / 'tests' / 'test_kept_stale_probe.py').write_text('def test_ok():\n    assert True\n')


class TestDebtAuditsRegistry:
    def test_the_checker_audits_rule_c_and_rule_d(self):
        assert _checker.DEBT_AUDITS == (_RULE_C, _RULE_D)

    def test_each_audit_holds_its_rules_own_baseline_anchored_at_the_checkout_root(self):
        """Rule C's baseline has no public spelling; test_check_bare_magicmock_config.py reads the same dict."""
        assert _RULE_D.baseline is _timing.TIMING_DEPENDENCE_BUDGETS
        assert set(_RULE_C.baseline.entries()) == {
            _lint_cli.DebtEntry(key, budget) for key, budget in _checker._WALL_CLOCK_DEADLINE_DEBT.items()
        }
        assert _RULE_C.root == _RULE_D.root == _CHECKOUT_ROOT


class TestStaleMessages:
    def test_rule_d_names_the_row_its_home_and_only_its_deletion(self):
        message = _RULE_D.build_stale_msg(_GONE_ENTRY)

        assert 'timing-dependence' in message
        assert f"TIMING_DEPENDENCE_DEBT['{_GONE}']" in message
        assert 'fused-memory/scripts/_timing_dependence_debt.py' in message
        _assert_offers_only_the_deletion(message)

    def test_rule_c_names_the_same_two_deletions_as_its_at_zero_slack(self):
        message = _RULE_C.build_stale_msg(_GONE_ENTRY)

        assert f"_WALL_CLOCK_DEADLINE_DEBT['{_GONE}']" in message
        assert 'fused-memory/scripts/check_bare_magicmock_config.py' in message
        assert '_EXPECTED_WALL_CLOCK_DEBT_PATHS' in message
        assert 'fused-memory/tests/test_check_bare_magicmock_config.py' in message
        _assert_offers_only_the_deletion(message)


class TestStaleRowEndToEnd:
    def test_a_missing_rule_d_row_reds_the_directory_scan_naming_its_deletion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        _tmp_package(tmp_path)
        audit = _lint_cli.DebtAudit(
            _lint_cli.DebtBaseline.from_mapping({_GONE: 3}), tmp_path, _RULE_D.build_stale_msg
        )
        monkeypatch.chdir(tmp_path)

        exit_code = _lint_cli.run_cli(
            ['pkg/tests'],
            description='stale-row probe',
            discover=_checker.discover_scan_targets,
            find_violations=_checker.find_violations,
            debt_audits=(audit,),
        )

        assert exit_code == 1
        out = capsys.readouterr().out
        assert out.startswith(f'{_GONE}:1:0: ')
        assert f"delete TIMING_DEPENDENCE_DEBT['{_GONE}']" in out

    def test_main_hands_the_checkers_audits_to_the_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        _tmp_package(tmp_path)
        audit = _lint_cli.DebtAudit(
            _lint_cli.DebtBaseline.from_mapping({_GONE: 1}), tmp_path, _RULE_C.build_stale_msg
        )
        monkeypatch.setattr(_checker, 'DEBT_AUDITS', (audit,))
        monkeypatch.chdir(tmp_path)

        assert _checker.main(['pkg/tests']) == 1
        assert f"_WALL_CLOCK_DEADLINE_DEBT['{_GONE}']" in capsys.readouterr().out
