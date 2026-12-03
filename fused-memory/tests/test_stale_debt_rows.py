"""Stale debt rows in the package lint: deleting or renaming a baselined test file fails its own package's lint.

check_bare_magicmock_config.py's per-file budgets see only files that exist.
Its ``DEBT_AUDITS`` make each package's directory scan also report a Rule C or
Rule D row whose file the scan did not read, naming that row's deletion.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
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
_timing_debt = load_script_module(_SCRIPTS / '_timing_dependence_debt.py')
_checker = load_script_module(_SCRIPTS / 'check_bare_magicmock_config.py', mod_name='check_bare_magicmock_config')

_GONE = 'pkg/tests/test_gone.py'


def _audit_over(debt: Mapping[str, int]):
    [audit] = [a for a in _checker.DEBT_AUDITS if {e.key for e in a.baseline.entries()} == set(debt)]
    return audit


def _first_entry(debt: Mapping[str, int]):
    key, budget = next(iter(debt.items()))
    return _lint_cli.DebtEntry(key, budget)


def _assert_offers_only_the_deletion(message: str) -> None:
    assert 'delete' in message
    assert 'raise' not in message.lower(), message
    assert not re.search(r'\blower\b.*\bto\b', message), message


def _tmp_package(root: Path) -> None:
    (root / 'pkg' / 'tests').mkdir(parents=True)
    (root / 'pkg' / 'tests' / 'test_kept_stale_probe.py').write_text('def test_ok():\n    assert True\n')


class TestDebtAuditsRegistry:
    def test_the_checker_audits_exactly_its_two_baselines_anchored_at_the_checkout_root(self):
        audits = _checker.DEBT_AUDITS

        assert all(isinstance(audit, _lint_cli.DebtAudit) for audit in audits)
        assert sorted(frozenset(e.key for e in audit.baseline.entries()) for audit in audits) == sorted(
            [frozenset(_checker._WALL_CLOCK_DEADLINE_DEBT), frozenset(_timing_debt.TIMING_DEPENDENCE_DEBT)]
        )
        assert _audit_over(_timing_debt.TIMING_DEPENDENCE_DEBT).baseline is _timing.TIMING_DEPENDENCE_BUDGETS
        assert {audit.root for audit in audits} == {_CHECKOUT_ROOT}


class TestStaleMessages:
    def test_rule_d_names_the_row_its_home_and_only_its_deletion(self):
        entry = _first_entry(_timing_debt.TIMING_DEPENDENCE_DEBT)

        message = _audit_over(_timing_debt.TIMING_DEPENDENCE_DEBT).build_stale_msg(entry)

        assert 'timing-dependence' in message
        assert f"TIMING_DEPENDENCE_DEBT['{entry.key}']" in message
        assert 'fused-memory/scripts/_timing_dependence_debt.py' in message
        _assert_offers_only_the_deletion(message)

    def test_rule_c_names_the_same_two_deletions_as_its_at_zero_slack(self):
        entry = _first_entry(_checker._WALL_CLOCK_DEADLINE_DEBT)

        message = _audit_over(_checker._WALL_CLOCK_DEADLINE_DEBT).build_stale_msg(entry)

        assert f"_WALL_CLOCK_DEADLINE_DEBT['{entry.key}']" in message
        assert 'fused-memory/scripts/check_bare_magicmock_config.py' in message
        assert '_EXPECTED_WALL_CLOCK_DEBT_PATHS' in message
        assert 'fused-memory/tests/test_check_bare_magicmock_config.py' in message
        _assert_offers_only_the_deletion(message)


class TestStaleRowEndToEnd:
    def test_a_missing_rule_d_row_reds_the_directory_scan_naming_its_deletion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        _tmp_package(tmp_path)
        rule_d = _audit_over(_timing_debt.TIMING_DEPENDENCE_DEBT)
        audit = _lint_cli.DebtAudit(
            _lint_cli.DebtBaseline.from_mapping({_GONE: 3}), tmp_path, rule_d.build_stale_msg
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
        rule_c = _audit_over(_checker._WALL_CLOCK_DEADLINE_DEBT)
        audit = _lint_cli.DebtAudit(
            _lint_cli.DebtBaseline.from_mapping({_GONE: 1}), tmp_path, rule_c.build_stale_msg
        )
        monkeypatch.setattr(_checker, 'DEBT_AUDITS', (audit,))
        monkeypatch.chdir(tmp_path)

        assert _checker.main(['pkg/tests']) == 1
        assert f"_WALL_CLOCK_DEADLINE_DEBT['{_GONE}']" in capsys.readouterr().out
