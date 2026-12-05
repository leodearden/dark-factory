"""Every package the timing lint scans runs it over its own tests dir at task verify.

The repo-root ``lint_command``'s check_bare_magicmock_config.py leg names the
packages whose per-file debt budgets (Rules C and D) and stale-row audit apply,
but that root leg runs only in the merge gate. Task verify runs each module's
own ``lint_command``, so each scanned package's must carry the same checker over
its own tests dir, or an overrun, slack or a deleted baselined file fails only
after merge.

These tests read the lint command task verify EXECUTES, through the production
planner, so a package added to the root leg must carry the tail on the day it lands.
"""
from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

if TYPE_CHECKING:
    from collections.abc import Callable

    from orchestrator.config import ModuleConfig, OrchestratorConfig

CHECKER_NAME = 'check_bare_magicmock_config.py'
KNOWN_PACKAGES = frozenset({'shared', 'fused-memory', 'orchestrator'})


def _legs(command: str) -> list[list[str]]:
    from orchestrator.verify_cmd import split_top_level_and

    return [shlex.split(segment) for segment in split_top_level_and(command)]


def _root_checker_leg(root_config: OrchestratorConfig) -> tuple[list[str], list[str]]:
    """Split the root lint's one checker leg into its command head and its directory arguments."""
    legs = [leg for leg in _legs(root_config.lint_command) if any(t.endswith(CHECKER_NAME) for t in leg)]
    assert len(legs) == 1, (
        f'the root lint_command {root_config.lint_command!r} must carry exactly one {CHECKER_NAME} leg'
    )
    [leg] = legs
    [checker_at] = [i for i, token in enumerate(leg) if token.endswith(CHECKER_NAME)]
    return leg[: checker_at + 1], leg[checker_at + 1 :]


def _scanned_packages(root_config: OrchestratorConfig) -> list[str]:
    _head, directories = _root_checker_leg(root_config)
    not_tests_dirs = [d for d in directories if len(d.split('/')) != 2 or not d.endswith('/tests')]
    assert not not_tests_dirs, f'every root checker argument must be <pkg>/tests, got {not_tests_dirs}'
    packages = [d.removesuffix('/tests') for d in directories]
    assert set(packages) >= KNOWN_PACKAGES, (
        f'the root checker leg scans {packages}, missing {sorted(KNOWN_PACKAGES - set(packages))}; '
        'a check over every scanned package would pass vacuously'
    )
    return packages


def test_every_scanned_package_task_verify_runs_the_checker_over_its_own_tests(
    executed_for_touched: Callable[[str, list[str], OrchestratorConfig], ModuleConfig],
    root_config: OrchestratorConfig,
) -> None:
    head, _directories = _root_checker_leg(root_config)
    failures: list[str] = []
    for package in _scanned_packages(root_config):
        leg = [*head, f'{package}/tests']
        executed = executed_for_touched(package, [f'{package}/tests/test_wiring_probe.py'], root_config)
        if not executed.lint_command or _legs(executed.lint_command).count(leg) != 1:
            failures.append(
                f'{package}: task verify executes {executed.lint_command!r}; append '
                f'&& {shlex.join(leg)} to {package}/orchestrator.yaml lint_command'
            )
    assert not failures, (
        'These packages are in the root timing lint, but their task verify does not run it exactly '
        'once over their own tests dir, so their debt budgets and stale-row audit fail only '
        'post-merge:\n' + '\n'.join(failures)
    )
