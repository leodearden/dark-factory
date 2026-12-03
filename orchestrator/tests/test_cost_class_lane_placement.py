"""Off-gate cost classes (large, host) never run in a gate, and always run on exactly one lane entry.

The warm_lane_bash placement guard (test_warm_lane_bash_bucket_placement.py),
generalised by class. Every expression is resolved the way verify resolves it
(pytest_markers over the governing config), and every command is parsed by the
production parser (verify_cmd.parse_config_command), never matched by name.
The classes themselves are defined in df_pytest_cost_class.py.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

import df_pytest_cost_class
import pytest
from _orch_helpers import env_resolving_running_interpreter
from shared.lane_probe import LANE_ROLE_VARIABLE, OFFLINE_LANE_ROLE

from orchestrator.config import LaneCommand, OrchestratorConfig, _discover_module_configs
from orchestrator.pytest_markers import (
    OFF_GATE_COST_CLASS_MARKER_NAMES,
    expression_definitely_deselects,
    expression_definitely_selects,
    marker_names_applied_anywhere,
    resolve_marker_expression,
)
from orchestrator.verify_cache.modes import VERIFY_ROLES
from orchestrator.verify_cmd import ToolKind, VerifyCmd, parse_config_command
from orchestrator.verify_plan import pytest_config_path_for_command

REPO_ROOT = Path(__file__).resolve().parents[2]
DF_CONFIG_PATH = REPO_ROOT / 'dark-factory-orchestrator.yaml'
pytestmark = pytest.mark.medium

_DEFAULT_TARGETS = ('tests/',)


def _read(relpath: str) -> str | None:
    path = REPO_ROOT / relpath
    return path.read_text(encoding='utf-8') if path.is_file() else None


def _load_committed_config(monkeypatch: pytest.MonkeyPatch) -> OrchestratorConfig:
    monkeypatch.setenv('ORCH_CONFIG_PATH', str(DF_CONFIG_PATH))
    return OrchestratorConfig()


@dataclass(frozen=True)
class _Run:
    """Where a pytest command runs and what it collects."""

    directory: str
    targets: tuple[str, ...]

    @classmethod
    def of(cls, cmd: VerifyCmd, cwd: str = '.') -> _Run:
        return cls(cmd.cwd_rel or cwd, cmd.targets)

    def collects(self, other: _Run) -> bool:
        """Does a lane entry running as *self* collect exactly what *other* does?"""
        mine = self.targets or _DEFAULT_TARGETS
        return self.directory == other.directory and mine == (other.targets or _DEFAULT_TARGETS)


def _pytest_modules() -> dict[str, tuple[str, VerifyCmd]]:
    modules = {}
    for prefix, module in _discover_module_configs(REPO_ROOT).items():
        cmd = parse_config_command(module.test_command or '')
        if cmd.tool is ToolKind.PYTEST and cmd.raw is None:
            modules[prefix] = (module.test_command or '', cmd)
    return modules


def _gate_expression(test_command: str, cmd: VerifyCmd) -> str | None:
    config_path = pytest_config_path_for_command(cmd, _read)
    return resolve_marker_expression(_read(config_path) if config_path else None, test_command)


def _selects_every_off_gate_class(expr: str | None) -> bool:
    return all(expression_definitely_selects(expr or '', frozenset({name})) for name in OFF_GATE_COST_CLASS_MARKER_NAMES)


def _deselects_every_off_gate_class(expr: str | None) -> bool:
    return all(expression_definitely_deselects(expr or '', frozenset({name})) for name in OFF_GATE_COST_CLASS_MARKER_NAMES)


def _cost_class_lane_entries(config: OrchestratorConfig) -> list[tuple[LaneCommand, _Run]]:
    entries = []
    for entry in config.git.offline_lane_commands:
        cmd = parse_config_command(entry.command)
        if entry.enabled and _selects_every_off_gate_class(resolve_marker_expression(None, entry.command)):
            entries.append((entry, _Run.of(cmd, entry.cwd or '.')))
    return entries


def test_the_module_discovery_is_not_vacuous() -> None:
    assert {'orchestrator', 'shared', 'tests/scripts', 'tests/repo_guards'} <= set(_pytest_modules())


@pytest.mark.parametrize('prefix', sorted(_pytest_modules()))
def test_every_gate_deselects_every_off_gate_class(prefix: str) -> None:
    test_command, cmd = _pytest_modules()[prefix]
    expression = _gate_expression(test_command, cmd)
    assert _deselects_every_off_gate_class(expression), (
        f'{prefix}: the gate marker expression {expression!r} does not definitely deselect '
        f'{sorted(OFF_GATE_COST_CLASS_MARKER_NAMES)}; append `not large and not host` to the -m '
        'in its governing pyproject addopts'
    )


def test_every_merge_gate_history_clause_deselects_every_off_gate_class(monkeypatch: pytest.MonkeyPatch) -> None:
    command = _load_committed_config(monkeypatch).merge_gate_history_test_command
    assert command, 'merge_gate_history_test_command is not set'
    tokens = shlex.split(command)
    clauses = [shlex.join(clause) for clause in _split_on(tokens, '&&') if 'pytest' in clause]
    assert clauses, f'no pytest clause in {command!r}'
    offenders = [c for c in clauses if not _deselects_every_off_gate_class(resolve_marker_expression(None, c))]
    assert offenders == [], f'these merge_gate_history_test_command clauses run large/host tests: {offenders}'


def _split_on(tokens: list[str], operator: str) -> list[list[str]]:
    clauses: list[list[str]] = [[]]
    for token in tokens:
        if token == operator:
            clauses.append([])
        else:
            clauses[-1].append(token)
    return clauses


def _tracked_python_files(run: _Run) -> list[str]:
    targets = [str(Path(run.directory) / target) for target in run.targets or _DEFAULT_TARGETS]
    listed = subprocess.run(
        ['git', 'ls-files', '--', *(f'{target.rstrip("/")}/*.py' for target in targets)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return listed.split()


def _off_gate_marked_files() -> dict[str, _Run]:
    """Every tracked test file applying a large or host mark, keyed to a module run collecting it."""
    marked: dict[str, _Run] = {}
    for _, cmd in _pytest_modules().values():
        run = _Run.of(cmd)
        for relpath in _tracked_python_files(run):
            if marker_names_applied_anywhere(_read(relpath)) & OFF_GATE_COST_CLASS_MARKER_NAMES:
                marked.setdefault(relpath, run)
    return marked


def _covers(lane: _Run, relpath: str) -> bool:
    return any(
        Path(relpath).is_relative_to(Path(lane.directory) / target)
        for target in lane.targets or _DEFAULT_TARGETS
    )


def test_off_gate_marks_run_on_exactly_one_lane_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = _cost_class_lane_entries(_load_committed_config(monkeypatch))
    marked = _off_gate_marked_files()
    problems = []
    for relpath in sorted(marked):
        carriers = [entry.name for entry, lane in entries if _covers(lane, relpath)]
        if not carriers:
            problems.append(
                f'{relpath} applies a large/host mark but runs nowhere: add a '
                "git.offline_lane_commands entry with -m 'large or host' covering it"
            )
        elif len(carriers) > 1:
            problems.append(f'{relpath} runs twice, on lane entries {carriers}: keep one')
    for entry, lane in entries:
        if not any(_covers(lane, relpath) for relpath in marked):
            problems.append(
                f'lane entry {entry.name!r} selects large/host tests but no file it collects applies '
                'either mark: remove the entry or mark the tests'
            )
    assert problems == [], '\n'.join(problems)


@pytest.mark.large
def test_every_cost_class_lane_entry_collects_something(monkeypatch: pytest.MonkeyPatch) -> None:
    """The entries collect concurrently, so the test costs the slowest one rather than their sum."""
    env = env_resolving_running_interpreter({k: v for k, v in os.environ.items() if k != 'PYTEST_ADDOPTS'})
    probes = {
        entry.name: subprocess.Popen(
            [*shlex.split(entry.command), '--collect-only', '-q'],
            cwd=REPO_ROOT / lane.directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for entry, lane in _cost_class_lane_entries(_load_committed_config(monkeypatch))
    }
    for name, probe in probes.items():
        stdout, stderr = probe.communicate()
        assert probe.returncode == 0, f'{name}: {stdout}\n{stderr}'
        assert '::' in stdout, f'{name} collected nothing:\n{stdout}'


def test_the_plugin_mirrors_the_verify_role_vocabulary() -> None:
    assert df_pytest_cost_class.VERIFY_ROLE_ENV == LANE_ROLE_VARIABLE
    assert {'task', 'merge'} == df_pytest_cost_class.GATE_ROLES
    assert set(VERIFY_ROLES) >= df_pytest_cost_class.GATE_ROLES
    assert OFFLINE_LANE_ROLE not in df_pytest_cost_class.GATE_ROLES
