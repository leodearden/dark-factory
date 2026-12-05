"""The merge-role narrow gate decision: verify.narrow_merge_gate_decision over a real merge worktree (task 5411)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest
import yaml
from _landing_git_scenarios import LandingRepo
from _narrow_gate_fixtures import GUARD as _GUARD
from _narrow_gate_fixtures import REGISTERED_MODULE
from _narrow_gate_fixtures import SOURCE as _SOURCE

from orchestrator.config import OrchestratorConfig, load_config
from orchestrator.event_store import EventStore, EventType
from orchestrator.narrow_gate_class import GateMiss, MergeGateResolution, MissReason
from orchestrator.narrow_gate_config import NarrowMergeGateConfig
from orchestrator.narrow_gate_plan import NarrowGateDecision
from orchestrator.verify import (
    VerifyResult,
    narrow_merge_gate_decision,
    rebase_docs_gate_decision,
    run_scoped_verification,
)
from orchestrator.verify_cmd import VerifyCmd, parse_config_command
from orchestrator.verify_plan import PlannedRun, ScopeKind, VerifyPlan

pytestmark = pytest.mark.medium

_GUARD_SCRIPT = '#!/bin/sh\nexit 0\n'


class _Rebased(NamedTuple):
    """A verified merge rebased onto a moved main: the shas the re-verify gate decides over."""

    worktree: Path
    verified: str
    rebased_from: str
    rebased_onto: str
    rebased_sha: str


class _Scene:
    """A repo whose main carries one registered module, and merges built in a linked worktree."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        root = tmp_path / 'repo'
        root.mkdir()
        self.repo = LandingRepo.init(root)
        self.repo.commit('base', {'README.md': 'hello\n', 'docs/a.md': 'a\n', **REGISTERED_MODULE})
        self._merges = 0

    def on_main(self, files: dict[str, str]) -> None:
        self.repo.commit('main moves', files)

    def merge(self, files: dict[str, str]) -> tuple[Path, str, str]:
        """Branch from main, commit *files*, and merge it --no-ff in a new linked worktree."""
        self._merges += 1
        branch = f'task/{self._merges}'
        base = self.repo.sha('main')
        self.repo.git('checkout', '-q', '-b', branch, 'main')
        self.repo.commit(branch, files)
        self.repo.git('checkout', '-q', 'main')
        worktree = self.tmp_path / f'wt{self._merges}'
        self.repo.git('worktree', 'add', '-q', '--detach', str(worktree), 'main')
        self.repo.git('-C', str(worktree), 'merge', '--no-ff', '-q', '-m', f'merge {branch}', branch)
        return worktree, base, self.head(worktree)

    def head(self, worktree: Path) -> str:
        return self.repo.git('-C', str(worktree), 'rev-parse', 'HEAD')

    def rebased(self, drift: dict[str, str]) -> _Rebased:
        """A verified merge of a non-docs change, then main moves by *drift* and the merge worktree rebases onto it."""
        worktree, rebased_from, verified = self.merge({'b.txt': 'b\n'})
        self.on_main(drift)
        rebased_onto = self.repo.sha('main')
        self.repo.git('-C', str(worktree), 'rebase', '-q', rebased_onto)
        return _Rebased(worktree, verified, rebased_from, rebased_onto, self.head(worktree))

    def commit_in(self, worktree: Path, files: dict[str, str]) -> str:
        for rel, text in files.items():
            (worktree / rel).write_text(text)
        self.repo.git('-C', str(worktree), 'commit', '-q', '-am', 'merge worktree moves')
        return self.head(worktree)

    def config(
        self, *, enabled: bool = True, reverify_docs_delta: bool = False, full_gate_globs: list[str] | None = None,
    ) -> OrchestratorConfig:
        path = self.tmp_path / 'dark-factory-orchestrator.yaml'
        path.write_text(yaml.safe_dump({
            'project_root': str(self.repo.root),
            'git': {'merge_config_only_full_gate_globs': full_gate_globs or []},
            'narrow_merge_gate': {
                'enabled': enabled, 'reverify_docs_delta': reverify_docs_delta, 'docs_paths': ['docs/**', '*.md'],
            },
        }))
        return load_config(path)


@pytest.fixture
def scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Scene:
    built = _Scene(tmp_path)
    # The autouse config isolation pins ORCH_PROJECT_ROOT to tmp_path, which outranks the yaml's
    # project_root; module discovery must walk the repo, not the merge worktrees beside it.
    monkeypatch.setenv('ORCH_PROJECT_ROOT', str(built.repo.root))
    return built


def _full(reason: MissReason, path: str | None = None) -> tuple[MergeGateResolution, GateMiss, None]:
    return MergeGateResolution.FULL, GateMiss(reason, path), None


def _outcome(decision: NarrowGateDecision) -> tuple[MergeGateResolution, GateMiss | None, object]:
    return decision.resolution, decision.miss, decision.plan


def _run(decision: NarrowGateDecision, tool: str) -> PlannedRun:
    assert decision.plan is not None
    [run] = [r for r in decision.plan.runs if r.module_prefix == 'pkg' and r.reason.startswith(f'{tool}:')]
    return run


async def _decide(
    scene: _Scene, files: dict[str, str], *, enabled: bool = True, full_gate_globs: list[str] | None = None,
) -> NarrowGateDecision:
    worktree, base, merge_sha = scene.merge(files)
    config = scene.config(enabled=enabled, full_gate_globs=full_gate_globs)
    return await narrow_merge_gate_decision(worktree, config, base_sha=base, merge_sha=merge_sha)


@pytest.mark.asyncio
class TestNarrowMergeGateDecision:

    async def test_a_disabled_gate_is_the_full_gate(self, scene: _Scene) -> None:
        decision = await _decide(scene, {'docs/x.md': 'x\n'}, enabled=False)

        assert _outcome(decision) == _full(MissReason.DISABLED)

    async def test_a_docs_merge_takes_the_docs_gate_with_the_guard_family(self, scene: _Scene) -> None:
        decision = await _decide(scene, {'docs/x.md': 'x\n'})

        assert (decision.resolution, decision.miss) == (MergeGateResolution.DOCS, None)
        assert decision.changed_paths == ('docs/x.md',)
        pytest_run = _run(decision, 'pytest')
        assert (pytest_run.scope_kind, pytest_run.scoped_targets) == (ScopeKind.FILE_SCOPED, (_GUARD,))
        assert _run(decision, 'lint').scope_kind is ScopeKind.SKIPPED

    async def test_a_comment_only_merge_takes_the_comments_gate(self, scene: _Scene) -> None:
        decision = await _decide(scene, {_SOURCE: '"""Reworded."""\nx = 1  # why\n'})

        assert decision.resolution is MergeGateResolution.COMMENTS
        lint = _run(decision, 'lint')
        assert (lint.scope_kind, lint.scoped_targets) == (ScopeKind.FILE_SCOPED, (_SOURCE,))

    async def test_a_changed_path_missing_from_disk_is_absent_evidence(self, scene: _Scene) -> None:
        worktree, base, merge_sha = scene.merge({'docs/x.md': 'x\n'})
        (worktree / 'docs' / 'x.md').unlink()

        decision = await narrow_merge_gate_decision(worktree, scene.config(), base_sha=base, merge_sha=merge_sha)

        assert _outcome(decision) == _full(MissReason.EVIDENCE_ABSENT, 'docs/x.md')

    async def test_a_guard_test_missing_from_disk_is_absent_evidence(self, scene: _Scene) -> None:
        worktree, base, merge_sha = scene.merge({'docs/x.md': 'x\n'})
        (worktree / _GUARD).unlink()

        decision = await narrow_merge_gate_decision(worktree, scene.config(), base_sha=base, merge_sha=merge_sha)

        assert _outcome(decision) == _full(MissReason.EVIDENCE_ABSENT, _GUARD)

    async def test_a_worktree_not_at_the_merge_is_absent_evidence(self, scene: _Scene) -> None:
        worktree, base, _merge_sha = scene.merge({'docs/x.md': 'x\n'})

        decision = await narrow_merge_gate_decision(worktree, scene.config(), base_sha=base, merge_sha=base)

        assert _outcome(decision) == _full(MissReason.EVIDENCE_ABSENT)

    async def test_a_2838_full_gate_glob_forces_the_full_gate(self, scene: _Scene) -> None:
        decision = await _decide(scene, {'docs/x.md': 'x\n'}, full_gate_globs=['docs/*'])

        assert _outcome(decision) == _full(MissReason.FORCED_FULL_GATE)

    async def test_the_verify_pipeline_guard_forces_the_full_gate(self, scene: _Scene) -> None:
        scene.on_main({'scripts/verify-pipeline-guard.sh': _GUARD_SCRIPT})
        scene.repo.git('update-index', '--chmod=+x', 'scripts/verify-pipeline-guard.sh')
        scene.repo.git('commit', '-q', '-m', 'executable guard')
        (scene.repo.root / 'scripts' / 'verify-pipeline-guard.sh').chmod(0o755)

        decision = await _decide(scene, {'docs/x.md': 'x\n'})

        assert _outcome(decision) == _full(MissReason.FORCED_FULL_GATE)

    async def test_a_registry_with_nothing_to_run_is_an_empty_command_set(self, scene: _Scene) -> None:
        scene.on_main({_GUARD: 'def test_unmarked():\n    pass\n'})

        decision = await _decide(scene, {'docs/x.md': 'x\n'})

        assert _outcome(decision) == _full(MissReason.EMPTY_COMMAND_SET)

    async def test_a_code_change_is_the_full_gate(self, scene: _Scene) -> None:
        decision = await _decide(scene, {_SOURCE: '"""Module."""\nx = 2\n'})

        assert _outcome(decision) == _full(MissReason.CODE_CHANGED, _SOURCE)

    async def test_an_unknown_base_is_an_unreadable_delta(self, scene: _Scene) -> None:
        worktree, _base, merge_sha = scene.merge({'docs/x.md': 'x\n'})

        decision = await narrow_merge_gate_decision(worktree, scene.config(), base_sha='0' * 40, merge_sha=merge_sha)

        assert _outcome(decision) == _full(MissReason.DELTA_UNREADABLE)

    async def test_a_vanished_worktree_degrades_to_the_full_gate(self, scene: _Scene) -> None:
        _worktree, base, merge_sha = scene.merge({'docs/x.md': 'x\n'})

        decision = await narrow_merge_gate_decision(
            scene.tmp_path / 'absent', scene.config(), base_sha=base, merge_sha=merge_sha,
        )

        assert decision.resolution is MergeGateResolution.FULL

    async def test_a_fault_while_deciding_is_the_full_gate_naming_the_fault(self, scene: _Scene) -> None:
        worktree, base, merge_sha = scene.merge({'docs/x.md': 'x\n'})
        unvalidated = NarrowMergeGateConfig.model_construct(enabled=True, docs_paths=[None])
        config = scene.config().model_copy(update={'narrow_merge_gate': unvalidated})

        decision = await narrow_merge_gate_decision(worktree, config, base_sha=base, merge_sha=merge_sha)

        assert _outcome(decision) == _full(MissReason.DECISION_FAULT)


async def _rebase_decide(
    scene: _Scene, rebased: _Rebased, *, merge_sha: str | None = None,
    enabled: bool = True, reverify_docs_delta: bool = True,
) -> NarrowGateDecision:
    return await rebase_docs_gate_decision(
        rebased.worktree, scene.config(enabled=enabled, reverify_docs_delta=reverify_docs_delta),
        verified_merge_sha=rebased.verified, rebased_from=rebased.rebased_from,
        rebased_onto=rebased.rebased_onto,
        merge_sha=rebased.rebased_sha if merge_sha is None else merge_sha,
    )


@pytest.mark.asyncio
class TestRebaseDocsGateDecision:
    """Task 6661: the re-verify gate's docs-class decision over a rebased merge worktree."""

    async def test_a_docs_move_of_main_takes_the_docs_gate_with_the_guard_family(self, scene: _Scene) -> None:
        decision = await _rebase_decide(scene, scene.rebased({'docs/n.md': 'n\n'}))

        assert (decision.resolution, decision.miss) == (MergeGateResolution.DOCS, None)
        assert decision.changed_paths == ('docs/n.md',)
        pytest_run = _run(decision, 'pytest')
        assert (pytest_run.scope_kind, pytest_run.scoped_targets) == (ScopeKind.FILE_SCOPED, (_GUARD,))
        assert _run(decision, 'lint').scope_kind is ScopeKind.SKIPPED

    async def test_a_move_with_a_code_path_is_the_full_gate(self, scene: _Scene) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n', _SOURCE: '"""Module."""\nx = 2\n'})

        assert _outcome(await _rebase_decide(scene, rebased)) == _full(MissReason.NOT_ALLOWLISTED, _SOURCE)

    async def test_a_comments_only_move_is_not_admitted(self, scene: _Scene) -> None:
        rebased = scene.rebased({_SOURCE: '"""Reworded."""\nx = 1  # why\n'})

        assert _outcome(await _rebase_decide(scene, rebased)) == _full(MissReason.NOT_ALLOWLISTED, _SOURCE)

    async def test_a_non_allowlisted_yaml_move_is_the_full_gate(self, scene: _Scene) -> None:
        rebased = scene.rebased({'pkg/x.yaml': 'a: 1\n'})

        assert _outcome(await _rebase_decide(scene, rebased)) == _full(MissReason.NOT_ALLOWLISTED, 'pkg/x.yaml')

    async def test_an_unmoved_main_is_an_empty_delta(self, scene: _Scene) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n'})
        unmoved = rebased._replace(
            verified=rebased.rebased_sha, rebased_from=rebased.rebased_onto,
        )

        assert _outcome(await _rebase_decide(scene, unmoved)) == _full(MissReason.EMPTY_DELTA)

    async def test_an_unknown_rebased_from_is_an_unreadable_delta(self, scene: _Scene) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n'})._replace(rebased_from='0' * 40)

        assert _outcome(await _rebase_decide(scene, rebased)) == _full(MissReason.DELTA_UNREADABLE)

    @pytest.mark.parametrize(('enabled', 'reverify_docs_delta'), [(True, False), (False, True)])
    async def test_either_flag_off_is_disabled(
        self, scene: _Scene, enabled: bool, reverify_docs_delta: bool,
    ) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n'})

        decision = await _rebase_decide(scene, rebased, enabled=enabled, reverify_docs_delta=reverify_docs_delta)

        assert _outcome(decision) == _full(MissReason.DISABLED)

    async def test_a_worktree_not_at_the_merge_is_absent_evidence(self, scene: _Scene) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n'})

        decision = await _rebase_decide(scene, rebased, merge_sha=rebased.verified)

        assert _outcome(decision) == _full(MissReason.EVIDENCE_ABSENT)

    async def test_a_guard_test_missing_from_disk_is_absent_evidence(self, scene: _Scene) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n'})
        (rebased.worktree / _GUARD).unlink()

        assert _outcome(await _rebase_decide(scene, rebased)) == _full(MissReason.EVIDENCE_ABSENT, _GUARD)

    async def test_a_code_move_is_rejected_on_its_class_before_any_evidence_is_read(self, scene: _Scene) -> None:
        rebased = scene.rebased({_SOURCE: '"""Module."""\nx = 2\n'})
        (rebased.worktree / _GUARD).unlink()

        decision = await _rebase_decide(scene, rebased)

        assert _outcome(decision) == _full(MissReason.NOT_ALLOWLISTED, _SOURCE)
        assert decision.changed_paths == (_SOURCE,)

    async def test_a_rebased_tree_that_is_not_the_verified_tree_plus_a_docs_move_is_the_full_gate(
        self, scene: _Scene,
    ) -> None:
        rebased = scene.rebased({'docs/n.md': 'n\n'})
        moved = rebased._replace(rebased_sha=scene.commit_in(rebased.worktree, {_SOURCE: '"""Module."""\nx = 3\n'}))

        assert _outcome(await _rebase_decide(scene, moved)) == _full(MissReason.NOT_ALLOWLISTED, _SOURCE)


class _Execution:
    """One merge-role run_scoped_verification over a merge, with every command recorded instead of run."""

    def __init__(self, tmp_path: Path) -> None:
        self.calls: list[str] = []
        self.events = EventStore(tmp_path / 'runs.db', run_id='narrow-gate')

    async def _record(self, cmd: str, *_args: Any, **_kwargs: Any) -> tuple[int, str, bool]:
        self.calls.append(cmd)
        return 0, '', False

    async def verify(
        self, worktree: Path, config: OrchestratorConfig, task_files: list[str], **narrow: Any,
    ) -> VerifyResult:
        with patch('orchestrator.verify._run_cmd', side_effect=self._record):
            return await run_scoped_verification(
                worktree, config, list(config.module_configs_or_empty.values()), task_files,
                role='merge', is_merge_verify=True, event_store=self.events,
                **narrow,
            )

    def escalations(self) -> list[str]:
        return [row['data']['resolution'] for row in self.events.fetch_events_by_type(EventType.trivial_pass_escalated)]


def _invocation(cmd: VerifyCmd) -> tuple[object, ...]:
    """What a command runs, on what: execution adds only reporting flags (junit, the defect plugin)."""
    return cmd.tool, cmd.uv_project, cmd.cwd_rel, cmd.targets


def _prescribed(plan: VerifyPlan) -> list[tuple[object, ...]]:
    return sorted(_invocation(run.cmd) for run in plan.runs if run.cmd is not None)


def _executed(calls: list[str]) -> list[tuple[object, ...]]:
    return sorted(_invocation(parse_config_command(call)) for call in calls)


async def _merged_decision(scene: _Scene, files: dict[str, str]) -> tuple[Path, OrchestratorConfig, NarrowGateDecision]:
    worktree, base, merge_sha = scene.merge(files)
    config = scene.config()
    return worktree, config, await narrow_merge_gate_decision(worktree, config, base_sha=base, merge_sha=merge_sha)


def _passed(**fields: Any) -> VerifyResult:
    return VerifyResult(passed=True, test_output='', lint_output='', type_output='', summary='ok', **fields)


@pytest.mark.asyncio
class TestNarrowGateExecution:

    @pytest.mark.parametrize(('files', 'resolution'), [
        ({'docs/x.md': 'x\n'}, MergeGateResolution.DOCS),
        ({_SOURCE: '"""Reworded."""\nx = 1  # why\n'}, MergeGateResolution.COMMENTS),
    ])
    async def test_a_narrow_decision_runs_exactly_its_plan(
        self, scene: _Scene, files: dict[str, str], resolution: MergeGateResolution,
    ) -> None:
        worktree, config, decision = await _merged_decision(scene, files)
        assert decision.resolution is resolution and decision.plan is not None
        execution = _Execution(scene.tmp_path)

        result = await execution.verify(worktree, config, list(decision.changed_paths), narrow_gate=decision)

        assert _executed(execution.calls) == _prescribed(decision.plan)
        assert (result.passed, result.trivial, result.narrow_gate) == (True, False, resolution)
        assert result.plan == decision.plan.to_dict()
        assert execution.escalations() == []

    async def test_without_a_decision_a_docs_merge_still_escalates_to_the_full_gate(self, scene: _Scene) -> None:
        worktree, config, decision = await _merged_decision(scene, {'docs/x.md': 'x\n'})
        execution = _Execution(scene.tmp_path)

        result = await execution.verify(worktree, config, list(decision.changed_paths))

        assert execution.escalations() == ['full_gate']
        assert result.narrow_gate is None

    async def test_a_full_decision_is_not_narrowed_on(self, scene: _Scene) -> None:
        worktree, config, _decision = await _merged_decision(scene, {'docs/x.md': 'x\n'})
        execution = _Execution(scene.tmp_path)

        result = await execution.verify(
            worktree, config, ['docs/x.md'], narrow_gate=NarrowGateDecision.full(GateMiss(MissReason.DISABLED)),
        )

        assert execution.escalations() == ['full_gate']
        assert result.narrow_gate is None


class TestWholeTreeEvidence:

    def test_an_ordinary_pass_is_whole_tree_evidence(self) -> None:
        assert _passed().is_whole_tree_evidence is True

    def test_a_trivial_pass_is_not(self) -> None:
        assert _passed(trivial=True).is_whole_tree_evidence is False

    @pytest.mark.parametrize('resolution', [MergeGateResolution.DOCS, MergeGateResolution.COMMENTS])
    def test_a_narrow_gate_pass_is_not(self, resolution: MergeGateResolution) -> None:
        assert _passed(narrow_gate=resolution).is_whole_tree_evidence is False


class TestNarrowGateInvariant:

    @pytest.mark.parametrize('value', ['full_gate', MergeGateResolution.FULL])
    def test_a_full_resolution_is_refused_at_construction(self, value: object) -> None:
        with pytest.raises(ValueError, match='full_gate') as excinfo:
            _passed(narrow_gate=value)
        assert 'narrow_gate' in str(excinfo.value)

    def test_a_wire_string_decodes_to_its_member(self) -> None:
        assert _passed(narrow_gate='docs_gate').narrow_gate is MergeGateResolution.DOCS

    def test_a_full_stamp_after_construction_is_still_whole_tree_evidence(self) -> None:
        result = _passed()
        result.narrow_gate = MergeGateResolution.FULL
        assert result.is_whole_tree_evidence is True
