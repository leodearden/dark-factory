"""TaskVerifyDispatcher: one routing point for a task-role verify, local or remote.

The value layer (policy, eligibility, the decision record) is pure.  The
dispatcher is driven over a real committed repo, a real HostPool (one real
AdmissionGate per remote host) and a fresh real RemoteRunner per turn built by
``_gate_fixtures.gated_remote_runner``, which answers the gate's publish and
ensure calls; every other call through its public transport seams (``run=``,
``ssh_run=``, ``id_factory=``) is scripted by :class:`_Transport`.  The local
run is the recording :class:`_LocalRun`; ``test_task_verify_host_race.py``
drives the race against the real ``run_scoped_verification``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import shlex
import subprocess
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

import pytest
from _cold_fallback_fixtures import ReportedStores, bound_reporter
from _gate_fixtures import TEST_DEPLOYED_SHA, gated_remote_runner
from _git_fixtures import RepoSeed, seed_repo
from _orch_helpers import wait_responsive
from _verify_artifact_fixtures import (
    ARTIFACT_MODULES,
    ARTIFACT_ORCH_MC,
    ARTIFACT_SCRIPTS_MC,
    ARTIFACT_TESTS_SCRIPTS_MC,
    ROOT_YAML,
    SPAWN_SH,
    UNBLOCK_SKILL,
    registry_config,
)
from _verify_cache_fixtures import TEST_CODE
from _verify_cache_units import record_entry, unit_key

from orchestrator import task_verify_dispatch
from orchestrator.cold_fallback import ColdFallbackSite, ShortfallReason
from orchestrator.config import (
    GitConfig,
    MergeScreenConfig,
    ModuleConfig,
    OrchestratorConfig,
    VerifyCacheConfig,
    apply_reload,
)
from orchestrator.event_store import EventType
from orchestrator.git_ops import GitOps
from orchestrator.task_priority import UNKNOWN_PRIORITY, TaskPriority
from orchestrator.task_verify_dispatch import (
    CrossCheck,
    DispatchDecision,
    RedConfirmation,
    TaskVerifyPolicy,
    eligible,
)
from orchestrator.task_verify_lane_alarm import DegradedLaneAlarm
from orchestrator.task_verify_spec import (
    TaskVerifySpec,
    apply_task_verify_spec,
    task_spec_from_json,
)
from orchestrator.verify import VerifyInfraError, VerifyResult, run_scoped_verification
from orchestrator.verify_admission_gate import (
    AdmissionPlan,
    AdmissionPriorityWiring,
    AdmissionRequest,
)
from orchestrator.verify_cache.modes import CacheMode
from orchestrator.verify_cache.registry import Registry
from orchestrator.verify_cache.replay import CacheAccess
from orchestrator.verify_categories import INFRA_TRANSIENT_CATEGORIES
from orchestrator.verify_hosts import HostPool
from orchestrator.verify_plan import (
    ScopeKind,
    derive_verify_plan,
    executed_module_prefixes,
    with_artifact_consumer_modules,
)
from orchestrator.verify_runner import (
    HostAllocator,
    MergeVerifySpec,
    RemoteRunner,
    RunnerUnavailable,
    UnscopedTypecheckSpec,
    result_to_json,
)
from orchestrator.verify_spec_shared import VerifyCommand

pytestmark = pytest.mark.medium

_SIDECAR_KEYS = {
    'decision', 'runner', 'reason', 'tip_sha', 'base_sha',
    'remote_wall_secs', 'lease_held_secs', 'cross_check', 'red_confirmed_locally',
    'remote_wait_secs', 'recorded_at', 'remote_runner', 'host_lane', 'host_lane_kept',
    'host_lane_note',
}
_RECORDED_AT = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)


class _NoOffset(tzinfo):
    """A tzinfo that knows no offset, so a datetime carrying it is still naive."""

    def utcoffset(self, dt: datetime | None) -> None:
        return None

    def dst(self, dt: datetime | None) -> None:
        return None

    def tzname(self, dt: datetime | None) -> None:
        return None


def _decision(reason, **overrides) -> DispatchDecision:
    fields = {
        'runner': 'local',
        'reason': reason,
        'tip_sha': 'a' * 40,
        'base_sha': 'b' * 40,
        'remote_wall_secs': None,
        'lease_held_secs': None,
        'cross_check': None,
        'red_confirmed_locally': None,
        'remote_wait_secs': None,
        'recorded_at': _RECORDED_AT,
    }
    fields.update(overrides)
    return DispatchDecision(**fields)


class TestTaskVerifyPolicy:
    def test_defaults_route_everything_locally(self) -> None:
        policy = TaskVerifyPolicy()

        assert policy.host_policy == 'local'
        assert policy.remote_modules == ()
        assert policy.cross_check_every_n == 0
        assert policy.red_confirms_locally is False

    def test_is_frozen(self) -> None:
        pytest.raises(
            dataclasses.FrozenInstanceError, setattr, TaskVerifyPolicy(), 'host_policy', 'remote_all',
        )

    def test_remote_modules_policy_needs_modules(self) -> None:
        with pytest.raises(ValueError, match='host_policy') as excinfo:
            TaskVerifyPolicy(host_policy='remote_modules', remote_modules=())

        assert 'remote_modules' in str(excinfo.value)

    def test_negative_cross_check_cadence_is_refused(self) -> None:
        with pytest.raises(ValueError, match='cross_check_every_n'):
            TaskVerifyPolicy(cross_check_every_n=-1)

    @pytest.mark.parametrize('host_policy', ['remote', 'LOCAL', ''])
    def test_unknown_host_policy_is_refused(self, host_policy) -> None:
        with pytest.raises(ValueError, match='host_policy'):
            TaskVerifyPolicy(host_policy=host_policy)

    @pytest.mark.parametrize('remote_modules', [['orchestrator'], 'orchestrator'])
    def test_remote_modules_must_be_a_tuple(self, remote_modules) -> None:
        with pytest.raises(ValueError, match='remote_modules'):
            TaskVerifyPolicy(host_policy='remote_modules', remote_modules=remote_modules)


class TestEligible:
    _POLICIES = [
        TaskVerifyPolicy(),
        TaskVerifyPolicy(host_policy='remote_all'),
        TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('orchestrator',)),
    ]

    @pytest.mark.parametrize('executed', [set(), {'orchestrator'}, {'fused_memory'}])
    def test_local_policy_is_never_eligible(self, executed: set[str]) -> None:
        assert eligible(
            TaskVerifyPolicy(), executed, force_workspace=False, per_module_overrides_present=False,
        ) is False

    @pytest.mark.parametrize('executed', [set(), {'orchestrator'}, {'fused_memory', 'shared'}])
    def test_remote_all_is_eligible_for_any_executed_set(self, executed: set[str]) -> None:
        assert eligible(
            TaskVerifyPolicy(host_policy='remote_all'), executed,
            force_workspace=False, per_module_overrides_present=False,
        ) is True

    @pytest.mark.parametrize(('executed', 'expected'), [
        ({'orchestrator'}, True),
        ({'orchestrator', 'fused_memory'}, True),
        ({'fused_memory'}, False),
        (set(), False),
    ])
    def test_remote_modules_needs_a_listed_module_executed(
        self, executed: set[str], expected: bool,
    ) -> None:
        policy = TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('orchestrator',))

        assert eligible(
            policy, executed, force_workspace=False, per_module_overrides_present=False,
        ) is expected

    @pytest.mark.parametrize('policy', _POLICIES)
    def test_force_workspace_is_never_eligible(self, policy: TaskVerifyPolicy) -> None:
        assert eligible(
            policy, {'orchestrator'}, force_workspace=True, per_module_overrides_present=False,
        ) is False

    @pytest.mark.parametrize('policy', _POLICIES)
    def test_per_module_overrides_are_never_eligible(self, policy: TaskVerifyPolicy) -> None:
        assert eligible(
            policy, {'orchestrator'}, force_workspace=False, per_module_overrides_present=True,
        ) is False


class TestDispatchDecision:
    @pytest.mark.parametrize('reason', [
        'local', 'REMOTE', 'busy', 'pressure_hold',
        'merge_demand', 'host_busy', 'host_quarantined', 'host_parked',
    ])
    def test_reason_outside_the_vocabulary_is_refused(self, reason) -> None:
        with pytest.raises(ValueError, match=f"'{reason}'"):
            _decision(reason)

    @pytest.mark.parametrize(('reason', 'expected'), [
        ('remote', 'remote'),
        ('not_eligible', 'local'),
        ('no_host', 'local'),
        ('local_granted_first', 'local'),
        ('dirty_tree', 'local'),
        ('runner_unavailable', 'local'),
        ('infra_transient', 'local'),
        ('cross_check', 'local'),
        ('red_confirm', 'local'),
        ('dispatcher_error', 'local'),
    ])
    def test_decision_is_derived_from_the_reason(self, reason, expected: str) -> None:
        assert _decision(reason).decision == expected

    def test_to_dict_has_exactly_the_sidecar_keys(self) -> None:
        rendered = _decision(
            'remote', runner='laptop', remote_wall_secs=1.5, remote_wait_secs=0.25,
            remote_runner='laptop', host_lane='_task-verify-0', host_lane_kept=True,
            host_lane_note='lane_recreated',
        ).to_dict()

        assert set(rendered) == _SIDECAR_KEYS
        assert rendered['decision'] == 'remote'
        assert rendered['runner'] == 'laptop'
        assert rendered['reason'] == 'remote'
        assert rendered['tip_sha'] == 'a' * 40
        assert rendered['base_sha'] == 'b' * 40
        assert rendered['remote_wall_secs'] == 1.5
        assert rendered['remote_wait_secs'] == 0.25
        assert rendered['cross_check'] is None
        assert rendered['red_confirmed_locally'] is None
        assert rendered['remote_runner'] == 'laptop'
        assert rendered['host_lane'] == '_task-verify-0'
        assert rendered['host_lane_kept'] is True
        assert rendered['host_lane_note'] == 'lane_recreated'
        assert rendered['recorded_at'] == _RECORDED_AT.isoformat()
        parsed = datetime.fromisoformat(rendered['recorded_at'])
        assert parsed.tzinfo is not None
        assert parsed == _RECORDED_AT

    def test_a_decision_with_no_remote_result_renders_the_lane_defaults(self) -> None:
        rendered = _decision('not_eligible').to_dict()

        assert rendered['remote_runner'] is None
        assert rendered['host_lane'] == ''
        assert rendered['host_lane_kept'] is False
        assert rendered['host_lane_note'] == ''

    @pytest.mark.parametrize(('fact', 'value'), [
        ('host_lane', '_task-verify-0'),
        ('host_lane_kept', True),
        ('host_lane_note', 'no_free_lane'),
    ])
    def test_lane_facts_without_a_remote_runner_are_refused(self, fact: str, value: object) -> None:
        with pytest.raises(ValueError, match=fact) as excinfo:
            _decision('not_eligible', **{fact: value})

        assert repr(value) in str(excinfo.value)

    @pytest.mark.parametrize('recorded_at', [
        pytest.param(datetime(2026, 12, 1, 9, 30), id='naive'),
        pytest.param(datetime(2026, 12, 1, 9, 30, tzinfo=_NoOffset()), id='tzinfo-without-offset'),
        pytest.param(
            datetime(2026, 12, 1, 9, 30, tzinfo=timezone(timedelta(hours=2))), id='not-utc',
        ),
    ])
    def test_a_recorded_at_that_is_not_utc_is_refused(self, recorded_at: datetime) -> None:
        with pytest.raises(ValueError, match='recorded_at') as excinfo:
            _decision('not_eligible', recorded_at=recorded_at)

        assert repr(recorded_at) in str(excinfo.value)

    def test_a_local_decision_renders_no_remote_wait(self) -> None:
        assert _decision('local_granted_first').to_dict()['remote_wait_secs'] is None

    def test_a_negative_remote_wait_is_refused(self) -> None:
        with pytest.raises(ValueError, match='remote_wait_secs'):
            _decision('remote', runner='laptop', remote_wait_secs=-0.1)

    @pytest.mark.parametrize(('remote_passed', 'local_passed', 'agree'), [
        (True, True, True),
        (False, True, False),
        (True, False, False),
        (False, False, True),
    ])
    def test_cross_check_renders_its_agreement(
        self, remote_passed: bool, local_passed: bool, agree: bool,
    ) -> None:
        cross = CrossCheck(remote_passed=remote_passed, local_passed=local_passed)

        assert cross.agree is agree
        assert _decision('cross_check', cross_check=cross).to_dict()['cross_check'] == {
            'remote_passed': remote_passed, 'local_passed': local_passed, 'agree': agree,
        }

    @pytest.mark.parametrize('local_passed', [True, False])
    def test_red_confirmation_renders_the_remote_red(self, local_passed: bool) -> None:
        confirmation = RedConfirmation(local_passed=local_passed)

        rendered = _decision('red_confirm', red_confirmed_locally=confirmation).to_dict()

        assert rendered['red_confirmed_locally'] == {
            'remote_passed': False, 'local_passed': local_passed,
        }





# ---------------------------------------------------------------------------
# Dispatcher harness
# ---------------------------------------------------------------------------

_A_PY = 'orchestrator/src/orchestrator/a.py'
_B_PY = 'fused_memory/src/fused_memory/b.py'
_SEED = RepoSeed(
    files=(
        (_A_PY, 'A = 1\n'),
        (_B_PY, 'B = 1\n'),
        (UNBLOCK_SKILL, '# unblock-auto\n'),
        (SPAWN_SH, '#!/bin/sh\n'),
        (ROOT_YAML, 'test_command: true\n'),
    ),
    message='initial commit',
)
_DISPATCH_LOGGER = 'orchestrator.task_verify_dispatch'

Answer = tuple[int, str, str]
VerifyAnswer = Callable[[list[str]], Awaitable[Answer]]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(repo), *args], check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit_on_task_branch(repo: Path, path: str, text: str) -> str:
    (repo / path).write_text(text)
    _git(repo, 'commit', '-q', '-am', f'touch {path}')
    return _git(repo, 'rev-parse', 'HEAD')


def _commit_unrooted_tip(repo: Path) -> str:
    _git(repo, 'checkout', '-q', '--orphan', 'unrooted')
    _git(repo, 'commit', '-q', '-m', 'a tip with no merge base with main')
    return _git(repo, 'rev-parse', 'HEAD')


def _result(passed: bool, *, category: str = '', summary: str = '') -> VerifyResult:
    return VerifyResult(
        passed=passed, test_output='' if passed else 'FAILED test_x', lint_output='',
        type_output='', summary=summary or ('verify green' if passed else 'tests failed'),
        category=category,
    )


async def _never_called(argv: list[str]) -> Answer:
    raise AssertionError(f'unexpected remote verify: {argv}')


@dataclass
class _Transport:
    """Scripted answers for every argv a RemoteRunner issues, logged in order."""

    verify: VerifyAnswer = _never_called
    cancel_rc: int = 0
    pgrep_rc: int = 1
    log: list[str] = field(default_factory=list)
    argvs: list[list[str]] = field(default_factory=list)
    on_delete_ref: Callable[[], object] | None = None
    at_delete_ref: list[object] = field(default_factory=list)
    cancel_raises: Exception | None = None
    hang_on: str | None = None
    reached: asyncio.Event = field(default_factory=asyncio.Event)

    async def run(self, argv: list[str], *, cwd: Any = None) -> Answer:
        label, answer = self.answer(argv)
        self.log.append(label)
        self.argvs.append(list(argv))
        if label == 'delete_ref' and self.on_delete_ref is not None:
            self.at_delete_ref.append(self.on_delete_ref())
        if label == 'cancel_verify' and self.cancel_raises is not None:
            raise self.cancel_raises
        if label == self.hang_on:
            self.reached.set()
            await asyncio.Event().wait()
        return answer

    async def ssh_run(self, argv: list[str], *, cwd: Any = None) -> Answer:
        self.log.append('verify_task')
        self.argvs.append(list(argv))
        return await self.verify(argv)

    def answer(self, argv: list[str]) -> tuple[str, Answer]:
        if argv[:2] == ['git', 'push']:
            return ('delete_ref' if '--delete' in argv else 'push'), (0, '', '')
        if argv[0] == 'ssh':
            return self.ssh_answer(argv[-1])
        return 'unscripted', (127, '', 'unscripted')

    def ssh_answer(self, remote_cmd: str) -> tuple[str, Answer]:
        if 'cancel-verify' in remote_cmd:
            return 'cancel_verify', (self.cancel_rc, '', '')
        if remote_cmd.startswith('pgrep'):
            return 'pgrep', (self.pgrep_rc, '', '')
        return 'unscripted', (127, '', 'unscripted')


class _Hooks:
    """The pool's unavailable sink, emulating the merge worker's bench: the
    host joins the shared quarantine set."""

    def __init__(self, quarantine: set[str]) -> None:
        self.quarantine = quarantine
        self.unavailable: list[tuple[str, RunnerUnavailable]] = []

    def on_unavailable(self, name: str, exc: RunnerUnavailable) -> None:
        self.unavailable.append((name, exc))
        self.quarantine.add(name)

    def unavailable_kinds(self) -> list[tuple[str, str]]:
        return [(name, exc.kind) for name, exc in self.unavailable]


class _LocalRun:
    """A recording stand-in for run_scoped_verification; *body*, when set, is
    awaited with the call's admission plan before the verdict. Each call's
    ``verify_cache`` and ``admission_plan`` are kept apart in *caches* and
    *plans*, so *calls* compares as before."""

    def __init__(self, observe: Callable[[], object]) -> None:
        self.result = _result(True, summary='local verdict')
        self.raises: Exception | None = None
        self.observe = observe
        self.body: Callable[[AdmissionPlan], Awaitable[None]] | None = None
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.caches: list[CacheAccess | None] = []
        self.plans: list[AdmissionPlan | None] = []
        self.observed: list[object] = []

    async def __call__(self, *args: Any, **kwargs: Any) -> VerifyResult:
        self.caches.append(kwargs.pop('verify_cache', None))
        plan = kwargs.pop('admission_plan', None)
        self.plans.append(plan)
        self.calls.append((args, kwargs))
        self.observed.append(self.observe())
        if self.body is not None:
            assert plan is not None, 'a local run with a body carries an admission plan'
            await self.body(plan)
        if self.raises is not None:
            raise self.raises
        return self.result


async def _no_sleep(_seconds: float) -> None:
    return None


@dataclass
class _Harness:
    repo: Path
    base: str
    tip: str
    config: OrchestratorConfig
    modules: list[ModuleConfig]
    quarantine: set[str]
    pool: HostPool
    hooks: _Hooks
    transport: _Transport
    local: _LocalRun
    archive_root: Path
    policy: TaskVerifyPolicy
    built: list[RemoteRunner]
    tiers: dict[str, TaskPriority]
    picks: list[TaskPriority]
    wiring: AdmissionPriorityWiring
    dispatcher: Any = None

    def kwargs(self, **overrides: Any) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            'task_files': [_A_PY], 'attempt_id': 1, 'task_id': '7',
            'archive_root': self.archive_root, 'force_workspace': False,
            'role': 'task', 'event_store': None,
        }
        kwargs.update(overrides)
        return kwargs

    async def call(self, **overrides: Any) -> VerifyResult:
        return await self.dispatcher(self.repo, self.config, self.modules, **self.kwargs(**overrides))

    def expected_call(self, **overrides: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return (self.repo, self.config, self.modules), self.kwargs(**overrides)

    def only_local_call_with_a_plan(self, **overrides: Any) -> AdmissionPlan:
        """The one local run's call and the dispatcher-born plan it carried; returns that plan."""
        assert self.local.calls == [self.expected_call(**overrides)]
        [plan] = self.local.plans
        return self.born_here(plan, task_id=overrides.get('task_id', '7'))

    def born_here(self, plan: AdmissionPlan | None, *, task_id: str = '7') -> AdmissionPlan:
        """*plan*, asserted to be one this dispatcher began for *task_id*, wired for priority."""
        assert isinstance(plan, AdmissionPlan)
        assert (plan.role, plan.task_id) == ('task', task_id)
        assert plan.priority_wiring is self.wiring
        return plan

    def laptop_turns(self) -> tuple[int, int]:
        """(waiters, holders) on the laptop's gate."""
        snapshot = self.pool.gate('laptop').snapshot()
        return snapshot.depth, len(snapshot.holders)

    def sidecars(self, task_id: str = '7', attempt_id: int = 1) -> list[dict[str, Any]]:
        paths = sorted((self.archive_root / task_id).glob(f'attempt-{attempt_id}.dispatch-*.json'))
        return [json.loads(path.read_text()) for path in paths]

    def only_sidecar(self, task_id: str = '7', attempt_id: int = 1) -> dict[str, Any]:
        sidecars = self.sidecars(task_id, attempt_id)
        assert len(sidecars) == 1, sidecars
        return sidecars[0]


def _harness(
    tmp_path: Path,
    policy: TaskVerifyPolicy,
    *,
    touch: str = _A_PY,
    remotes: tuple[str, ...] = ('laptop',),
    transport: _Transport | None = None,
    modules: list[ModuleConfig] | None = None,
    runner_kwargs: dict[str, Any] | None = None,
    config: OrchestratorConfig | None = None,
    verify_cache: CacheAccess | None = None,
    extra_seed: tuple[tuple[str, str], ...] = (),
    lane_alarm: DegradedLaneAlarm | None = None,
) -> _Harness:
    repo = seed_repo(tmp_path / 'repo', RepoSeed(files=(*_SEED.files, *extra_seed), message=_SEED.message))
    base = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', '-q', '-b', 'task')
    tip = _commit_on_task_branch(repo, touch, 'CHANGED = 2\n')
    transport = transport if transport is not None else _Transport()
    built: list[RemoteRunner] = []

    def runner_for(name: str) -> RemoteRunner:
        runner = gated_remote_runner(
            name, f'{name}.local', f'{name}-remote', repo,
            run=transport.run, ssh_run=transport.ssh_run, id_factory=lambda: 'req1',
            **(runner_kwargs or {}),
        )
        built.append(runner)
        return runner

    quarantine: set[str] = set()
    hooks = _Hooks(quarantine)
    pool = HostPool(
        remotes, runner_for=runner_for, quarantine=quarantine,
        on_unavailable=hooks.on_unavailable, probe_sleep=_no_sleep,
    )
    tiers = {'7': TaskPriority(tier='high', pinned=False, base_tier='high')}
    picks: list[TaskPriority] = []
    wiring = AdmissionPriorityWiring(
        lookup=lambda task_id: tiers.get(task_id, UNKNOWN_PRIORITY), note_pick=picks.append,
    )
    harness = _Harness(
        repo=repo, base=base, tip=tip,
        config=config if config is not None else OrchestratorConfig(
            git=GitConfig(main_branch='main'), verify_env_probes=[],
        ),
        modules=modules if modules is not None else [
            ModuleConfig('orchestrator', test_command='true'),
            ModuleConfig('fused_memory', test_command='true'),
        ],
        quarantine=quarantine, pool=pool, hooks=hooks, transport=transport,
        local=_LocalRun(lambda: dict(pool.holders())),
        archive_root=tmp_path / 'verify-logs', policy=policy, built=built,
        tiers=tiers, picks=picks, wiring=wiring,
    )
    harness.dispatcher = task_verify_dispatch.TaskVerifyDispatcher(
        pool, GitOps(GitConfig(main_branch='main'), repo),
        policy_of=lambda _config: harness.policy, run_local=harness.local,
        verify_cache=verify_cache, priority_wiring=wiring, lane_alarm=lane_alarm,
    )
    return harness


_ORCH_ONLY = TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('orchestrator',))


def _assert_turn_left(h: _Harness) -> None:
    assert h.laptop_turns() == (0, 0)
    assert h.pool.holders() == {}


# ---------------------------------------------------------------------------
# Task 5653 (A3): a local verdict joins the task-role verify cache, a parity re-run does not
# ---------------------------------------------------------------------------


def _access(tmp_path: Path) -> CacheAccess:
    return CacheAccess(registry=Registry(tmp_path / 'verify_cache.db'), orchestrator_code=TEST_CODE)


@pytest.mark.asyncio
class TestLocalArmsJoinTheTaskCache:
    async def test_the_local_policy_verifies_through_the_access_it_was_given(self, tmp_path: Path) -> None:
        access = _access(tmp_path)
        h = _harness(tmp_path, TaskVerifyPolicy(), verify_cache=access)

        await h.call()

        [cache] = h.local.caches
        assert cache is access

    @pytest.mark.parametrize(('policy', 'remotes', 'quarantined', 'reason'), [
        pytest.param(TaskVerifyPolicy(host_policy='remote_all'), (), False, 'no_host', id='no-host'),
        pytest.param(
            TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('fused_memory',)),
            ('laptop',), False, 'not_eligible', id='not-eligible',
        ),
        pytest.param(_ORCH_ONLY, ('laptop',), True, 'local_granted_first', id='race-won-locally'),
    ])
    async def test_a_remote_dispatch_that_falls_back_to_local_joins_too(
        self, tmp_path: Path, policy: TaskVerifyPolicy, remotes: tuple[str, ...], quarantined: bool,
        reason: str,
    ) -> None:
        access = _access(tmp_path)
        h = _harness(tmp_path, policy, remotes=remotes, verify_cache=access)
        if quarantined:
            h.quarantine.add('laptop')

        await h.call()

        assert h.only_sidecar()['reason'] == reason
        [cache] = h.local.caches
        assert cache is access

    @pytest.mark.parametrize(('parity', 'remote', 'reason'), [
        pytest.param({'cross_check_every_n': 1}, _result(True), 'cross_check', id='cross-check'),
        pytest.param(
            {'red_confirms_locally': True}, _result(False, category='test_failure'), 'red_confirm',
            id='red-confirm',
        ),
    ])
    async def test_a_parity_rerun_of_a_remote_verdict_stays_outside_the_cache(
        self, tmp_path: Path, parity: dict[str, Any], remote: VerifyResult, reason: str,
    ) -> None:
        policy = dataclasses.replace(_ORCH_ONLY, **parity)
        h = _harness(
            tmp_path, policy, transport=_Transport(verify=_answers(remote)), verify_cache=_access(tmp_path),
        )

        await h.call()

        assert h.only_sidecar()['reason'] == reason
        assert h.local.caches == [None]

    async def test_a_dispatcher_given_no_access_verifies_outside_the_cache(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy())

        await h.call()

        assert h.local.caches == [None]


@pytest.mark.asyncio
class TestTheRemoteArmShipsAViewOfTheTaskCache:
    """Task 9123 (A5): the remote leg ships a view of the dispatcher's own cache, and none outside it."""

    async def test_a_dispatcher_in_the_cache_ships_its_registrys_greens_under_the_configs_mode(
        self, tmp_path: Path,
    ) -> None:
        access = _access(tmp_path)
        assert access.registry is not None
        green = await record_entry(access.registry, unit_key('module:orchestrator:test'))
        config = OrchestratorConfig(
            git=GitConfig(main_branch='main'), verify_env_probes=[],
            verify_cache=VerifyCacheConfig(task_mode=CacheMode.ON, remote_task_mode=CacheMode.ON),
        )
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))),
            verify_cache=access, config=config,
        )

        await h.call()

        assert h.only_sidecar()['reason'] == 'remote'
        view = _sent_spec(h.transport).verify_cache
        assert view is not None
        assert view.mode is CacheMode.ON
        assert green.candidate in view.candidates

    async def test_a_dispatcher_outside_the_cache_ships_no_view(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))))

        await h.call()

        assert h.only_sidecar()['reason'] == 'remote'
        assert _sent_spec(h.transport).verify_cache is None


# ---------------------------------------------------------------------------
# Routing that never reaches a remote
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestLocalRoutes:
    async def test_local_policy_runs_locally_and_records_nothing(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy())

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        assert not h.archive_root.exists()
        assert h.transport.log == []
        assert h.built == []
        assert h.dispatcher.decision_for('7', 1) is None

    @pytest.mark.parametrize(('policy', 'touch', 'overrides'), [
        pytest.param(
            TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('fused_memory',)),
            _A_PY, {}, id='module-not-listed',
        ),
        pytest.param(
            TaskVerifyPolicy(host_policy='remote_all'), _A_PY, {'force_workspace': True},
            id='force-workspace',
        ),
        pytest.param(_ORCH_ONLY, _B_PY, {'task_files': None}, id='git-derived-files'),
    ])
    async def test_an_ineligible_verify_runs_locally_with_a_sidecar(
        self, tmp_path: Path, policy: TaskVerifyPolicy, touch: str, overrides: dict[str, Any],
    ) -> None:
        h = _harness(tmp_path, policy, touch=touch)

        result = await h.call(**overrides)

        assert result is h.local.result
        h.only_local_call_with_a_plan(**overrides)
        sidecar = h.only_sidecar()
        assert sidecar['reason'] == 'not_eligible'
        assert sidecar['decision'] == 'local'
        assert sidecar['runner'] == 'local'
        assert sidecar['tip_sha'] == h.tip
        assert sidecar['base_sha'] == h.base
        assert sidecar['remote_wait_secs'] is None
        assert h.local.observed == [{}]
        _assert_turn_left(h)
        assert h.transport.log == []

    async def test_a_collapsed_module_override_is_ineligible_and_warned_once(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        modules = [
            ModuleConfig('orchestrator', test_command='true'),
            ModuleConfig('fused_memory', test_command='true', verify_env={'X': '1'}),
        ]
        h = _harness(tmp_path, TaskVerifyPolicy(host_policy='remote_all'), modules=modules)
        caplog.set_level(logging.WARNING, logger=_DISPATCH_LOGGER)

        await h.call(attempt_id=1)
        await h.call(attempt_id=2)

        assert h.only_sidecar(attempt_id=1)['reason'] == 'not_eligible'
        assert h.only_sidecar(attempt_id=2)['reason'] == 'not_eligible'
        warnings = [
            r for r in caplog.records
            if r.name == _DISPATCH_LOGGER and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert 'fused_memory' in warnings[0].getMessage()
        assert 'verify_env' in warnings[0].getMessage()

    async def test_an_underivable_file_scope_runs_locally_under_remote_all(
        self, tmp_path: Path,
    ) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy(host_policy='remote_all'))
        tip = _commit_unrooted_tip(h.repo)

        result = await h.call(task_files=None)

        assert result is h.local.result
        h.only_local_call_with_a_plan(task_files=None)
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision']) == ('not_eligible', 'local')
        assert (sidecar['tip_sha'], sidecar['base_sha']) == (tip, None)
        assert h.transport.log == []

    async def test_a_scope_derivation_failure_runs_locally_as_a_dispatcher_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy(host_policy='remote_all'))
        _git(h.repo, 'symbolic-ref', 'HEAD', 'refs/heads/unborn')
        caplog.set_level(logging.WARNING, logger=_DISPATCH_LOGGER)

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision'], sidecar['runner']) == (
            'dispatcher_error', 'local', 'local',
        )
        assert sidecar['tip_sha'] is None
        assert h.transport.log == []
        [warning] = [r for r in caplog.records if r.name == _DISPATCH_LOGGER]
        assert warning.levelno == logging.WARNING
        assert warning.exc_info is not None

    async def test_no_remote_host_runs_locally_inline_with_a_fresh_plan(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy(host_policy='remote_all'), remotes=())

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision'], sidecar['runner']) == (
            'no_host', 'local', 'local',
        )
        assert h.built == []

    async def test_a_benched_host_leaves_the_verify_local(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY)
        h.quarantine.add('laptop')

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision'], sidecar['remote_wait_secs']) == (
            'local_granted_first', 'local', None,
        )
        _assert_turn_left(h)
        assert h.transport.log == []

    async def test_decisions_are_kept_per_task_attempt(self, tmp_path: Path) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('fused_memory',)),
        )
        h.quarantine.add('laptop')
        await h.call(task_id='7', attempt_id=1)
        second_tip = _commit_on_task_branch(h.repo, _A_PY, 'CHANGED = 3\n')
        h.policy = TaskVerifyPolicy(host_policy='remote_all')

        await h.call(task_id='8', attempt_id=2)

        first = h.dispatcher.decision_for('7', 1)
        second = h.dispatcher.decision_for('8', 2)
        assert (first.reason, first.tip_sha) == ('not_eligible', h.tip)
        assert (second.reason, second.tip_sha) == ('local_granted_first', second_tip)
        assert h.dispatcher.decision_for('7', 2) is None
        assert h.dispatcher.decision_for('9', 1) is None

    async def test_no_archive_root_writes_no_sidecar(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY)
        h.quarantine.add('laptop')

        await h.call(archive_root=None)

        assert list(tmp_path.rglob('*.dispatch-*.json')) == []
        decision = h.dispatcher.decision_for('7', 1)
        assert decision is not None
        assert decision.reason == 'local_granted_first'


# ---------------------------------------------------------------------------
# The remote leg, through a real RemoteRunner
# ---------------------------------------------------------------------------


def _answers(result: VerifyResult) -> VerifyAnswer:
    async def answer(argv: list[str]) -> Answer:
        return 0, result_to_json(result), ''
    return answer


def _exits(rc: int) -> VerifyAnswer:
    async def answer(argv: list[str]) -> Answer:
        return rc, '', 'ssh: connect to host laptop.local port 22: No route to host'
    return answer


def _raises(exc: Exception) -> VerifyAnswer:
    async def answer(argv: list[str]) -> Answer:
        raise exc
    return answer


def _request_id_of(remote_cmd: str) -> str:
    words = shlex.split(remote_cmd)
    return words[words.index('--request-id') + 1]


def _sent_spec(transport: _Transport) -> TaskVerifySpec:
    remote_cmd = transport.argvs[transport.log.index('verify_task')][-1]
    words = shlex.split(remote_cmd)
    return task_spec_from_json(words[words.index('--spec') + 1])


class _Events:
    """A recording event store: every emit, in order."""

    def __init__(self) -> None:
        self.emitted: list[tuple[Any, str | None, dict[str, Any]]] = []

    def emit(self, event_type: Any, *, task_id: str | None = None, data: Any = None, **_: Any) -> None:
        self.emitted.append((event_type, task_id, data or {}))


@pytest.mark.asyncio
class TestRemoteLeg:
    async def test_a_remote_green_is_returned_and_archived(self, tmp_path: Path) -> None:
        transport = _Transport(verify=_answers(_result(True, summary='remote verdict')))
        h = _harness(tmp_path, _ORCH_ONLY, transport=transport)

        result = await h.call()

        assert result.passed is True
        assert result.summary == 'remote verdict'
        assert h.local.calls == []
        task_dir = h.archive_root / '7'
        [pass_summary] = list(task_dir.glob('attempt-1.remote-laptop.pass-summary-*.json'))
        [sidecar_path] = list(task_dir.glob('attempt-1.dispatch-*.json'))
        assert result.archive_log_paths == [str(pass_summary)]
        assert sorted(task_dir.iterdir()) == sorted([pass_summary, sidecar_path])
        sidecar = json.loads(sidecar_path.read_text())
        assert sidecar['decision'] == 'remote'
        assert sidecar['runner'] == 'laptop'
        assert sidecar['reason'] == 'remote'
        assert (sidecar['tip_sha'], sidecar['base_sha']) == (h.tip, h.base)
        assert sidecar['remote_wall_secs'] is not None
        assert sidecar['lease_held_secs'] is not None
        assert sidecar['remote_wait_secs'] >= 0
        _assert_turn_left(h)
        assert h.hooks.unavailable == []
        assert len(h.built) == 1
        spec = _sent_spec(transport)
        assert spec.task_files == (_A_PY,)
        assert spec.attempt_id == 1
        assert spec.tip_sha == h.tip

    async def test_each_turn_runs_on_a_fresh_runner(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))))

        await h.call(attempt_id=1)
        await h.call(attempt_id=2)

        first, second = h.built
        assert first is not second
        assert {first.name, second.name} == {'laptop'}

    async def test_a_dirty_tree_runs_locally_before_any_push(self, tmp_path: Path) -> None:
        transport = _Transport(verify=_answers(_result(True)))
        h = _harness(tmp_path, _ORCH_ONLY, transport=transport)
        (h.repo / 'scratch.txt').write_text('untracked\n')

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        assert h.only_sidecar()['reason'] == 'dirty_tree'
        assert 'push' not in h.transport.log
        assert h.local.observed == [{}]
        _assert_turn_left(h)

    async def test_a_gate_answering_another_deploy_runs_locally_before_any_verify(
        self, tmp_path: Path,
    ) -> None:
        other_deploy = dataclasses.replace(TEST_DEPLOYED_SHA, sha='e' * 40)
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))),
            runner_kwargs={'deployed_sha': other_deploy},
        )

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        assert h.only_sidecar()['reason'] == 'runner_unavailable'
        [(name, skew)] = h.hooks.unavailable
        assert (name, skew.kind) == ('laptop', 'wire_shape')
        assert skew.identity is not None
        assert skew.identity.local.code_sha == other_deploy.sha
        assert skew.identity.remote.code_sha == TEST_DEPLOYED_SHA.sha
        assert h.transport.log == []
        assert len(h.built) == 1
        _assert_turn_left(h)

    async def test_a_gate_built_for_the_dispatch_is_announced_to_its_event_store(
        self, tmp_path: Path,
    ) -> None:
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))),
            runner_kwargs={'gate_built': True},
        )
        events = _Events()

        result = await h.call(event_store=events)

        assert result.passed is True
        assert [(event, task) for event, task, _ in events.emitted] == [
            (EventType.runner_stale, '7'), (EventType.runner_synced, '7'),
        ]
        assert h.only_sidecar()['reason'] == 'remote'

    async def test_an_unreachable_runner_runs_locally_once(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_exits(255)))

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        assert h.only_sidecar()['reason'] == 'runner_unavailable'
        assert h.hooks.unavailable_kinds() == [('laptop', 'transport')]
        assert h.transport.log.count('verify_task') == 1
        _assert_turn_left(h)

    @pytest.mark.parametrize('category', sorted(INFRA_TRANSIENT_CATEGORIES))
    async def test_an_infra_transient_remote_red_is_reported_unavailable_and_reruns_locally(
        self, tmp_path: Path, category: str,
    ) -> None:
        remote_red = _result(False, category=category, summary=f'{category} on the host')
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(remote_red)))

        result = await h.call()

        assert result is h.local.result
        h.only_local_call_with_a_plan()
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision'], sidecar['runner']) == (
            'infra_transient', 'local', 'local',
        )
        [(name, exc)] = h.hooks.unavailable
        assert (name, exc.kind) == ('laptop', 'no_verdict')
        assert str(category) in str(exc)
        assert h.transport.log.count('verify_task') == 1
        _assert_turn_left(h)

    async def test_a_non_infra_remote_red_is_a_verdict_and_calls_no_hook(
        self, tmp_path: Path,
    ) -> None:
        remote_red = _result(False, category='test_failure')
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(remote_red)))

        result = await h.call()

        assert result.passed is False
        assert h.local.calls == []
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['runner']) == ('remote', 'laptop')
        assert h.hooks.unavailable == []
        _assert_turn_left(h)

    async def test_an_unexpected_transport_error_is_a_dispatcher_error(self, tmp_path: Path) -> None:
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_raises(RuntimeError('boom'))),
        )

        with pytest.raises(RuntimeError, match='boom'):
            await h.call()

        assert h.local.calls == []
        assert h.only_sidecar()['reason'] == 'dispatcher_error'
        _assert_turn_left(h)


# ---------------------------------------------------------------------------
# Behavioural-artifact consumers widen the dispatched module set (task 5296)
# ---------------------------------------------------------------------------


def _artifact_config(registry: list[ModuleConfig]) -> OrchestratorConfig:
    return registry_config(registry, git=GitConfig(main_branch='main'), verify_env_probes=[])


def _reader_over(repo: Path) -> Callable[[str], str | None]:
    def read(path: str) -> str | None:
        target = repo / path
        return target.read_text(encoding='utf-8') if target.is_file() else None
    return read


@pytest.mark.asyncio
class TestArtifactConsumerWidening:
    @pytest.mark.parametrize(('artifact', 'task_set', 'expected'), [
        pytest.param(UNBLOCK_SKILL, [], ('orchestrator',), id='skill-prompt'),
        pytest.param(ROOT_YAML, [], ('tests/scripts',), id='root-yaml'),
        pytest.param(
            SPAWN_SH, [ARTIFACT_ORCH_MC], ('orchestrator', 'scripts', 'tests/scripts'),
            id='spawn-sh-beside-own-module',
        ),
    ])
    async def test_the_remote_spec_carries_the_consumer_modules(
        self, tmp_path: Path, artifact: str, task_set: list[ModuleConfig],
        expected: tuple[str, ...],
    ) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'), touch=artifact,
            transport=_Transport(verify=_answers(_result(True))),
            modules=list(task_set), config=_artifact_config(ARTIFACT_MODULES),
        )

        result = await h.call(task_files=[artifact])

        assert result.passed is True
        assert h.only_sidecar()['reason'] == 'remote'
        spec = _sent_spec(h.transport)
        assert tuple(vc.prefix for vc in spec.verify_commands) == expected
        assert spec.global_verify_command is None
        applied, modules = apply_task_verify_spec(OrchestratorConfig(verify_env_probes=[]), spec)
        remote_modules = with_artifact_consumer_modules(applied, modules, spec.task_files, 'task')
        plan = derive_verify_plan(
            list(spec.task_files), remote_modules, applied, _reader_over(h.repo), role='task',
        )
        assert [run.scope_kind for run in plan.runs] != [ScopeKind.TRIVIAL]
        assert executed_module_prefixes(plan) == frozenset(expected)

    async def test_a_deleted_source_file_never_suppresses_a_present_artifact(
        self, tmp_path: Path,
    ) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'), touch=UNBLOCK_SKILL,
            transport=_Transport(verify=_answers(_result(True))),
            modules=[], config=_artifact_config(ARTIFACT_MODULES),
        )

        await h.call(task_files=['skills/factory-init/scripts/find_escalation_port.py', UNBLOCK_SKILL])

        assert h.only_sidecar()['reason'] == 'remote'
        spec = _sent_spec(h.transport)
        assert tuple(vc.prefix for vc in spec.verify_commands) == ('orchestrator',)

    async def test_eligibility_is_decided_over_the_consumer_modules(self, tmp_path: Path) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('tests/scripts',)),
            touch=ROOT_YAML, transport=_Transport(verify=_answers(_result(True))),
            modules=[], config=_artifact_config(ARTIFACT_MODULES),
        )

        await h.call(task_files=[ROOT_YAML])

        sidecar = h.only_sidecar()
        assert (sidecar['decision'], sidecar['reason']) == ('remote', 'remote')
        assert h.local.calls == []

    async def test_a_consumer_module_override_keeps_the_verify_local(self, tmp_path: Path) -> None:
        orchestrator_with_env = dataclasses.replace(ARTIFACT_ORCH_MC, verify_env={'X': '1'})
        registry = [orchestrator_with_env, ARTIFACT_SCRIPTS_MC, ARTIFACT_TESTS_SCRIPTS_MC]
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'), touch=UNBLOCK_SKILL,
            transport=_Transport(verify=_answers(_result(True))),
            modules=[], config=_artifact_config(registry),
        )

        result = await h.call(task_files=[UNBLOCK_SKILL])

        assert result is h.local.result
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision']) == ('not_eligible', 'local')
        assert h.transport.log == []
        assert h.local.calls == [h.expected_call(task_files=[UNBLOCK_SKILL])]


# ---------------------------------------------------------------------------
# The merge screen widens the dispatched module set (task 7920)
# ---------------------------------------------------------------------------

_SCREEN_SEED = (
    (
        'scripts/merge_screen.yaml',
        'checks:\n  - id: ratchet\n    module: scripts\n    node_ids:\n'
        '      - scripts/tests/test_gate.py::test_gate\n',
    ),
    ('scripts/tests/test_gate.py', 'def test_gate():\n    pass\n'),
)
_GHOST_CHECK = '  - id: ghost\n    module: tests/scripts\n    node_ids:\n      - tests/scripts/test_ghost.py\n'
_UNOWNED_PY = 'skills/x.py'


def _screen_config() -> OrchestratorConfig:
    return registry_config(
        ARTIFACT_MODULES, git=GitConfig(main_branch='main'), verify_env_probes=[],
        merge_screen=MergeScreenConfig(manifest='scripts/merge_screen.yaml'),
    )


def _with_ghost(seed: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    (manifest_path, manifest), *files = seed
    return ((manifest_path, manifest + _GHOST_CHECK), *files)


@pytest.mark.asyncio
class TestMergeScreenWidening:
    async def test_the_remote_spec_ships_the_screen_modules_an_orchestrator_diff_demands(
        self, tmp_path: Path,
    ) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'),
            transport=_Transport(verify=_answers(_result(True))),
            modules=[ARTIFACT_ORCH_MC], config=_screen_config(), extra_seed=_SCREEN_SEED,
        )

        result = await h.call()

        assert result.passed is True
        assert h.only_sidecar()['reason'] == 'remote'
        spec = _sent_spec(h.transport)
        assert tuple(vc.prefix for vc in spec.verify_commands) == ('orchestrator', 'scripts')

    async def test_the_screen_is_evaluated_off_the_event_loop_thread(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'),
            transport=_Transport(verify=_answers(_result(True))),
            modules=[ARTIFACT_ORCH_MC], config=_screen_config(), extra_seed=_with_ghost(_SCREEN_SEED),
        )

        with caplog.at_level(logging.WARNING):
            await h.call()

        screen_warnings = [record for record in caplog.records if 'merge screen' in record.getMessage()]
        assert screen_warnings
        assert all(record.thread != threading.get_ident() for record in screen_warnings)
        spec = _sent_spec(h.transport)
        assert tuple(vc.prefix for vc in spec.verify_commands) == ('orchestrator', 'scripts')

    async def test_the_dispatchers_log_names_each_noted_checks_cause(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'),
            transport=_Transport(verify=_answers(_result(True))),
            modules=[ARTIFACT_ORCH_MC], config=_screen_config(), extra_seed=_with_ghost(_SCREEN_SEED),
        )

        with caplog.at_level(logging.WARNING):
            await h.call()

        messages = [record.getMessage() for record in caplog.records if 'merge screen' in record.getMessage()]
        assert any('ghost: ' in message and 'tests/scripts/test_ghost.py is not in the tree' in message for message in messages)

    async def test_remote_modules_eligibility_keys_on_the_tasks_own_modules_not_its_screen(
        self, tmp_path: Path,
    ) -> None:
        orchestrator_check = (
            '  - id: wire\n    module: orchestrator\n    node_ids:\n      - tests/test_wire.py::test_wire\n'
        )
        (manifest_path, manifest), *files = _SCREEN_SEED
        scripts_py = 'scripts/tool.py'
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('orchestrator',)),
            touch=scripts_py, modules=[ARTIFACT_SCRIPTS_MC], config=_screen_config(),
            extra_seed=(
                (manifest_path, manifest + orchestrator_check), *files,
                ('orchestrator/tests/test_wire.py', 'def test_wire():\n    pass\n'),
                (scripts_py, 'CHANGED = 1\n'),
            ),
        )

        result = await h.call(task_files=[scripts_py])

        assert result is h.local.result
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision']) == ('not_eligible', 'local')
        assert h.transport.log == []

    async def test_a_diff_whose_source_no_module_owns_evaluates_no_screen(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        h = _harness(
            tmp_path, TaskVerifyPolicy(host_policy='remote_all'), touch=_UNOWNED_PY,
            transport=_Transport(verify=_answers(_result(True))),
            modules=[ARTIFACT_ORCH_MC], config=_screen_config(),
            extra_seed=(*_with_ghost(_SCREEN_SEED), (_UNOWNED_PY, 'CHANGED = 1\n')),
        )

        with caplog.at_level(logging.WARNING):
            await h.call(task_files=[_UNOWNED_PY])

        assert [record for record in caplog.records if 'merge screen' in record.getMessage()] == []
        spec = _sent_spec(h.transport)
        assert tuple(vc.prefix for vc in spec.verify_commands) == ('orchestrator',)



# ---------------------------------------------------------------------------
# Remote host symmetry: a merge lease and a task turn on one host (decision 16)
# ---------------------------------------------------------------------------


def _merge_spec() -> MergeVerifySpec:
    return MergeVerifySpec(
        verify_commands=(VerifyCommand(prefix='orchestrator', test_command='pytest'),),
        unscoped_typecheck=UnscopedTypecheckSpec(commands=()),
        task_files=(_A_PY,),
        verify_env={},
        cold_timeout_secs=60.0,
    )


@pytest.mark.asyncio
class TestHostSymmetry:
    async def test_a_merge_lease_and_a_task_turn_run_on_one_host_at_once(
        self, tmp_path: Path,
    ) -> None:
        merge_started, merge_release = asyncio.Event(), asyncio.Event()
        task_started, task_release = asyncio.Event(), asyncio.Event()

        async def verify(argv: list[str]) -> Answer:
            if 'verify-merge' in argv[-1]:
                merge_started.set()
                await merge_release.wait()
                return 137, '', 'Killed'
            task_started.set()
            await task_release.wait()
            return 0, result_to_json(_result(True, summary='task verdict')), ''

        transport = _Transport(verify=verify)
        h = _harness(tmp_path, _ORCH_ONLY, transport=transport)
        merge_runner = gated_remote_runner(
            'laptop', 'laptop.local', 'laptop-remote', h.repo,
            run=transport.run, ssh_run=transport.ssh_run, id_factory=lambda: 'merge1',
        )
        allocator = HostAllocator([merge_runner])
        lease = allocator.acquire_remote()
        assert lease is not None and lease.runner is merge_runner
        merging = asyncio.create_task(merge_runner.run_merge_verify(h.tip, _merge_spec()))
        await wait_responsive(merge_started.wait(), label='merge verify started')

        call = asyncio.create_task(h.call())
        await wait_responsive(task_started.wait(), label='task verify started')
        [task_runner] = h.built
        assert task_runner is not merge_runner
        assert task_runner.dispatch_in_flight and merge_runner.dispatch_in_flight
        verifies = [argv[-1] for argv, label in zip(transport.argvs, transport.log, strict=True) if label == 'verify_task']
        assert {_request_id_of(cmd) for cmd in verifies} == {'merge1', 'req1'}

        assert await merge_runner.cancel_verify() == 0
        merge_release.set()
        with pytest.raises(RunnerUnavailable):
            await merging
        await allocator.release(lease)
        assert not call.done()

        task_release.set()
        result = await wait_responsive(call, label='task verify returned')
        assert result.summary == 'task verdict'
        assert h.only_sidecar()['reason'] == 'remote'
        _assert_turn_left(h)

    async def test_a_merge_bench_during_a_task_turn_leaves_the_task_green(
        self, tmp_path: Path,
    ) -> None:
        h: _Harness

        async def verify(argv: list[str]) -> Answer:
            h.pool.mark_unavailable('laptop', RunnerUnavailable('merge path down', kind='transport'))
            return 0, result_to_json(_result(True, summary='task verdict')), ''

        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=verify))

        result = await h.call()

        assert result.summary == 'task verdict'
        assert h.only_sidecar()['reason'] == 'remote'
        assert 'laptop' in h.quarantine
        assert h.hooks.unavailable_kinds() == [('laptop', 'transport')]
        _assert_turn_left(h)


# ---------------------------------------------------------------------------
# The claim's withdrawal of the local run (decision 14)
# ---------------------------------------------------------------------------


def _readmitted_laptop(tmp_path: Path) -> _Harness:
    """A harness whose laptop is benched, so the call's attempt queues there."""
    h = _harness(
        tmp_path, _ORCH_ONLY,
        transport=_Transport(verify=_answers(_result(True, summary='remote verdict'))),
    )
    h.quarantine.add('laptop')
    return h


def _readmit(h: _Harness) -> None:
    """Grant the queued attempt its laptop turn; it resumes before anything scheduled after."""
    h.quarantine.discard('laptop')
    h.pool.note_readmitted('laptop', h.config)


@pytest.mark.asyncio
class TestWithdrawal:
    async def test_a_leg_scheduled_in_the_step_of_the_laptop_grant_never_starts(
        self, tmp_path: Path,
    ) -> None:
        h = _readmitted_laptop(tmp_path)
        started: list[str] = []

        async def ungated_test_leg(plan: AdmissionPlan) -> None:
            plan.latch.mark_granted()
            started.append('test')

        async def readmit_then_start_a_leg(plan: AdmissionPlan) -> None:
            _readmit(h)
            await asyncio.ensure_future(ungated_test_leg(plan))

        h.local.body = readmit_then_start_a_leg

        result = await h.call()

        assert started == []
        assert result.summary == 'remote verdict'
        assert h.only_sidecar()['reason'] == 'remote'
        _assert_turn_left(h)

    async def test_a_withdrawn_local_run_whose_unwind_fails_is_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        h = _readmitted_laptop(tmp_path)

        async def readmit_then_fail_to_unwind(_plan: AdmissionPlan) -> None:
            _readmit(h)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise RuntimeError('leg cleanup failed') from None

        h.local.body = readmit_then_fail_to_unwind
        caplog.set_level(logging.DEBUG, logger=_DISPATCH_LOGGER)

        result = await h.call()

        assert result.summary == 'remote verdict'
        [record] = [r for r in caplog.records if r.exc_info and 'leg cleanup failed' in str(r.exc_info[1])]
        assert (record.name, record.levelno) == (_DISPATCH_LOGGER, logging.WARNING)
        _assert_turn_left(h)


# ---------------------------------------------------------------------------
# Cancellation while the remote verify is in flight
# ---------------------------------------------------------------------------


def _hangs(started: asyncio.Event) -> VerifyAnswer:
    async def answer(argv: list[str]) -> Answer:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError('a never-set event was set')
    return answer


def _hangs_then_raises(started: asyncio.Event, exc: Exception) -> VerifyAnswer:
    async def answer(argv: list[str]) -> Answer:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise exc from None
        raise AssertionError('a never-set event was set')
    return answer


def _pending_tasks() -> set[asyncio.Task[Any]]:
    current = asyncio.current_task()
    return {t for t in asyncio.all_tasks() if t is not current and not t.done()}


async def _cancel_mid_verify(h: _Harness, started: asyncio.Event) -> None:
    before = _pending_tasks()
    call = asyncio.create_task(h.call())
    await wait_responsive(started.wait(), label='dispatch reached its hang point')

    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert _pending_tasks() == before


@pytest.mark.asyncio
class TestCancellation:
    async def test_cancel_verify_is_issued_while_the_dispatch_is_in_flight(
        self, tmp_path: Path,
    ) -> None:
        started = asyncio.Event()
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_hangs(started)))

        await _cancel_mid_verify(h, started)

        log = h.transport.log
        assert 'cancel_verify' in log
        assert log.index('verify_task') < log.index('cancel_verify') < log.index('delete_ref')
        cancel_argv = h.transport.argvs[log.index('cancel_verify')]
        assert 'orchestrator cancel-verify --request-id req1' in cancel_argv[-1]
        _assert_turn_left(h)
        assert h.sidecars() == []
        assert h.dispatcher.decision_for('7', 1) is None
        assert h.local.calls == []

    async def test_the_turn_is_held_until_the_cancelled_dispatch_unwinds(
        self, tmp_path: Path,
    ) -> None:
        started = asyncio.Event()
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_hangs(started)))
        h.transport.on_delete_ref = lambda: (h.laptop_turns(), dict(h.pool.holders()))

        await _cancel_mid_verify(h, started)

        assert h.transport.at_delete_ref == [((0, 1), {'laptop': 'task:7'})]
        log = h.transport.log
        assert log.index('verify_task') < log.index('cancel_verify') < log.index('delete_ref')
        _assert_turn_left(h)

    async def test_a_failed_cancel_never_probed_clean_benches_the_host(
        self, tmp_path: Path,
    ) -> None:
        started = asyncio.Event()
        transport = _Transport(verify=_hangs(started), cancel_rc=1, pgrep_rc=0)
        h = _harness(tmp_path, _ORCH_ONLY, transport=transport)
        transport.on_delete_ref = lambda: (h.laptop_turns(), dict(h.pool.holders()))

        await _cancel_mid_verify(h, started)

        assert transport.at_delete_ref == [((0, 1), {'laptop': 'task:7'})]
        log = transport.log
        assert log.index('cancel_verify') < log.index('delete_ref') < log.index('pgrep')
        assert h.hooks.unavailable_kinds() == [('laptop', 'transport')]
        _assert_turn_left(h)

        result = await h.call(attempt_id=2)

        assert result is h.local.result
        assert h.only_sidecar(attempt_id=2)['reason'] == 'local_granted_first'
        assert log.count('verify_task') == 1
        _assert_turn_left(h)

    async def test_a_cancel_while_the_tip_is_pushed_leaves_the_turn(self, tmp_path: Path) -> None:
        transport = _Transport(hang_on='push')
        h = _harness(tmp_path, _ORCH_ONLY, transport=transport)

        await _cancel_mid_verify(h, transport.reached)

        assert transport.log == ['push']
        assert transport.argvs[0][-1] == f'{h.tip}:refs/merge-verify/req1'
        _assert_turn_left(h)
        assert h.hooks.unavailable == []
        assert h.sidecars() == []
        assert h.local.calls == []

    async def test_a_remote_leg_that_fails_while_being_reaped_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        started = asyncio.Event()
        verify = _hangs_then_raises(started, RuntimeError('torn down'))
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=verify))
        caplog.set_level(logging.DEBUG, logger=_DISPATCH_LOGGER)

        await _cancel_mid_verify(h, started)

        [record] = [r for r in caplog.records if 'torn down' in r.getMessage()]
        assert record.name == _DISPATCH_LOGGER
        _assert_turn_left(h)

    async def test_a_cancel_verify_that_raises_still_leaves_the_turn(self, tmp_path: Path) -> None:
        started = asyncio.Event()
        transport = _Transport(verify=_hangs(started), cancel_raises=RuntimeError('ssh died'))
        h = _harness(tmp_path, _ORCH_ONLY, transport=transport)

        await _cancel_mid_verify(h, started)

        log = transport.log
        assert log.index('cancel_verify') < log.index('delete_ref') < log.index('pgrep')
        _assert_turn_left(h)
        assert h.hooks.unavailable == []


# ---------------------------------------------------------------------------
# Parity knobs, read per call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestParity:
    async def test_every_nth_remote_verdict_is_cross_checked_locally(self, tmp_path: Path) -> None:
        policy = dataclasses.replace(_ORCH_ONLY, cross_check_every_n=2)
        transport = _Transport(verify=_answers(_result(True, summary='remote verdict')))
        h = _harness(tmp_path, policy, transport=transport)

        first = await h.call(attempt_id=1)
        assert first.summary == 'remote verdict'
        assert h.local.calls == []
        assert h.only_sidecar(attempt_id=1)['reason'] == 'remote'
        assert h.only_sidecar(attempt_id=1)['cross_check'] is None

        second = await h.call(attempt_id=2)
        assert second is h.local.result
        assert h.local.calls == [h.expected_call(attempt_id=2)]
        assert h.transport.log.count('verify_task') == 2
        sidecar = h.only_sidecar(attempt_id=2)
        assert (sidecar['reason'], sidecar['decision'], sidecar['runner']) == (
            'cross_check', 'local', 'local',
        )
        assert sidecar['cross_check'] == {'remote_passed': True, 'local_passed': True, 'agree': True}
        assert sidecar['remote_wall_secs'] is not None
        assert h.local.observed == [{}]

        transport.verify = _answers(_result(False, category='test_failure'))
        third = await h.call(attempt_id=3)
        assert third.passed is False
        assert h.only_sidecar(attempt_id=3)['reason'] == 'remote'

        fourth = await h.call(attempt_id=4)
        assert fourth is h.local.result
        assert h.only_sidecar(attempt_id=4)['cross_check'] == {
            'remote_passed': False, 'local_passed': True, 'agree': False,
        }
        _assert_turn_left(h)

    async def test_a_local_fallback_does_not_consume_a_cross_check_turn(
        self, tmp_path: Path,
    ) -> None:
        policy = dataclasses.replace(_ORCH_ONLY, cross_check_every_n=2)
        h = _harness(tmp_path, policy, transport=_Transport(verify=_answers(_result(True))))

        await h.call(attempt_id=1)
        h.quarantine.add('laptop')
        await h.call(attempt_id=2)
        h.quarantine.discard('laptop')
        await h.call(attempt_id=3)

        assert h.only_sidecar(attempt_id=2)['reason'] == 'local_granted_first'
        assert h.only_sidecar(attempt_id=3)['reason'] == 'cross_check'

    async def test_a_remote_red_is_confirmed_locally(self, tmp_path: Path) -> None:
        policy = dataclasses.replace(_ORCH_ONLY, red_confirms_locally=True)
        remote_red = _result(False, category='test_failure')
        h = _harness(tmp_path, policy, transport=_Transport(verify=_answers(remote_red)))

        result = await h.call()

        assert result is h.local.result
        assert h.local.calls == [h.expected_call()]
        sidecar = h.only_sidecar()
        assert (sidecar['reason'], sidecar['decision'], sidecar['runner']) == (
            'red_confirm', 'local', 'local',
        )
        assert sidecar['red_confirmed_locally'] == {'remote_passed': False, 'local_passed': True}
        assert sidecar['cross_check'] is None
        _assert_turn_left(h)

    @pytest.mark.parametrize(('knobs', 'remote'), [
        pytest.param({'cross_check_every_n': 1}, _result(True), id='cross_check'),
        pytest.param(
            {'red_confirms_locally': True}, _result(False, category='test_failure'), id='red_confirm',
        ),
    ])
    async def test_a_parity_rerun_takes_a_fresh_plan_of_its_own(
        self, tmp_path: Path, knobs: dict[str, Any], remote: VerifyResult,
    ) -> None:
        h = _harness(tmp_path, dataclasses.replace(_ORCH_ONLY, **knobs))
        turns: list[AdmissionRequest] = []

        async def remote_verdict(argv: list[str]) -> tuple[int, str, str]:
            turns.extend(holder.request for holder in h.pool.gate('laptop').snapshot().holders)
            return 0, result_to_json(remote), ''

        h.transport.verify = remote_verdict

        result = await h.call()

        assert result is h.local.result
        [race_turn] = turns
        assert race_turn.priority_wiring is h.wiring
        plan = h.only_local_call_with_a_plan()
        assert plan.plan_id != race_turn.plan_id

    async def test_a_remote_green_is_not_confirmed_locally(self, tmp_path: Path) -> None:
        policy = dataclasses.replace(_ORCH_ONLY, red_confirms_locally=True)
        h = _harness(tmp_path, policy, transport=_Transport(verify=_answers(_result(True))))

        result = await h.call()

        assert result.passed is True
        assert h.local.calls == []
        assert h.only_sidecar()['reason'] == 'remote'

    async def test_a_policy_reloaded_to_local_short_circuits(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))))
        await h.call(attempt_id=1)

        h.policy = TaskVerifyPolicy()
        result = await h.call(attempt_id=2)

        assert result is h.local.result
        assert h.local.calls == [h.expected_call(attempt_id=2)]
        assert h.sidecars(attempt_id=2) == []
        assert h.dispatcher.decision_for('7', 2) is None
        assert h.only_sidecar(attempt_id=1)['reason'] == 'remote'

    async def test_a_local_run_failure_keeps_the_route_reason(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY)
        h.quarantine.add('laptop')
        h.local.raises = VerifyInfraError('test', 28, 'No space left on device')

        with pytest.raises(VerifyInfraError):
            await h.call()

        assert h.only_sidecar()['reason'] == 'local_granted_first'
        _assert_turn_left(h)


# ---------------------------------------------------------------------------
# Lane facts on the dispatch record (PRD plans/task-verify-lanes-prd.md C8)
# ---------------------------------------------------------------------------


def _with_lane(
    result: VerifyResult, *, lane: str = '', kept: bool = False, note: str = '',
) -> VerifyResult:
    return dataclasses.replace(result, host_lane=lane, host_lane_kept=kept, host_lane_note=note)


def _lane_facts(sidecar: dict[str, Any]) -> tuple[Any, ...]:
    return (
        sidecar['remote_runner'], sidecar['host_lane'], sidecar['host_lane_kept'],
        sidecar['host_lane_note'],
    )


def _sidecar_path(h: _Harness, attempt_id: int = 1) -> Path:
    [path] = (h.archive_root / '7').glob(f'attempt-{attempt_id}.dispatch-*.json')
    return path


def _recorded_at(sidecar: dict[str, Any]) -> datetime:
    recorded_at = datetime.fromisoformat(sidecar['recorded_at'])
    assert recorded_at.tzinfo is not None
    return recorded_at


@pytest.mark.asyncio
class TestLaneFactsOnTheRecord:
    async def test_row18_a_remote_verdict_records_its_lane_facts_and_time(
        self, tmp_path: Path,
    ) -> None:
        remote = _with_lane(_result(True), lane='_task-verify-0', note='lane_recreated')
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(remote)))

        before = datetime.now(UTC)
        await h.call()
        after = datetime.now(UTC)

        sidecar = h.only_sidecar()
        assert (sidecar['decision'], sidecar['runner']) == ('remote', 'laptop')
        assert _lane_facts(sidecar) == ('laptop', '_task-verify-0', False, 'lane_recreated')
        recorded_at = _recorded_at(sidecar)
        assert before <= recorded_at <= after
        assert _sidecar_path(h).name == (
            f"attempt-1.dispatch-{recorded_at.strftime('%Y%m%dT%H%M%S_%fZ')}.json"
        )

    @pytest.mark.parametrize(('knobs', 'remote', 'reason'), [
        pytest.param(
            {'cross_check_every_n': 1},
            _with_lane(_result(True), lane='_task-verify-0', kept=True),
            'cross_check', id='cross_check',
        ),
        pytest.param(
            {'red_confirms_locally': True},
            _with_lane(_result(False, category='test_failure'), note='no_free_lane'),
            'red_confirm', id='red_confirm',
        ),
    ])
    async def test_row19_a_local_rerun_keeps_the_remote_results_lane_facts(
        self, tmp_path: Path, knobs: dict[str, Any], remote: VerifyResult, reason: str,
    ) -> None:
        policy = dataclasses.replace(_ORCH_ONLY, **knobs)
        h = _harness(tmp_path, policy, transport=_Transport(verify=_answers(remote)))

        result = await h.call()

        assert result is h.local.result
        sidecar = h.only_sidecar()
        assert (sidecar['runner'], sidecar['reason']) == ('local', reason)
        assert _lane_facts(sidecar) == (
            'laptop', remote.host_lane, remote.host_lane_kept, remote.host_lane_note,
        )
        _recorded_at(sidecar)

    @pytest.mark.parametrize(('policy', 'touch', 'verify', 'reason'), [
        pytest.param(
            TaskVerifyPolicy(host_policy='remote_modules', remote_modules=('fused_memory',)),
            _A_PY, _never_called, 'not_eligible', id='not-eligible',
        ),
        pytest.param(_ORCH_ONLY, _A_PY, _exits(255), 'runner_unavailable', id='unavailable'),
        pytest.param(
            _ORCH_ONLY, _A_PY,
            _answers(_with_lane(
                _result(False, category=sorted(INFRA_TRANSIENT_CATEGORIES)[0]),
                lane='_task-verify-0',
            )),
            'infra_transient', id='infra-transient',
        ),
    ])
    async def test_a_dispatch_with_no_remote_result_records_the_lane_defaults(
        self, tmp_path: Path, policy: TaskVerifyPolicy, touch: str, verify: VerifyAnswer,
        reason: str,
    ) -> None:
        h = _harness(tmp_path, policy, touch=touch, transport=_Transport(verify=verify))

        result = await h.call()

        assert result is h.local.result
        sidecar = h.only_sidecar()
        assert sidecar['reason'] == reason
        assert _lane_facts(sidecar) == (None, '', False, '')
        _recorded_at(sidecar)


def _bound_lane_alarm(tmp_path: Path) -> tuple[DegradedLaneAlarm, ReportedStores]:
    stores = bound_reporter(tmp_path / 'cold-fallbacks')
    return DegradedLaneAlarm(stores.reporter), stores


def _pending_lane_alarms(stores: ReportedStores) -> list[Any]:
    return stores.pending(ColdFallbackSite.TASK_VERIFY_LANE, ShortfallReason.NO_FREE_LANE)


@pytest.mark.asyncio
class TestDegradedLaneAlarmFromTheDispatcher:
    async def test_the_first_degraded_remote_verdict_files_one_l1_and_the_next_appends(
        self, tmp_path: Path,
    ) -> None:
        alarm, stores = _bound_lane_alarm(tmp_path)
        degraded = _with_lane(_result(True), note='no_free_lane')
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(degraded)),
            lane_alarm=alarm,
        )

        first = await h.call(attempt_id=1)

        assert first.passed is True
        assert h.local.calls == []
        assert h.hooks.unavailable == []
        assert 'laptop' not in h.quarantine
        [record] = _pending_lane_alarms(stores)
        assert record.level == 1
        assert 'laptop' in record.detail
        assert h.tip in record.detail

        await h.call(attempt_id=2)

        [appended] = _pending_lane_alarms(stores)
        assert (appended.id, appended.dedupe_count) == (record.id, 1)

    async def test_a_kept_verdict_files_nothing_and_resolves_nothing(self, tmp_path: Path) -> None:
        alarm, stores = _bound_lane_alarm(tmp_path)
        degraded = _with_lane(_result(True), note='no_free_lane')
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(degraded)),
            lane_alarm=alarm,
        )
        await h.call(attempt_id=1)
        [record] = _pending_lane_alarms(stores)

        h.transport.verify = _answers(
            _with_lane(_result(True), lane='_task-verify-0', kept=True),
        )
        await h.call(attempt_id=2)

        assert stores.all_pending() == [record]
        assert len(stores.events()) == 1

    @pytest.mark.parametrize(('knobs', 'remote'), [
        pytest.param({'cross_check_every_n': 1}, _result(True), id='cross_check'),
        pytest.param(
            {'red_confirms_locally': True}, _result(False, category='test_failure'),
            id='red_confirm',
        ),
    ])
    async def test_a_remote_verdict_rerun_locally_still_files(
        self, tmp_path: Path, knobs: dict[str, Any], remote: VerifyResult,
    ) -> None:
        alarm, stores = _bound_lane_alarm(tmp_path)
        degraded = _with_lane(remote, note='no_free_lane')
        h = _harness(
            tmp_path, dataclasses.replace(_ORCH_ONLY, **knobs),
            transport=_Transport(verify=_answers(degraded)), lane_alarm=alarm,
        )

        await h.call(attempt_id=1)

        assert h.only_sidecar(attempt_id=1)['runner'] == 'local'
        [record] = _pending_lane_alarms(stores)
        assert record.level == 1

    async def test_an_unavailable_remote_leg_reports_nothing(self, tmp_path: Path) -> None:
        alarm, stores = _bound_lane_alarm(tmp_path)
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_exits(255)), lane_alarm=alarm)

        await h.call(attempt_id=1)

        assert h.only_sidecar(attempt_id=1)['reason'] == 'runner_unavailable'
        assert stores.all_pending() == []
        assert stores.events() == []
        h.quarantine.discard('laptop')

        h.transport.verify = _answers(_with_lane(_result(True), note='no_free_lane'))
        await h.call(attempt_id=2)

        assert h.only_sidecar(attempt_id=2)['reason'] == 'remote'
        [record] = _pending_lane_alarms(stores)
        assert record.level == 1


# ---------------------------------------------------------------------------
# The harness's seams: the policy read from config, and the green's runner
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures('code_default_config')
class TestPolicyFromConfig:
    def test_default_config_is_the_local_policy(self) -> None:
        assert task_verify_dispatch.policy_from_config(OrchestratorConfig()) == TaskVerifyPolicy()

    def test_every_key_maps_onto_the_policy(self) -> None:
        config = OrchestratorConfig(
            verify_task_host_policy='remote_modules',
            verify_task_remote_modules=['orchestrator'],
            verify_task_remote_cross_check_every_n=5,
            verify_task_remote_red_confirms_locally=True,
        )

        assert task_verify_dispatch.policy_from_config(config) == TaskVerifyPolicy(
            'remote_modules', ('orchestrator',), 5, True,
        )

    def test_a_reload_reaches_the_next_read_of_the_same_config(self) -> None:
        live = OrchestratorConfig()
        apply_reload(live, OrchestratorConfig(
            verify_task_host_policy='remote_modules', verify_task_remote_modules=['orchestrator'],
        ))

        assert task_verify_dispatch.policy_from_config(live) == TaskVerifyPolicy(
            'remote_modules', ('orchestrator',),
        )


class _RecordingPort:
    def __init__(self, decision: DispatchDecision | None) -> None:
        self.decision = decision
        self.asked: list[tuple[str, int]] = []

    def decision_for(self, task_id: str, attempt_id: int) -> DispatchDecision | None:
        self.asked.append((task_id, attempt_id))
        return self.decision


class TestVerdictRunner:
    def test_a_recorded_decision_names_its_runner(self) -> None:
        port = _RecordingPort(_decision('remote', runner='laptop'))

        assert task_verify_dispatch.verdict_runner(port, '7', 2) == 'laptop'
        assert port.asked == [('7', 2)]

    def test_no_decision_for_the_attempt_is_local(self) -> None:
        port = _RecordingPort(None)

        assert task_verify_dispatch.verdict_runner(port, '7', 1) == task_verify_dispatch.LOCAL_RUNNER

    def test_no_port_is_local(self) -> None:
        assert task_verify_dispatch.verdict_runner(None, '7', 1) == task_verify_dispatch.LOCAL_RUNNER

    def test_the_plain_local_verify_is_local(self) -> None:
        assert task_verify_dispatch.verdict_runner(
            run_scoped_verification, '7', 1,
        ) == task_verify_dispatch.LOCAL_RUNNER

    def test_the_local_runner_is_the_pool_s_local_name(self) -> None:
        assert task_verify_dispatch.LOCAL_RUNNER == 'local'


@pytest.mark.asyncio
class TestVerdictRunnerOverTheRealDispatcher:
    async def test_a_remote_green_reads_as_the_remote_host(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))))

        await h.call()

        assert task_verify_dispatch.verdict_runner(h.dispatcher, '7', 1) == 'laptop'

    async def test_a_local_policy_call_reads_as_local(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy())

        await h.call()

        assert task_verify_dispatch.verdict_runner(
            h.dispatcher, '7', 1,
        ) == task_verify_dispatch.LOCAL_RUNNER

    async def test_the_runner_is_read_per_attempt(self, tmp_path: Path) -> None:
        h = _harness(tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))))
        await h.call(attempt_id=1)

        h.policy = TaskVerifyPolicy()
        await h.call(attempt_id=2)

        assert task_verify_dispatch.verdict_runner(h.dispatcher, '7', 1) == 'laptop'
        assert task_verify_dispatch.verdict_runner(
            h.dispatcher, '7', 2,
        ) == task_verify_dispatch.LOCAL_RUNNER


@pytest.mark.asyncio
class TestStaleDecisionAfterRollback:
    async def test_a_local_call_drops_the_decision_an_earlier_route_recorded(
        self, tmp_path: Path,
    ) -> None:
        h = _harness(tmp_path, TaskVerifyPolicy(host_policy='remote_all'), remotes=())
        await h.call()
        assert h.dispatcher.decision_for('7', 1).reason == 'no_host'

        h.policy = TaskVerifyPolicy()
        result = await h.call()

        assert result is h.local.result
        assert h.local.calls == [h.expected_call(), h.expected_call()]
        assert len(h.sidecars()) == 1
        assert h.dispatcher.decision_for('7', 1) is None


# ---------------------------------------------------------------------------
# Task 8261: a granted remote turn reports what its priority pick read
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRemotePriorityPick:
    async def test_a_remote_turn_granted_under_priority_reports_one_pick(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(
            git=GitConfig(main_branch='main'), verify_env_probes=[], verify_admission_order='priority',
        )
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))), config=config,
        )

        result = await h.call()

        assert result.passed is True
        assert h.only_sidecar()['reason'] == 'remote'
        assert h.picks == [h.tiers['7']]

    async def test_a_remote_turn_granted_under_arrival_reports_nothing(self, tmp_path: Path) -> None:
        config = OrchestratorConfig(
            git=GitConfig(main_branch='main'), verify_env_probes=[], verify_admission_order='arrival',
        )
        h = _harness(
            tmp_path, _ORCH_ONLY, transport=_Transport(verify=_answers(_result(True))), config=config,
        )

        result = await h.call()

        assert result.passed is True
        assert h.only_sidecar()['reason'] == 'remote'
        assert h.picks == []
