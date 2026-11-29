"""Tests for orchestrator.warm_base_promote: the promote-by-need policy (task 6696 ruling 2)."""

import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from _git_fixtures import seed_repo

from orchestrator.warm_base_promote import (
    MERGE_VERIFY_BUILT_AT_REF,
    BaseLag,
    PromoteDecision,
    PromotePolicy,
    PromoteReason,
    decide_promote,
    measure_base_lag,
    pin_built_commit,
    promote_if_due,
    read_base_stamp,
    unpin_built_commit,
)

_STAMP = 'a' * 40
_CARGO_PATHS = ('Cargo.lock', 'rust-toolchain.toml')


def _policy(max_landings_behind: int = 50) -> PromotePolicy:
    return PromotePolicy(max_landings_behind=max_landings_behind, on_change_paths=_CARGO_PATHS)


class TestDecidePromote:
    def test_an_unreadable_stamp_is_due(self) -> None:
        lag = BaseLag(stamp=None, landings_behind=None, build_inputs_changed=None)
        decision = decide_promote(lag, _policy())
        assert decision.reason is PromoteReason.STAMP_UNREADABLE
        assert decision.due
        assert decision.lag == lag

    @pytest.mark.parametrize(
        ('landings_behind', 'build_inputs_changed'),
        [(None, False), (3, None), (None, None)],
    )
    def test_a_stamp_git_cannot_measure_is_due(
        self, landings_behind: int | None, build_inputs_changed: bool | None,
    ) -> None:
        lag = BaseLag(
            stamp=_STAMP, landings_behind=landings_behind, build_inputs_changed=build_inputs_changed,
        )
        decision = decide_promote(lag, _policy())
        assert decision.reason is PromoteReason.STAMP_UNRESOLVABLE
        assert decision.due

    def test_changed_build_inputs_win_over_a_small_lag(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=1, build_inputs_changed=True)
        decision = decide_promote(lag, _policy(50))
        assert decision.reason is PromoteReason.BUILD_INPUTS_CHANGED
        assert decision.due

    def test_more_than_the_maximum_landings_behind_is_due(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=51, build_inputs_changed=False)
        decision = decide_promote(lag, _policy(50))
        assert decision.reason is PromoteReason.BEHIND
        assert decision.due

    def test_exactly_the_maximum_landings_behind_is_not_due(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=50, build_inputs_changed=False)
        decision = decide_promote(lag, _policy(50))
        assert decision.reason is PromoteReason.WITHIN_LAG
        assert not decision.due

    def test_a_zero_maximum_promotes_after_every_eligible_landing(self) -> None:
        lag = BaseLag(stamp=_STAMP, landings_behind=1, build_inputs_changed=False)
        decision = decide_promote(lag, _policy(0))
        assert decision.reason is PromoteReason.BEHIND
        assert decision.due


class TestPromoteDecisionDueness:
    @pytest.mark.parametrize('reason', list(PromoteReason))
    def test_due_follows_from_the_reason(self, reason: PromoteReason) -> None:
        not_due = {PromoteReason.PIN_FAILED, PromoteReason.WITHIN_LAG}
        assert PromoteDecision(reason=reason, lag=None).due is (reason not in not_due)


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _commit(repo: Path, relpath: str, text: str) -> str:
    (repo / relpath).write_text(text)
    _git(repo, 'add', relpath)
    _git(repo, 'commit', '-q', '-m', f'touch {relpath}')
    return _git(repo, 'rev-parse', 'HEAD')


def _gen_dir_base(base_dir: Path, *, stamp_text: str | None) -> Path:
    """A reify-style base: ``target -> target.gen.3``, stamped in ``target.gen.3.basecommit``."""
    base_dir.mkdir(parents=True)
    (base_dir / 'target.gen.3').mkdir()
    target = base_dir / 'target'
    target.symlink_to('target.gen.3')
    if stamp_text is not None:
        (base_dir / 'target.gen.3.basecommit').write_text(stamp_text)
    return target


class TestReadBaseStamp:
    def test_a_gen_dir_symlink_yields_its_basecommit(self, tmp_path: Path) -> None:
        sha = 'b' * 40
        target = _gen_dir_base(tmp_path / 'base', stamp_text=f'{sha}\n')
        assert read_base_stamp(target) == sha

    def test_a_plain_directory_has_no_stamp(self, tmp_path: Path) -> None:
        target = tmp_path / 'base' / 'target'
        target.mkdir(parents=True)
        assert read_base_stamp(target) is None

    @pytest.mark.parametrize('stamp_text', [None, '', '  \n'])
    def test_a_missing_or_blank_basecommit_has_no_stamp(
        self, tmp_path: Path, stamp_text: str | None,
    ) -> None:
        target = _gen_dir_base(tmp_path / 'base', stamp_text=stamp_text)
        assert read_base_stamp(target) is None


@pytest.fixture
def side_branched_repo(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """main is A-B-C-D; S is a side commit on B that main never merges.

    S stands for a pre-rebase merge commit: a truthful stamp that is not an
    ancestor of main. C adds Cargo.lock; D touches an unrelated file.
    """
    repo = seed_repo(tmp_path / 'repo')
    shas = {'A': _git(repo, 'rev-parse', 'HEAD')}
    shas['B'] = _commit(repo, 'b.txt', 'b\n')
    _git(repo, 'checkout', '-q', '-b', 'side')
    shas['S'] = _commit(repo, 's.txt', 's\n')
    _git(repo, 'checkout', '-q', 'main')
    shas['C'] = _commit(repo, 'Cargo.lock', 'lock\n')
    shas['D'] = _commit(repo, 'd.txt', 'd\n')
    return repo, shas


@pytest.mark.asyncio
class TestMeasureBaseLag:
    async def test_a_non_ancestor_stamp_counts_main_landings_since_its_fork(
        self, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        lag = await measure_base_lag(
            repo, stamp=shas['S'], built_commit=shas['D'],
            main_ref='refs/heads/main', on_change_paths=_CARGO_PATHS,
        )
        assert lag.stamp == shas['S']
        assert lag.landings_behind == 2

    async def test_a_changed_cargo_lock_is_a_changed_build_input(
        self, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        lag = await measure_base_lag(
            repo, stamp=shas['B'], built_commit=shas['C'],
            main_ref='refs/heads/main', on_change_paths=_CARGO_PATHS,
        )
        assert lag.build_inputs_changed is True

    async def test_an_unrelated_change_leaves_build_inputs_unchanged(
        self, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        lag = await measure_base_lag(
            repo, stamp=shas['C'], built_commit=shas['D'],
            main_ref='refs/heads/main', on_change_paths=_CARGO_PATHS,
        )
        assert lag.build_inputs_changed is False
        assert lag.landings_behind == 1

    async def test_no_on_change_paths_never_consults_git_for_inputs(
        self, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, _shas = side_branched_repo
        lag = await measure_base_lag(
            repo, stamp='0' * 40, built_commit='0' * 40,
            main_ref='refs/heads/main', on_change_paths=(),
        )
        assert lag.build_inputs_changed is False

    async def test_an_unknown_stamp_is_unmeasured(
        self, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        lag = await measure_base_lag(
            repo, stamp='0' * 40, built_commit=shas['D'],
            main_ref='refs/heads/main', on_change_paths=_CARGO_PATHS,
        )
        assert lag.landings_behind is None
        assert lag.build_inputs_changed is None


def _pinned(repo: Path) -> str | None:
    out = subprocess.run(
        ['git', 'rev-parse', '--verify', '-q', MERGE_VERIFY_BUILT_AT_REF],
        cwd=repo, capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else None


@pytest.mark.asyncio
class TestBuiltAtPin:
    async def test_pin_writes_the_ref(self, side_branched_repo: tuple[Path, dict[str, str]]) -> None:
        repo, shas = side_branched_repo
        assert await pin_built_commit(repo, shas['S']) is True
        assert _pinned(repo) == shas['S']

    async def test_unpin_deletes_the_ref(self, side_branched_repo: tuple[Path, dict[str, str]]) -> None:
        repo, shas = side_branched_repo
        await pin_built_commit(repo, shas['S'])
        assert await unpin_built_commit(repo) is True
        assert _pinned(repo) is None

    async def test_unpin_of_an_absent_ref_succeeds(
        self, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, _shas = side_branched_repo
        assert await unpin_built_commit(repo) is True
        assert _pinned(repo) is None

    async def test_pin_refuses_a_non_commit(self, side_branched_repo: tuple[Path, dict[str, str]]) -> None:
        repo, _shas = side_branched_repo
        assert await pin_built_commit(repo, '0' * 40) is False
        assert _pinned(repo) is None


class _RecordingRefresh:
    """A refresh that records the pin the project script would read at each call."""

    def __init__(self, repo: Path) -> None:
        self._repo = repo
        self.pins_seen: list[str | None] = []

    async def __call__(self) -> bool:
        self.pins_seen.append(_pinned(self._repo))
        return True


async def _promote(
    repo: Path, base_target: Path, built_commit: str, refresh: Callable[[], Awaitable[bool]],
) -> PromoteDecision:
    return await promote_if_due(
        repo, base_target=base_target, built_commit=built_commit,
        main_ref='refs/heads/main', policy=_policy(50), refresh=refresh,
    )


def _offered_build_changing_cargo_lock(repo: Path) -> str:
    _git(repo, 'checkout', '-q', '-b', 'offered')
    sha = _commit(repo, 'Cargo.lock', 'lock v2\n')
    _git(repo, 'checkout', '-q', 'main')
    return sha


@pytest.mark.asyncio
class TestPromoteIfDue:
    async def test_no_stamp_on_disk_pins_and_promotes(
        self, tmp_path: Path, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        refresh = _RecordingRefresh(repo)
        decision = await _promote(repo, tmp_path / 'no-base' / 'target', shas['D'], refresh)
        assert decision.reason is PromoteReason.STAMP_UNREADABLE
        assert refresh.pins_seen == [shas['D']]

    async def test_a_stamp_within_the_lag_pins_without_promoting(
        self, tmp_path: Path, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        base_target = _gen_dir_base(tmp_path / 'base', stamp_text=f"{shas['C']}\n")
        refresh = _RecordingRefresh(repo)
        decision = await _promote(repo, base_target, shas['D'], refresh)
        assert decision.reason is PromoteReason.WITHIN_LAG
        assert decision.lag == BaseLag(stamp=shas['C'], landings_behind=1, build_inputs_changed=False)
        assert refresh.pins_seen == []
        assert _pinned(repo) == shas['D']

    async def test_a_changed_cargo_lock_promotes_at_once(
        self, tmp_path: Path, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, shas = side_branched_repo
        base_target = _gen_dir_base(tmp_path / 'base', stamp_text=f"{shas['C']}\n")
        offered = _offered_build_changing_cargo_lock(repo)
        refresh = _RecordingRefresh(repo)
        decision = await _promote(repo, base_target, offered, refresh)
        assert decision.reason is PromoteReason.BUILD_INPUTS_CHANGED
        assert refresh.pins_seen == [offered]

    async def test_a_rejected_pin_never_promotes(
        self, tmp_path: Path, side_branched_repo: tuple[Path, dict[str, str]],
    ) -> None:
        repo, _shas = side_branched_repo
        refresh = _RecordingRefresh(repo)
        decision = await _promote(repo, tmp_path / 'no-base' / 'target', '0' * 40, refresh)
        assert decision == PromoteDecision(PromoteReason.PIN_FAILED, None)
        assert refresh.pins_seen == []
        assert _pinned(repo) is None
