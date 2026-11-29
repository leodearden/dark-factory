"""Tests for orchestrator.warm_base_promote: the promote-by-need policy (task 6696 ruling 2)."""

import subprocess
from pathlib import Path

import pytest
from _git_fixtures import seed_repo

from orchestrator.warm_base_promote import (
    BaseLag,
    PromoteDecision,
    PromotePolicy,
    PromoteReason,
    decide_promote,
    measure_base_lag,
    read_base_stamp,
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
