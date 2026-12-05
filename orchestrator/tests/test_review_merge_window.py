"""A focused review's merge window is main's net change across the task merges it covers.

Drives ``read_merge_window`` over real repos where task merges land on main the
way the merge lane lands them (``--no-ff``), and ``render_review_scope`` over
the windows it returns.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from _review_merge_repo import (
    commit_off_main,
    commit_on_main,
    git_out,
    land_task_merge,
    scratch_review_repo,
)

from orchestrator.review_merge_window import (
    SCOPE_NAMED_PATH_CAP,
    MergeWindow,
    read_merge_window,
    render_review_scope,
)

pytestmark = pytest.mark.medium

_BASELINE = 'scripts/inline_suppression_baseline.json'
_DIGEST = 'scripts/legibility/digest.py'
_MAIN = 'main'


@pytest.fixture
def repo() -> Iterator[Path]:
    with scratch_review_repo('df-review-merge-window-') as root:
        yield root


def _land_two_tasks(repo: Path) -> tuple[str, str, str]:
    """Land tasks 7390 and 7441; return (main before them, first merge, second merge)."""
    before = git_out(repo, 'rev-parse', 'HEAD')
    first = land_task_merge(repo, '7390', {_BASELINE: '{}\n'})
    second = land_task_merge(repo, '7441', {_DIGEST: 'x = 1\n'})
    return before, first, second


@pytest.mark.asyncio
class TestReadMergeWindow:
    async def test_two_merges_span_main_from_before_the_first_to_head(self, repo: Path) -> None:
        before, first, second = _land_two_tasks(repo)

        window = await read_merge_window(repo, _MAIN, (first, second))

        assert window == MergeWindow(
            base=before,
            tip=git_out(repo, 'rev-parse', 'HEAD'),
            merges=(first, second),
            paths=(_BASELINE, _DIGEST),
        )

    async def test_merges_reported_out_of_landing_order_still_start_before_the_first(
        self, repo: Path,
    ) -> None:
        before, first, second = _land_two_tasks(repo)

        window = await read_merge_window(repo, _MAIN, (second, first))

        assert window is not None
        assert window.base == before
        assert window.paths == (_BASELINE, _DIGEST)
        assert window.merges == (second, first)

    async def test_the_tip_is_main_s_while_the_checkout_stands_elsewhere(self, repo: Path) -> None:
        before, first, second = _land_two_tasks(repo)
        main_tip = git_out(repo, 'rev-parse', _MAIN)
        git_out(repo, 'checkout', '-q', '--detach', before)

        window = await read_merge_window(repo, _MAIN, (first, second))

        assert window is not None
        assert window.tip == main_tip
        assert window.paths == (_BASELINE, _DIGEST)

    async def test_a_merge_not_on_main_is_no_window_and_is_logged(
        self, repo: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        before, first, _ = _land_two_tasks(repo)
        stray = commit_off_main(repo, before, {'docs/stray.md': 's\n'}, 'stray')

        with caplog.at_level(logging.WARNING, logger='orchestrator'):
            window = await read_merge_window(repo, _MAIN, (first, stray))

        assert window is None
        assert _warned_about(caplog, stray)

    async def test_a_direct_commit_after_the_merges_is_part_of_main_s_net_change(
        self, repo: Path,
    ) -> None:
        _, first, second = _land_two_tasks(repo)
        direct = commit_on_main(repo, {'docs/note.md': 'n\n'}, 'direct')

        window = await read_merge_window(repo, _MAIN, (first, second))

        assert window is not None
        assert window.tip == direct
        assert 'docs/note.md' in window.paths

    async def test_no_merges_is_no_window(self, repo: Path) -> None:
        assert await read_merge_window(repo, _MAIN, ()) is None

    async def test_an_unknown_merge_sha_is_no_window_and_is_logged(
        self, repo: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        unknown = '0' * 40

        with caplog.at_level(logging.WARNING, logger='orchestrator'):
            window = await read_merge_window(repo, _MAIN, (unknown,))

        assert window is None
        assert _warned_about(caplog, unknown)

    async def test_a_directory_outside_git_is_no_window(self) -> None:
        with tempfile.TemporaryDirectory(prefix='df-review-not-git-') as plain:
            assert await read_merge_window(Path(plain), _MAIN, ('a' * 40,)) is None


def _warned_about(caplog: pytest.LogCaptureFixture, sha: str) -> bool:
    return any(
        sha in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    )


def _bullets(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith('- ')]


class TestRenderReviewScope:
    def test_no_window_is_a_full_review(self) -> None:
        text = render_review_scope(None)

        assert '## Scope: Full Review' in text
        assert 'Focused' not in text

    def test_a_window_names_its_range_and_each_path(self) -> None:
        base, tip = 'b' * 40, 'c' * 40
        window = MergeWindow(base=base, tip=tip, merges=('d' * 40,), paths=('a.py', 'pkg/b.py'))

        text = render_review_scope(window)

        assert '## Scope: Focused Review' in text
        assert f'git diff {base} {tip}' in text
        assert f'git log --first-parent {base}..{tip}' in text
        assert _bullets(text) == ['- `a.py`', '- `pkg/b.py`']

    def test_a_window_claims_no_merge_count_and_no_checkpoint_boundary(self) -> None:
        window = MergeWindow(base='b' * 40, tip='c' * 40, merges=('d' * 40, 'e' * 40), paths=())

        text = render_review_scope(window)

        assert 'since the last review checkpoint' not in text
        assert '2 task merge' not in text

    def test_a_window_past_the_cap_names_the_first_paths_and_counts_the_rest(self) -> None:
        base, tip = 'b' * 40, 'c' * 40
        paths = tuple(f'pkg/m{i:04}.py' for i in range(SCOPE_NAMED_PATH_CAP + 3))
        window = MergeWindow(base=base, tip=tip, merges=('d' * 40,), paths=paths)

        bullets = _bullets(render_review_scope(window))

        assert bullets[:-1] == [f'- `{path}`' for path in paths[:SCOPE_NAMED_PATH_CAP]]
        assert '3 more' in bullets[-1]
        assert f'git diff --name-only {base} {tip}' in bullets[-1]
        assert window.paths == paths

    def test_a_window_at_the_cap_names_every_path(self) -> None:
        paths = tuple(f'pkg/m{i:04}.py' for i in range(SCOPE_NAMED_PATH_CAP))
        window = MergeWindow(base='b' * 40, tip='c' * 40, merges=('d' * 40,), paths=paths)

        assert _bullets(render_review_scope(window)) == [f'- `{path}`' for path in paths]

    def test_a_window_with_no_differing_path_still_names_its_range(self) -> None:
        base, tip = 'b' * 40, 'c' * 40
        window = MergeWindow(base=base, tip=tip, merges=('d' * 40,), paths=())

        text = render_review_scope(window)

        assert base in text
        assert tip in text
        assert _bullets(text) == []


class TestMergeWindowInvariant:
    @pytest.mark.parametrize(
        ('base', 'tip', 'merges'),
        [
            ('b' * 40, 'c' * 40, ()),
            ('', 'c' * 40, ('d' * 40,)),
            ('b' * 40, '', ('d' * 40,)),
        ],
        ids=['no-merges', 'empty-base', 'empty-tip'],
    )
    def test_a_window_needs_merges_and_both_ends(
        self, base: str, tip: str, merges: tuple[str, ...],
    ) -> None:
        with pytest.raises(ValueError, match='merge window'):
            MergeWindow(base=base, tip=tip, merges=merges, paths=())
