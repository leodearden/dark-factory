"""orchestrator.declared_scope_outcome: a task's declared scope against what its merge landed."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import pytest
from _landed_merge import LandedMerge, land_branch, numbered_lines
from shared.declared_scope import derive_declared_scope

from orchestrator.declared_scope_outcome import DeclaredScopeOutcome, declared_scope_outcome

pytestmark = pytest.mark.medium

_SRC_LINES, _TEST_LINES, _DOC_LINES = 7, 4, 3
_TASK_ID = '8419'
_LOGGER = 'orchestrator.declared_scope_outcome'


@pytest.fixture
def landing(tmp_path: Path) -> LandedMerge:
    return land_branch(tmp_path / 'repo', {
        'pkg/src/pkg/x.py': numbered_lines(_SRC_LINES, 'src'),
        'pkg/tests/test_x.py': numbered_lines(_TEST_LINES, 'test'),
        'docs/x.md': numbered_lines(_DOC_LINES, 'doc'),
    })


def _stamped(files: list[str]) -> dict[str, object]:
    stamp = derive_declared_scope(files, 'description', 'details', basis='submit')
    return {'declared_scope': stamp.model_dump()}


async def _outcome(
    landing: LandedMerge,
    *,
    metadata: Mapping[str, object] | None = None,
    recorded_files: list[str] | None = None,
    repo: Path | None = None,
    merge_sha: str | None = None,
) -> DeclaredScopeOutcome:
    return await declared_scope_outcome(
        task_id=_TASK_ID,
        metadata={} if metadata is None else metadata,
        recorded_files=recorded_files,
        landed=list(landing.files),
        repo=landing.repo if repo is None else repo,
        merge_sha=landing.merge_sha if merge_sha is None else merge_sha,
    )


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == _LOGGER and r.levelno == logging.WARNING]


@pytest.mark.asyncio
class TestDeclaredScope:
    async def test_a_stamp_gives_its_band_and_file_count(self, landing: LandedMerge) -> None:
        outcome = await _outcome(landing, metadata=_stamped(['a.py', 'b.py']))

        assert (outcome.band, outcome.files_at_stamp) == ('narrow', 2)

    async def test_no_stamp_is_unknown_never_undeclared(
        self, landing: LandedMerge, caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)

        outcome = await _outcome(landing, metadata={'files': ['a.py']})

        assert (outcome.band, outcome.files_at_stamp) == (None, None)
        assert _warnings(caplog) == []

    async def test_a_malformed_stamp_is_unknown_and_warns_once_naming_the_task(
        self, landing: LandedMerge, caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)

        outcome = await _outcome(landing, metadata={'declared_scope': {'band': 'huge'}})

        assert (outcome.band, outcome.files_at_stamp) == (None, None)
        warnings = _warnings(caplog)
        assert len(warnings) == 1
        assert _TASK_ID in warnings[0].getMessage()


@pytest.mark.asyncio
class TestFileCounts:
    async def test_an_unread_backend_is_an_unknown_post_plan_count(self, landing: LandedMerge) -> None:
        assert (await _outcome(landing, recorded_files=None)).files_post_plan is None

    async def test_the_post_plan_count_is_the_recorded_files(self, landing: LandedMerge) -> None:
        outcome = await _outcome(landing, recorded_files=['a.py', 'b.py', 'c.py'])

        assert outcome.files_post_plan == 3

    async def test_files_landed_counts_the_merge_diff(self, landing: LandedMerge) -> None:
        assert (await _outcome(landing)).files_landed == len(landing.files)


@pytest.mark.asyncio
class TestLandedLines:
    async def test_every_path_counts_in_total_and_only_test_paths_leave_nontest(
        self, landing: LandedMerge,
    ) -> None:
        outcome = await _outcome(landing)

        assert outcome.lines_total == _SRC_LINES + _TEST_LINES + _DOC_LINES
        assert outcome.lines_nontest == _SRC_LINES + _DOC_LINES

    async def test_an_unknown_merge_sha_is_unknown_lines_with_the_rest_filled(
        self, landing: LandedMerge, caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)

        outcome = await _outcome(
            landing, metadata=_stamped(['a.py']), recorded_files=['a.py'], merge_sha='f' * 40,
        )

        assert (outcome.lines_total, outcome.lines_nontest) == (None, None)
        assert (outcome.band, outcome.files_at_stamp, outcome.files_post_plan) == ('narrow', 1, 1)
        assert outcome.files_landed == len(landing.files)
        assert len(_warnings(caplog)) == 1

    async def test_a_directory_that_is_no_repository_is_unknown_lines(
        self, landing: LandedMerge, tmp_path: Path,
    ) -> None:
        plain = tmp_path / 'plain'
        plain.mkdir()

        outcome = await _outcome(landing, metadata=_stamped(['a.py']), repo=plain)

        assert (outcome.lines_total, outcome.lines_nontest) == (None, None)
        assert (outcome.band, outcome.files_landed) == ('narrow', len(landing.files))

    async def test_a_git_that_cannot_be_spawned_is_unknown_lines(
        self, landing: LandedMerge, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger=_LOGGER)
        bin_dir = tmp_path / 'bin'
        bin_dir.mkdir()
        (bin_dir / 'git').write_text('#!/bin/sh\n')
        monkeypatch.setenv('PATH', str(bin_dir))

        outcome = await _outcome(landing, metadata=_stamped(['a.py']))

        assert (outcome.lines_total, outcome.lines_nontest) == (None, None)
        assert (outcome.band, outcome.files_landed) == ('narrow', len(landing.files))
        assert len(_warnings(caplog)) == 1

    async def test_task_scratch_lines_count_nowhere_as_its_files_do_not_land(
        self, tmp_path: Path,
    ) -> None:
        scratch = land_branch(tmp_path / 'scratch', {
            'pkg/src/pkg/x.py': numbered_lines(_SRC_LINES, 'src'),
            '.task/plan.json': numbered_lines(9, 'plan'),
        })

        outcome = await declared_scope_outcome(
            task_id=_TASK_ID, metadata={}, recorded_files=None, landed=['pkg/src/pkg/x.py'],
            repo=scratch.repo, merge_sha=scratch.merge_sha,
        )

        assert (outcome.lines_total, outcome.lines_nontest) == (_SRC_LINES, _SRC_LINES)


@pytest.mark.asyncio
async def test_event_data_is_exactly_the_six_fields(landing: LandedMerge) -> None:
    outcome = await _outcome(landing, metadata=_stamped(['a.py', 'b.py']), recorded_files=['a.py'])

    assert outcome.event_data() == {
        'band': 'narrow',
        'files_at_stamp': 2,
        'files_post_plan': 1,
        'files_landed': len(landing.files),
        'lines_total': _SRC_LINES + _TEST_LINES + _DOC_LINES,
        'lines_nontest': _SRC_LINES + _DOC_LINES,
    }
