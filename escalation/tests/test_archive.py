"""Tests for escalation.archive module."""

from __future__ import annotations

import errno
import json
import logging
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _scan_race_helpers import concurrently_pruned_rmtree
from df_pytest_child_env import workspace_child_env

from escalation import archive

pytestmark = pytest.mark.medium


class TestArchiveDirForDate:
    """archive_dir_for_date() computes the archive subdirectory for a resolved_at timestamp."""

    def test_tz_aware_iso_returns_correct_path(self, tmp_path: Path):
        """Timezone-aware ISO string yields archive/YYYY-MM-DD subpath without creating it."""
        result = archive.archive_dir_for_date(
            tmp_path, '2026-04-23T10:29:11.225972+00:00'
        )
        expected = tmp_path / 'archive' / '2026-04-23'
        assert result == expected
        # Must NOT create the directory
        assert not expected.exists()

    def test_naive_iso_returns_correct_path(self, tmp_path: Path):
        """Naive ISO string (no timezone) also yields the correct YYYY-MM-DD path."""
        result = archive.archive_dir_for_date(tmp_path, '2026-04-23T10:29:11')
        expected = tmp_path / 'archive' / '2026-04-23'
        assert result == expected

    def test_non_utc_tz_bucketed_by_utc_date(self, tmp_path: Path):
        """Non-UTC tz-aware timestamps are normalised to UTC before extracting the date.

        2026-04-24T01:00:00+05:00  ==  2026-04-23T20:00:00 UTC
        Without normalisation the local date (2026-04-24) would be used — wrong bucket.
        """
        result = archive.archive_dir_for_date(tmp_path, '2026-04-24T01:00:00+05:00')
        expected = tmp_path / 'archive' / '2026-04-23'
        assert result == expected


def _make_dummy_esc_file(directory: Path, name: str = 'esc-1-1.json') -> Path:
    """Create a placeholder esc-*.json in *directory* and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps({'id': name.removesuffix('.json'), 'task_id': '1'}))
    return path


class TestPruneArchive:
    """archive.prune_archive() removes dated subdirs older than retention_days."""

    def _now(self) -> datetime:
        return datetime(2026, 4, 23, tzinfo=UTC)

    def _make_archive_subdirs(self, tmp_path: Path, dates: list[str]) -> None:
        """Create archive/<date>/esc-1-1.json for each date string."""
        for date in dates:
            _make_dummy_esc_file(tmp_path / 'archive' / date)

    def test_prunes_subdirs_older_than_retention(self, tmp_path: Path):
        """Subdirs more than retention_days old are removed."""
        self._make_archive_subdirs(
            tmp_path, ['2026-03-01', '2026-03-15', '2026-04-20', '2026-04-23']
        )

        archive.prune_archive(tmp_path, retention_days=30, now=self._now())

        assert not (tmp_path / 'archive' / '2026-03-01').exists()
        assert not (tmp_path / 'archive' / '2026-03-15').exists()
        assert (tmp_path / 'archive' / '2026-04-20').exists()
        assert (tmp_path / 'archive' / '2026-04-23').exists()

    def test_keeps_recent_subdirs(self, tmp_path: Path):
        """Subdirs exactly at the retention boundary are kept (not-strict less-than)."""
        # 2026-04-23 - 30 days = 2026-03-24; boundary subdir should be kept
        self._make_archive_subdirs(tmp_path, ['2026-03-24', '2026-03-23'])

        archive.prune_archive(tmp_path, retention_days=30, now=self._now())

        # Exactly at cutoff (parsed date == cutoff): not strictly less-than → kept
        assert (tmp_path / 'archive' / '2026-03-24').exists()
        # One day before cutoff: strictly older → removed
        assert not (tmp_path / 'archive' / '2026-03-23').exists()

    def test_skips_non_date_entries(self, tmp_path: Path):
        """Non-YYYY-MM-DD entries (files, dirs) are left untouched."""
        archive_dir = tmp_path / 'archive'
        archive_dir.mkdir(parents=True)
        (archive_dir / 'README.md').write_text('notes')
        loose = archive_dir / 'esc-99-1.json'
        loose.write_text('{}')
        weird_dir = archive_dir / 'weird-dir'
        weird_dir.mkdir()

        archive.prune_archive(tmp_path, retention_days=30, now=self._now())

        assert (archive_dir / 'README.md').exists()
        assert loose.exists()
        assert weird_dir.exists()

    def test_returns_pruned_count(self, tmp_path: Path):
        """prune_archive() returns the number of dirs removed."""
        self._make_archive_subdirs(
            tmp_path, ['2026-03-01', '2026-03-15', '2026-04-20']
        )

        count = archive.prune_archive(tmp_path, retention_days=30, now=self._now())

        assert count == 2  # 2026-03-01 and 2026-03-15 removed

    def test_subdir_pruned_concurrently_before_rmtree_is_skipped_not_counted(
        self, tmp_path: Path, caplog
    ):
        """A subdir another prune removed first is skipped, not counted, and logged at DEBUG."""
        self._make_archive_subdirs(
            tmp_path, ['2026-03-01', '2026-03-15', '2026-04-20']
        )
        doomed = tmp_path / 'archive' / '2026-03-01'

        with (
            caplog.at_level(logging.DEBUG, logger='escalation.archive'),
            patch.object(shutil, 'rmtree', concurrently_pruned_rmtree(doomed)),
        ):
            count = archive.prune_archive(tmp_path, retention_days=30, now=self._now())

        assert count == 1, 'only 2026-03-15 was removed by this call'
        assert not doomed.exists()
        assert not (tmp_path / 'archive' / '2026-03-15').exists()
        assert (tmp_path / 'archive' / '2026-04-20').exists()
        archive_records = [r for r in caplog.records if r.name == 'escalation.archive']
        assert any(
            r.levelno == logging.DEBUG and str(doomed) in r.getMessage()
            for r in archive_records
        ), [r.getMessage() for r in archive_records]
        assert not any(
            r.levelno == logging.INFO and str(doomed) in r.getMessage()
            for r in archive_records
        ), [r.getMessage() for r in archive_records]

    def test_enoent_while_subdir_still_present_is_reraised(self, tmp_path: Path):
        """An ENOENT about something other than the subdir itself stays loud."""
        self._make_archive_subdirs(tmp_path, ['2026-03-01'])
        doomed = tmp_path / 'archive' / '2026-03-01'
        original = shutil.rmtree

        def failing(path: Any, *args: Any, **kwargs: Any) -> None:
            if Path(path) == doomed:
                raise FileNotFoundError(
                    errno.ENOENT, 'No such file or directory', str(doomed / 'esc-1-1.json')
                )
            return original(path, *args, **kwargs)

        with (
            patch.object(shutil, 'rmtree', failing),
            pytest.raises(FileNotFoundError),
        ):
            archive.prune_archive(tmp_path, retention_days=30, now=self._now())

        assert doomed.exists()


class TestArchiveCli:
    """python -m escalation.archive CLI entry point (in-process via archive.main())."""

    def test_cli_returns_zero_and_prunes_via_main(self, tmp_path: Path, caplog):
        """archive.main() prunes old archive subdir, returns 0, and logs count."""
        old_dir = tmp_path / 'archive' / '2026-03-01'
        old_dir.mkdir(parents=True)
        (old_dir / 'esc-1-1.json').write_text('{}')

        with caplog.at_level(logging.INFO, logger='escalation.archive'):
            result = archive.main(['--queue-dir', str(tmp_path), '--retention-days', '30'])

        assert result == 0
        assert not old_dir.exists()
        assert any(
            'Pruned 1 archive dir(s) older than 30 days' in r.getMessage() for r in caplog.records
        ), f'Expected pruned-count log; got: {[r.getMessage() for r in caplog.records]}'

    def test_cli_missing_queue_dir_returns_2_and_logs_error(self, tmp_path: Path, caplog):
        """archive.main() returns 2 and logs an error when --queue-dir does not exist."""
        missing = tmp_path / 'no-such-dir'

        with caplog.at_level(logging.ERROR, logger='escalation.archive'):
            result = archive.main(['--queue-dir', str(missing)])

        assert result == 2
        assert any(
            'queue-dir does not exist' in r.getMessage() for r in caplog.records
        ), f'Expected missing-dir error log; got: {[r.getMessage() for r in caplog.records]}'

    def test_main_block_shell_exit_code_is_2_for_missing_queue_dir(self):
        """The __main__ guard propagates main()'s return value via sys.exit().

        Smoke-tests that `sys.exit(main())` in the __main__ block is wired
        correctly — if it were written as just `main()`, the shell exit code
        would be 0 even on error because sys.exit would never be called.
        """
        proc = subprocess.run(
            [sys.executable, '-m', 'escalation.archive', '--queue-dir', '/no/such/path'],
            capture_output=True, text=True, env=workspace_child_env(),
        )
        assert proc.returncode == 2, proc.stderr
