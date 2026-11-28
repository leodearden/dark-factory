"""Tests for script_virtual_clock: the `sleep` shim restart-all-orchestrators.sh
resolves through PATH, advancing a clock file instead of sleeping.

Every test spawns the shim the way the script does, `bash -c` with the shim's
directory first on PATH, and reads the clock only through VirtualClock.
"""
from __future__ import annotations

import os
import re
import subprocess

import pytest
from script_virtual_clock import install_virtual_clock


def _run_in_shell(bin_dir, command):
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    return subprocess.run(
        ["bash", "-c", command], env=env, capture_output=True, text=True, timeout=60,
    )


def test_sleep_advances_the_virtual_clock_by_its_argument(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    clock = install_virtual_clock(bin_dir, tmp_path / "clock-state")
    assert clock.now() == 0

    result = _run_in_shell(bin_dir, "sleep 3; sleep 2")

    assert result.returncode == 0, result.stderr
    assert clock.now() == 5


def test_a_scheduled_replacement_lands_at_the_first_sleep_that_reaches_its_second(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    clock = install_virtual_clock(bin_dir, tmp_path / "clock-state")
    dest = tmp_path / "dest.json"
    dest.write_text("old")
    staged = tmp_path / "staged.json"
    staged.write_text("new")
    clock.replace_at(4, staged, dest)

    early = _run_in_shell(bin_dir, "sleep 3")

    assert early.returncode == 0, early.stderr
    assert dest.read_text() == "old"
    assert staged.exists()

    reaching = _run_in_shell(bin_dir, "sleep 2")

    assert reaching.returncode == 0, reaching.stderr
    assert dest.read_text() == "new"
    assert not staged.exists()


@pytest.mark.parametrize("argument", ["0.5", "abc"])
def test_a_non_whole_seconds_argument_is_refused_and_leaves_the_clock_unmoved(
    tmp_path, argument,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    clock = install_virtual_clock(bin_dir, tmp_path / "clock-state")

    result = _run_in_shell(bin_dir, f"sleep {argument}")

    assert result.returncode != 0
    assert argument in result.stderr
    assert clock.now() == 0


def test_scheduling_a_missing_staged_file_is_refused(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    clock = install_virtual_clock(bin_dir, tmp_path / "clock-state")
    missing = tmp_path / "never-staged.json"

    with pytest.raises(ValueError, match=re.escape(str(missing))):
        clock.replace_at(1, missing, tmp_path / "dest.json")
