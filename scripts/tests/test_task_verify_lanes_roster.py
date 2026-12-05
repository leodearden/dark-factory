"""The roster side of task-verify lanes: scripts/deploy/task_verify_lanes_roster.py.

Driven as a CLI against a tmp verify-host roster named by ORCH_VERIFY_HOSTS_FILE.
The three lane keys live in the roster's
``hosts.<host>.projects.<project>.host_config.git`` because a host's per-project
YAML is a render of that entry (plans/task-verify-lanes-prd.md C1, C10).
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from cli_subprocess_timeout import cli_timeout_from_env
from orchestrator.config import GitConfig
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "task_verify_lanes_roster.py"
CLI_TIMEOUT = cli_timeout_from_env("TASK_VERIFY_LANES_ROSTER_TEST_TIMEOUT")

LANE_ROOT = "/x/lanes"
LANES_SET = {
    "task_verify_lane_root": LANE_ROOT,
    "task_verify_lanes": 1,
    "task_verify_lane_min_free_gib": 150,
}
SET_ARGS = ("--lane-root", LANE_ROOT, "--lanes", "1", "--min-free-gib", "150")
REFUSED_VALUES = [
    ("--lane-root", LANE_ROOT, "--lanes", "0", "--min-free-gib", "150"),
    ("--lane-root", LANE_ROOT, "--lanes", "1", "--min-free-gib", "-1"),
    ("--lane-root", "relative/lanes", "--lanes", "1", "--min-free-gib", "150"),
]
ROSTER_MODE = 0o640


def roster_text(remote: Path, *, git: str = "{worktree_dir: .worktrees}") -> str:
    return f"""\
hosts:
  box:
    ssh_host: box-alias
    df_checkout_path: {remote}/df
    projects:
      reify:
        git_remote: box
        config_path: {remote}/config/reify.yaml
        host_config: {{project_root: {remote}/reify, git: {git}}}
      other:
        git_remote: box
        config_path: {remote}/config/other.yaml
        host_config: {{project_root: {remote}/other}}
"""


class Scene:
    def __init__(self, tmp_path: Path, text: str | None = None) -> None:
        self.tmp = tmp_path
        self.remote = tmp_path / "remote"
        self.roster = tmp_path / "verify-hosts.yaml"
        self.roster.write_text(text if text is not None else roster_text(self.remote))
        self.roster.chmod(ROSTER_MODE)
        self.original = self.roster.read_bytes()

    def run(self, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            env={**os.environ, "ORCH_VERIFY_HOSTS_FILE": str(self.roster)},
            input=stdin,
            capture_output=True,
            text=True,
            timeout=CLI_TIMEOUT,
            check=False,
        )

    def backups(self) -> list[Path]:
        return sorted(self.tmp.glob(f"{self.roster.name}.bak-*"))

    def document(self) -> dict[str, Any]:
        return yaml.safe_load(self.roster.read_text())

    def reify_git(self) -> dict[str, Any]:
        return self.document()["hosts"]["box"]["projects"]["reify"]["host_config"]["git"]


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    return Scene(tmp_path)


def resolved(scene: Scene, *args: str) -> dict[str, str]:
    proc = scene.run("resolve", *args)
    assert proc.returncode == 0, proc.stderr
    shown = subprocess.run(
        ["bash", "-c", f'{proc.stdout}\nprintf "%s\\n" "$SSH_HOST" "$CONFIG_PATH" '
         '"$PROJECT_ROOT" "$WORKTREE_BASE"'],
        capture_output=True,
        text=True,
        timeout=CLI_TIMEOUT,
        check=True,
        cwd=scene.tmp,
    ).stdout.splitlines()
    names = ("SSH_HOST", "CONFIG_PATH", "PROJECT_ROOT", "WORKTREE_BASE")
    return dict(zip(names, shown, strict=True))


class TestValidate:
    def test_valid_values_pass_without_reading_the_roster(self, scene: Scene) -> None:
        scene.roster.unlink()
        proc = scene.run("validate", *SET_ARGS, "--backup-label", "L")
        assert proc.returncode == 0, proc.stderr

    @pytest.mark.parametrize("args", REFUSED_VALUES)
    def test_refused_values_exit_1(self, scene: Scene, args: tuple[str, ...]) -> None:
        proc = scene.run("validate", *args)
        assert proc.returncode == 1
        assert proc.stderr

    def test_a_backup_label_the_backup_name_cannot_carry_exits_1(self, scene: Scene) -> None:
        proc = scene.run("validate", *SET_ARGS, "--backup-label", "a/b")
        assert proc.returncode == 1
        assert "--backup-label" in proc.stderr

    def test_a_lane_count_that_is_not_an_integer_is_a_usage_error(self, scene: Scene) -> None:
        proc = scene.run(
            "validate", "--lane-root", LANE_ROOT, "--lanes", "one", "--min-free-gib", "1"
        )
        assert proc.returncode == 2


class TestResolve:
    def test_prints_shell_assignments_from_the_roster_entry(self, scene: Scene) -> None:
        assert resolved(scene, "box", "reify") == {
            "SSH_HOST": "box-alias",
            "CONFIG_PATH": f"{scene.remote}/config/reify.yaml",
            "PROJECT_ROOT": f"{scene.remote}/reify",
            "WORKTREE_BASE": f"{scene.remote}/reify/.worktrees",
        }

    def test_an_absent_worktree_dir_takes_the_git_config_default(self, scene: Scene) -> None:
        default = GitConfig.model_fields["worktree_dir"].default
        assert resolved(scene, "box", "other")["WORKTREE_BASE"] == (
            f"{scene.remote}/other/{default}"
        )

    def test_an_absolute_worktree_dir_is_taken_as_is(self, tmp_path: Path) -> None:
        scene = Scene(
            tmp_path, roster_text(tmp_path / "remote", git="{worktree_dir: /srv/trees}")
        )
        assert resolved(scene, "box", "reify")["WORKTREE_BASE"] == "/srv/trees"

    def test_a_value_with_shell_metacharacters_survives_eval(self, tmp_path: Path) -> None:
        text = roster_text(tmp_path / "remote").replace("box-alias", "'box $(touch x)'")
        scene = Scene(tmp_path, text)
        assert resolved(scene, "box", "reify")["SSH_HOST"] == "box $(touch x)"


class TestResolveRefusals:
    @pytest.mark.parametrize(
        ("host", "project", "named"),
        [("nobox", "reify", "nobox"), ("box", "noproject", "noproject")],
    )
    def test_unknown_names_exit_1_naming_them(
        self, scene: Scene, host: str, project: str, named: str
    ) -> None:
        proc = scene.run("resolve", host, project)
        assert proc.returncode == 1
        assert named in proc.stderr
        assert proc.stdout == ""

    def test_a_project_without_config_path_exits_1(self, tmp_path: Path) -> None:
        text = roster_text(tmp_path / "remote").replace(
            f"        config_path: {tmp_path / 'remote'}/config/reify.yaml\n", ""
        )
        scene = Scene(tmp_path, text)
        proc = scene.run("resolve", "box", "reify")
        assert proc.returncode == 1
        assert "config_path" in proc.stderr
        assert "reify" in proc.stderr


class TestSet:
    def test_writes_the_three_keys_after_a_backup(self, scene: Scene) -> None:
        before = scene.document()
        proc = scene.run("set", "box", "reify", *SET_ARGS, "--backup-label", "L")
        assert proc.returncode == 0, proc.stderr
        backup = scene.tmp / f"{scene.roster.name}.bak-L"
        assert backup.read_bytes() == scene.original
        assert stat.S_IMODE(scene.roster.stat().st_mode) == ROSTER_MODE
        before["hosts"]["box"]["projects"]["reify"]["host_config"]["git"].update(LANES_SET)
        assert scene.document() == before
        for key, value in LANES_SET.items():
            assert f"{key}: None -> {value}" in proc.stdout

    def test_the_same_values_again_change_nothing(self, scene: Scene) -> None:
        assert scene.run("set", "box", "reify", *SET_ARGS, "--backup-label", "L").returncode == 0
        written = scene.roster.read_bytes()
        proc = scene.run("set", "box", "reify", *SET_ARGS, "--backup-label", "M")
        assert proc.returncode == 0, proc.stderr
        assert "unchanged" in proc.stdout
        assert scene.roster.read_bytes() == written
        assert [path.name for path in scene.backups()] == [f"{scene.roster.name}.bak-L"]

    def test_check_names_the_differing_keys_and_writes_nothing(self, scene: Scene) -> None:
        proc = scene.run("set", "box", "reify", *SET_ARGS, "--check", "--backup-label", "L")
        assert proc.returncode == 1
        for key in LANES_SET:
            assert key in proc.stdout
        assert scene.roster.read_bytes() == scene.original
        assert scene.backups() == []

    def test_check_passes_when_the_values_match(self, scene: Scene) -> None:
        assert scene.run("set", "box", "reify", *SET_ARGS, "--backup-label", "L").returncode == 0
        written = scene.roster.read_bytes()
        proc = scene.run("set", "box", "reify", *SET_ARGS, "--check", "--backup-label", "M")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert scene.roster.read_bytes() == written
        assert len(scene.backups()) == 1

    def test_check_names_only_the_key_that_differs(self, scene: Scene) -> None:
        assert scene.run("set", "box", "reify", *SET_ARGS, "--backup-label", "L").returncode == 0
        proc = scene.run(
            "set", "box", "reify", "--lane-root", LANE_ROOT, "--lanes", "2",
            "--min-free-gib", "150", "--check",
        )
        assert proc.returncode == 1
        assert "task_verify_lanes: 1 -> 2" in proc.stdout
        assert "task_verify_lane_root" not in proc.stdout

    @pytest.mark.parametrize("args", REFUSED_VALUES)
    def test_refused_values_write_nothing(self, scene: Scene, args: tuple[str, ...]) -> None:
        proc = scene.run("set", "box", "reify", *args, "--backup-label", "L")
        assert proc.returncode != 0
        assert scene.roster.read_bytes() == scene.original
        assert scene.backups() == []

    def test_an_unknown_project_writes_nothing(self, scene: Scene) -> None:
        proc = scene.run("set", "box", "noproject", *SET_ARGS, "--backup-label", "L")
        assert proc.returncode == 1
        assert "noproject" in proc.stderr
        assert scene.roster.read_bytes() == scene.original
        assert scene.backups() == []

    def test_a_roster_with_comments_is_edited_and_says_they_were_dropped(
        self, tmp_path: Path
    ) -> None:
        scene = Scene(tmp_path, "# hand-written roster\n" + roster_text(tmp_path / "remote"))
        proc = scene.run("set", "box", "reify", *SET_ARGS, "--backup-label", "L")
        assert proc.returncode == 0, proc.stderr
        assert scene.reify_git()["task_verify_lanes"] == 1
        backup = scene.tmp / f"{scene.roster.name}.bak-L"
        assert "comment" in proc.stdout
        assert str(backup) in proc.stdout
        assert backup.read_text().startswith("# hand-written roster\n")


def host_yaml(**git: Any) -> str:
    return yaml.safe_dump({"project_root": "/srv/reify", "git": git})


class TestCheckHostYaml:
    def test_a_host_yaml_carrying_the_three_values_passes(self, scene: Scene) -> None:
        proc = scene.run(
            "check-host-yaml", *SET_ARGS, stdin=host_yaml(worktree_dir=".worktrees", **LANES_SET)
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

    def test_a_missing_key_fails_naming_it(self, scene: Scene) -> None:
        partial = {key: value for key, value in LANES_SET.items() if key != "task_verify_lanes"}
        proc = scene.run("check-host-yaml", *SET_ARGS, stdin=host_yaml(**partial))
        assert proc.returncode == 1
        assert "task_verify_lanes" in proc.stdout

    def test_a_different_value_fails_naming_it(self, scene: Scene) -> None:
        proc = scene.run(
            "check-host-yaml",
            *SET_ARGS,
            stdin=host_yaml(**{**LANES_SET, "task_verify_lane_min_free_gib": 10}),
        )
        assert proc.returncode == 1
        assert "task_verify_lane_min_free_gib" in proc.stdout

    def test_unparseable_yaml_fails(self, scene: Scene) -> None:
        proc = scene.run("check-host-yaml", *SET_ARGS, stdin="git: [unclosed\n")
        assert proc.returncode == 1
