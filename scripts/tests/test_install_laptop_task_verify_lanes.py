"""The task-verify lanes installer, scripts/deploy/install_laptop_task_verify_lanes.sh.

Driven end to end on this machine: a fake ssh runs each "remote" command
locally, the roster is a tmp file, the host YAML is installed by the real
``provision_verify_host.sh --sync-config``, and the mount check runs the real
findmnt. A plain directory standing in for the expected mount reproduces an
unmounted disk: findmnt then answers with the mount above it
(plans/task-verify-lanes-prd.md C2, C10).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from cli_subprocess_timeout import cli_timeout_from_env
from fake_verify_host_ssh import write_fake_ssh
from orchestrator.verify_host_roster_file import load_roster
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
INSTALLER = DEPLOY / "install_laptop_task_verify_lanes.sh"
CONTRACT = DEPLOY / "verify_host_contract.py"
CLI_TIMEOUT = cli_timeout_from_env("INSTALL_LAPTOP_TASK_VERIFY_LANES_TEST_TIMEOUT")

MARKER = ".task-verify-lane-root"
LANE_KEYS = {
    "task_verify_lane_root": None,
    "task_verify_lanes": 1,
    "task_verify_lane_min_free_gib": 150,
}


@functools.cache
def _contract() -> Any:
    spec = importlib.util.spec_from_file_location("verify_host_contract", CONTRACT)
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    sys.modules["verify_host_contract"] = module
    spec.loader.exec_module(module)
    return module


def mount_target(path: Path) -> str:
    return subprocess.run(
        ["findmnt", "-n", "-o", "TARGET", "-T", str(path)],
        capture_output=True,
        text=True,
        check=True,
        timeout=CLI_TIMEOUT,
    ).stdout.strip()


class Scene:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.remote = tmp_path / "remote"
        self.project_root = self.remote / "reify"
        self.project_root.mkdir(parents=True)
        self.config = self.remote / "config" / "reify.yaml"
        self.disk = tmp_path / "disk"
        self.disk.mkdir()
        self.lane_root = self.disk / "reify-task-verify"
        self.ssh_log = tmp_path / "ssh.log"
        self.roster = tmp_path / "verify-hosts.yaml"
        self.roster.write_text(f"""\
hosts:
  box:
    ssh_host: box-alias
    df_checkout_path: {self.remote}/df
    projects:
      reify:
        git_remote: box
        config_path: {self.config}
        host_config: {{project_root: {self.project_root}, git: {{worktree_dir: .worktrees}}}}
""")
        self.original_roster = self.roster.read_bytes()
        fake_ssh = str(write_fake_ssh(tmp_path))
        self.env = {
            "HOME": str(tmp_path / "home"),
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "PATH": os.environ["PATH"],
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "SSH": fake_ssh,
            "VERIFY_HOST_SSH": fake_ssh,
            "VERIFY_HOST_PYTHON": sys.executable,
            "VERIFY_HOST_WRAPPER_PATH": str(self.remote / "bin" / "orchestrator"),
            "FAKE_SSH_LOG": str(self.ssh_log),
            "ORCH_VERIFY_HOSTS_FILE": str(self.roster),
            "ROSTER_HOST": "box",
            "ROSTER_PROJECT": "reify",
            "LANE_ROOT": str(self.lane_root),
            "LANE_MOUNT": mount_target(tmp_path),
            "LANE_COUNT": "1",
            "LANE_MIN_FREE_GIB": "150",
            "BACKUP_LABEL": "L1",
        }

    def run(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(INSTALLER), *args],
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=CLI_TIMEOUT,
            check=False,
        )

    @property
    def marker(self) -> Path:
        return self.lane_root / MARKER

    def backups(self) -> list[Path]:
        return sorted(self.tmp.glob(f"{self.roster.name}.bak-*"))

    def snapshot(self) -> dict[str, bytes | None]:
        """Every path under tmp but the ssh log: file bytes, None for a directory."""
        return {
            str(path.relative_to(self.tmp)): None if path.is_dir() else path.read_bytes()
            for path in sorted(self.tmp.rglob("*"))
            if path != self.ssh_log
        }

    def ssh_argvs(self) -> list[str]:
        if not self.ssh_log.exists():
            return []
        return [" ".join(json.loads(line)["argv"]) for line in self.ssh_log.read_text().splitlines()]

    def roster_git(self) -> dict[str, Any]:
        document = yaml.safe_load(self.roster.read_text())
        return document["hosts"]["box"]["projects"]["reify"]["host_config"]["git"]


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    return Scene(tmp_path)


def expected_keys(scene: Scene) -> dict[str, Any]:
    return {**LANE_KEYS, "task_verify_lane_root": str(scene.lane_root)}


class TestApply:
    def test_creates_the_lane_root_sets_the_roster_and_installs_the_render(
        self, scene: Scene
    ) -> None:
        proc = scene.run()
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert scene.lane_root.is_dir()
        assert scene.marker.read_text().strip() == os.path.realpath(scene.project_root)
        assert scene.roster_git() == {"worktree_dir": ".worktrees", **expected_keys(scene)}
        assert (scene.tmp / f"{scene.roster.name}.bak-L1").read_bytes() == scene.original_roster
        host_yaml = yaml.safe_load(scene.config.read_text())
        assert {key: host_yaml["git"][key] for key in LANE_KEYS} == expected_keys(scene)
        host_config = load_roster(scene.roster).host("box").projects["reify"].host_config
        assert scene.config.read_text() == _contract().render_host_config(host_config)
        assert "created" in proc.stdout
        assert "task_verify_lanes: None -> 1" in proc.stdout

    def test_a_second_apply_changes_nothing(self, scene: Scene) -> None:
        assert scene.run().returncode == 0
        before = (scene.roster.read_bytes(), scene.marker.read_bytes(), scene.config.read_bytes())
        proc = scene.run(BACKUP_LABEL="L2")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert [path.name for path in scene.backups()] == [f"{scene.roster.name}.bak-L1"]
        after = (scene.roster.read_bytes(), scene.marker.read_bytes(), scene.config.read_bytes())
        assert after == before
        assert "unchanged" in proc.stdout


class TestCheck:
    def test_check_after_apply_passes_and_changes_nothing(self, scene: Scene) -> None:
        assert scene.run().returncode == 0
        before = scene.snapshot()
        proc = scene.run("--check", BACKUP_LABEL="L2")
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert scene.snapshot() == before

    def test_check_before_apply_fails_and_changes_nothing(self, scene: Scene) -> None:
        before = scene.snapshot()
        proc = scene.run("--check")
        assert proc.returncode != 0
        assert scene.snapshot() == before

    def test_check_fails_when_the_host_yaml_lags_the_roster(self, scene: Scene) -> None:
        assert scene.run().returncode == 0
        scene.config.write_text(yaml.safe_dump({"project_root": str(scene.project_root)}))
        before = scene.snapshot()
        proc = scene.run("--check")
        assert proc.returncode != 0
        assert scene.snapshot() == before


class TestRefusals:
    @pytest.mark.parametrize("args", [(), ("--check",)], ids=["apply", "check"])
    def test_a_lane_root_off_the_expected_mount_is_refused(
        self, scene: Scene, args: tuple[str, ...]
    ) -> None:
        proc = scene.run(*args, LANE_MOUNT=str(scene.disk))
        assert proc.returncode != 0
        assert str(scene.disk) in proc.stderr
        assert "mount" in proc.stderr
        assert list(scene.disk.iterdir()) == []
        assert scene.roster.read_bytes() == scene.original_roster
        assert scene.backups() == []
        assert not scene.config.exists()

    @pytest.mark.parametrize("inside", ["", "lanes"], ids=["equal", "inside"])
    def test_a_lane_root_in_the_worktree_base_is_refused(
        self, scene: Scene, inside: str
    ) -> None:
        worktree_base = scene.project_root / ".worktrees"
        lane_root = worktree_base / inside if inside else worktree_base
        proc = scene.run(LANE_ROOT=str(lane_root))
        assert proc.returncode != 0
        assert str(worktree_base) in proc.stderr
        assert not worktree_base.exists()
        assert scene.roster.read_bytes() == scene.original_roster
        assert not scene.config.exists()

    def test_a_marker_naming_another_checkout_is_never_overwritten(
        self, scene: Scene
    ) -> None:
        scene.lane_root.mkdir()
        scene.marker.write_text("/srv/another-checkout\n")
        proc = scene.run()
        assert proc.returncode != 0
        assert "/srv/another-checkout" in proc.stderr
        assert scene.marker.read_text() == "/srv/another-checkout\n"
        assert scene.roster.read_bytes() == scene.original_roster

    def test_an_unreachable_host_changes_nothing(self, scene: Scene) -> None:
        proc = scene.run(FAKE_SSH_UNREACHABLE="1")
        assert proc.returncode != 0
        assert scene.roster.read_bytes() == scene.original_roster
        assert not scene.lane_root.exists()

    def test_an_unknown_argument_exits_2(self, scene: Scene) -> None:
        proc = scene.run("--teleport")
        assert proc.returncode == 2
        assert scene.ssh_argvs() == []


def test_no_ssh_call_touches_a_unit(scene: Scene) -> None:
    """The tmp path carries the test name, so this name must not say "restart"."""
    assert scene.run().returncode == 0
    assert scene.run("--check").returncode == 0
    argvs = scene.ssh_argvs()
    assert argvs
    assert not [argv for argv in argvs if "systemctl" in argv or "restart" in argv]
