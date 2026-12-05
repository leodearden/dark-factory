"""Tests for the multi-task vLLM eval launcher (scripts/run_vllm_eval.py)."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
import yaml

from orchestrator.evals.results import CellName, ResultStore
from orchestrator.evals.runner import WORKFLOW_CELL_TIMEOUT_MINUTES

pytestmark = pytest.mark.medium

# Stub out runpod_toolkit BEFORE importing the launcher. The real package has
# a transitive paramiko dependency that's not installed in the orchestrator
# test venv, and we never need real RunPod calls in tests anyway — pod
# lifecycle is mocked at the launcher level.
_rpt = types.ModuleType("runpod_toolkit")
_rpt_config = types.ModuleType("runpod_toolkit.config")
_rpt_compute = types.ModuleType("runpod_toolkit.compute")


class _StubRunPodConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _StubRunPodClient:
    def __init__(self, config):
        self.config = config


class _StubPodStatus:
    RUNNING = "RUNNING"


_rpt_config.RunPodConfig = _StubRunPodConfig  # type: ignore[attr-defined]
_rpt_compute.RunPodClient = _StubRunPodClient  # type: ignore[attr-defined]
_rpt_compute.PodStatus = _StubPodStatus  # type: ignore[attr-defined]

sys.modules.setdefault("runpod_toolkit", _rpt)
sys.modules.setdefault("runpod_toolkit.config", _rpt_config)
sys.modules.setdefault("runpod_toolkit.compute", _rpt_compute)

# Make scripts/run_vllm_eval.py importable. The launcher modifies sys.path
# itself at import time to find runpod_toolkit + orchestrator.
_SCRIPTS = Path(__file__).parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import run_vllm_eval as launcher  # type: ignore[import-not-found]  # noqa: E402
from run_vllm_eval import (  # type: ignore[import-not-found]  # noqa: E402
    EvalSummary,
    PodHandle,
    TaskSpecNotFound,
    _build_ssh_tunnel_argv,
    _pick_free_port,
    compute_exit_code,
    find_new_result_file,
    load_task_spec,
    parse_args,
    parse_result_file,
    preflight_baseline,
    print_summary_table,
    resolve_task_ids,
    tear_down_pod,
    wait_for_vllm,
)

from orchestrator.evals.snapshots import eval_worktree_root  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def tmp_repo(tmp_path: Path) -> tuple[Path, str]:
    """Tiny git repo with one commit. Returns (repo_path, commit_sha)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(["init", "-q", "-b", "main"], cwd=repo)
    _git(["config", "user.email", "test@example.com"], cwd=repo)
    _git(["config", "user.name", "Test User"], cwd=repo)
    _git(["config", "commit.gpgsign", "false"], cwd=repo)

    (repo / "README.md").write_text("hello\n")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-q", "-m", "initial"], cwd=repo)
    sha = _git(["rev-parse", "HEAD"], cwd=repo)
    return repo, sha


def _make_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        config="reap-139b-nvfp4-new",
        task=None,
        tasks=None,
        all_tasks=False,
        port=8100,
        datacenter="US-NC-1",
        volume=False,
        image=None,
        gpu_type=None,
        concurrency=5,
        verify_baseline_clean="strict",
        task_timeout_min=None,
        orch_timeout_min=None,
        stop_on_first_failure=False,
        pod_id=None,
        vllm_url=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ---------------------------------------------------------------------------
# resolve_task_ids
# ---------------------------------------------------------------------------


class TestResolveTaskIds:
    def test_single_task_alias(self):
        args = _make_args(task="df_task_12")
        assert resolve_task_ids(args) == ["df_task_12"]

    def test_tasks_csv(self):
        args = _make_args(tasks="df_task_12,df_task_13,df_task_18")
        assert resolve_task_ids(args) == ["df_task_12", "df_task_13", "df_task_18"]

    def test_tasks_csv_strips_whitespace(self):
        args = _make_args(tasks="df_task_12, df_task_13 ,df_task_18")
        assert resolve_task_ids(args) == ["df_task_12", "df_task_13", "df_task_18"]

    def test_all_tasks_globs_dir(self, tmp_path, monkeypatch):
        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        for name in (
            "df_task_12.json",
            "df_task_18.json",
            "reify_task_27.json",
            "not_a_task.json",
        ):
            (fake_tasks / name).write_text("{}")
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        args = _make_args(all_tasks=True)
        result = resolve_task_ids(args)
        # Both df_task_*.json and reify_task_*.json are picked up.
        # Files not matching <project>_task_*.json are excluded.
        assert result == ["df_task_12", "df_task_18", "reify_task_27"]

    def test_no_selection_raises(self):
        args = _make_args()
        with pytest.raises(ValueError, match="No task selection"):
            resolve_task_ids(args)

    def test_parse_args_mutually_exclusive(self):
        with pytest.raises(SystemExit):
            parse_args(
                [
                    "--config",
                    "reap-139b-nvfp4-new",
                    "--task",
                    "df_task_12",
                    "--tasks",
                    "df_task_13",
                ]
            )


# ---------------------------------------------------------------------------
# load_task_spec
# ---------------------------------------------------------------------------


class TestLoadTaskSpec:
    def test_loads_real_spec(self, monkeypatch, tmp_path):
        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_99.json").write_text(
            json.dumps({"id": "df_task_99", "pre_task_commit": "abc"})
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        spec = load_task_spec("df_task_99")
        assert spec["id"] == "df_task_99"
        assert spec["pre_task_commit"] == "abc"

    def test_missing_spec_raises(self, monkeypatch, tmp_path):
        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        with pytest.raises(TaskSpecNotFound):
            load_task_spec("df_task_999")


# ---------------------------------------------------------------------------
# find_new_result_file + parse_result_file
# ---------------------------------------------------------------------------


def _write_result(
    results_dir: Path, task_id: str, config_name: str, run_id: str, **extra
) -> Path:
    payload = {
        "task_id": task_id,
        "config_name": config_name,
        "run_id": run_id,
        "outcome": extra.pop("outcome", "done"),
        "metrics": extra.pop("metrics", {"cost_usd": 1.23, "tests_pass": True}),
    }
    payload.update(extra)
    p = results_dir / CellName(task_id, config_name, run_id).filename
    p.write_text(json.dumps(payload))
    return p


class TestFindNewResultFile:
    def test_returns_newest_after_watermark(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        old = _write_result(results, "df_task_12", "cfg", "old00000")
        watermark = old.stat().st_mtime
        time.sleep(0.05)
        new = _write_result(results, "df_task_12", "cfg", "new00000")

        found = find_new_result_file("df_task_12", "cfg", watermark)
        assert found == new

    def test_ignores_files_at_or_before_watermark(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        only = _write_result(results, "df_task_12", "cfg", "only00000")
        watermark = only.stat().st_mtime + 1.0  # in the future

        assert find_new_result_file("df_task_12", "cfg", watermark) is None

    def test_returns_none_when_no_new_file(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
        assert find_new_result_file("df_task_99", "cfg", 0.0) is None

    def test_isolates_by_task_id(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        _write_result(results, "df_task_13", "cfg", "abcd1234")
        assert find_new_result_file("df_task_12", "cfg", 0.0) is None

    def test_isolates_by_config_name(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        _write_result(results, "df_task_12", "other-cfg", "abcd1234")
        assert find_new_result_file("df_task_12", "cfg", 0.0) is None


class TestFindNewResultFileExclude:
    """exclude_paths fixes the ext4 1s-mtime-granularity collision risk
    that surfaces when multiple concurrent tasks write into the same
    results dir.
    """

    def test_excludes_pre_files_paths(self, tmp_path, monkeypatch):
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        a = _write_result(results, "df_task_12", "cfg", "aaaa0000")
        watermark = a.stat().st_mtime - 1.0  # both files are above the watermark
        time.sleep(0.05)
        b = _write_result(results, "df_task_12", "cfg", "bbbb0000")

        # Without exclude_paths, the newer file (b) wins.
        assert find_new_result_file("df_task_12", "cfg", watermark) == b

        # With a in exclude_paths, b still wins (same answer here, since b is
        # newer). The interesting case is when a happens to have a *later*
        # mtime — exclude_paths must still suppress it.
        import os

        os.utime(a, (a.stat().st_atime, b.stat().st_mtime + 1.0))
        assert (
            find_new_result_file(
                "df_task_12", "cfg", watermark, exclude_paths={a}
            )
            == b
        )

    def test_exclude_paths_default_none(self, tmp_path, monkeypatch):
        """Old 3-positional-arg call sites still work."""
        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        only = _write_result(results, "df_task_12", "cfg", "only00000")
        # No exclude_paths arg at all — must still find the file.
        assert find_new_result_file("df_task_12", "cfg", 0.0) == only

    def test_concurrent_collision_simulation(self, tmp_path, monkeypatch):
        """5 result files, all with the same mtime, each task isolated by
        its own pre_files snapshot."""
        import os

        results = tmp_path / "results"
        results.mkdir()
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        # Write 5 files all with mtime = 1000.0
        files = {}
        for i in range(5):
            tid = f"df_task_1{i}"
            p = _write_result(results, tid, "cfg", f"r{i:08d}")
            os.utime(p, (1000.0, 1000.0))
            files[tid] = p

        # Each "task" sees its own file as pre-existing-empty (i.e. nothing
        # to exclude — it was the writer of its own file). The other 4 files
        # were written before this task's watermark. Each must find ITS own
        # result file even though all 5 share the same mtime.
        for tid, expected in files.items():
            other_files = {p for t, p in files.items() if t != tid}
            found = find_new_result_file(
                tid,
                "cfg",
                999.0,  # below 1000.0 so all candidates pass the mtime gate
                exclude_paths=other_files,
            )
            assert found == expected, f"task {tid} got {found}, expected {expected}"


class TestParseResultFile:
    def test_extracts_outcome_and_cost(self, tmp_path):
        p = tmp_path / "r.json"
        p.write_text(
            json.dumps(
                {
                    "outcome": "done",
                    "metrics": {
                        "cost_usd": 12.34,
                        "tests_pass": True,
                        "lint_clean": True,
                        "typecheck_clean": True,
                    },
                    "run_id": "abcd1234",
                }
            )
        )
        data = parse_result_file(p)
        assert data["outcome"] == "done"
        assert data["metrics"]["cost_usd"] == 12.34
        assert data["run_id"] == "abcd1234"

    def test_handles_missing_metrics_gracefully(self, tmp_path):
        p = tmp_path / "r.json"
        p.write_text(json.dumps({"outcome": "blocked", "run_id": "x"}))
        data = parse_result_file(p)
        assert data["outcome"] == "blocked"
        assert data["metrics"] == {}
        assert data["run_id"] == "x"

    def test_handles_null_metrics(self, tmp_path):
        p = tmp_path / "r.json"
        p.write_text(json.dumps({"outcome": "done", "metrics": None}))
        data = parse_result_file(p)
        assert data["metrics"] == {}


# ---------------------------------------------------------------------------
# Pod lifecycle (mocked)
# ---------------------------------------------------------------------------


class _FakePod:
    def __init__(self, pod_id: str = "pod-fake-1"):
        self.id = pod_id
        self.ssh_host = "1.2.3.4"
        self.ssh_port = 22000


class _FakeClient:
    def __init__(self):
        self.create_calls: list[dict] = []
        self.terminate_calls: list[str] = []

    def create_pod(self, **kwargs):
        self.create_calls.append(kwargs)
        return _FakePod()

    def wait_for_pod(self, **kwargs):
        return _FakePod(pod_id=kwargs.get("pod_id", "pod-fake-1"))

    def terminate_pod(self, pod_id: str) -> bool:
        self.terminate_calls.append(pod_id)
        return True


class _FakeTunnel:
    """Stand-in for the SSH tunnel Popen — supports terminate/wait/kill/poll."""

    def __init__(self):
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.terminated = True

    def poll(self):
        """Return None (process still running) unless terminated."""
        return 0 if self.terminated else None


def _seed_fake_credentials(monkeypatch) -> None:
    """Give a run every credential it asks for, so none is read from a real ``.env`` or home.

    ``PROJECT_ROOT`` is the launcher's own checkout, which holds no ``.env``
    in a worktree or on a verify host, so the RunPod key and a pool OAuth
    token come from the environment. The pod's public key is stubbed
    because ``~/.ssh/id_runpod.pub`` exists only on the operator's machine.
    """
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_fake_key")
    for letter in "ABCDEFGH":
        monkeypatch.setenv(f"CLAUDE_OAUTH_TOKEN_{letter}", f"fake-pool-token-{letter}")
    monkeypatch.setattr(launcher, "read_ssh_pubkey", lambda: "ssh-ed25519 fake-pod-key")


def _patch_pod_infra(monkeypatch, *, vllm_healthy_first=True):
    """Patch credentials, RunPodClient, SSH tunnel and wait_for_vllm so bring_up_pod returns fast.

    Real ``subprocess.Popen`` is preserved for everything other than the SSH
    tunnel command, so preflight_baseline's git calls still work end-to-end.
    """
    _seed_fake_credentials(monkeypatch)
    fake_client = _FakeClient()
    monkeypatch.setattr(launcher, "RunPodClient", lambda config: fake_client)
    monkeypatch.setattr(
        launcher,
        "wait_for_vllm",
        lambda port, expected_model, timeout=900, tunnel_proc=None: True,
    )
    monkeypatch.setattr(launcher, "vllm_healthy", lambda port, timeout=5, base_url=None: vllm_healthy_first)

    real_popen = subprocess.Popen

    def smart_popen(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd and cmd[0] == "ssh" and "-N" in cmd:
            return _FakeTunnel()
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(launcher.subprocess, "Popen", smart_popen)

    # time.sleep noop so the 3s SSH-tunnel-stabilize sleep doesn't slow tests
    monkeypatch.setattr(launcher.time, "sleep", lambda *_: None)

    return fake_client


def _patch_subprocess_run_success(monkeypatch, results_dir: Path) -> dict[str, Any]:
    """Patch subprocess.run so 'orchestrator eval' calls write a fake result file.

    Returns a dict holding the last eval command (``cmd``) and the subprocess
    timeout it ran under (``timeout``).
    """
    recorded: dict[str, Any] = {}
    real_run = subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if (
            isinstance(cmd, list)
            and len(cmd) >= 4
            and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
        ):
            # Extract --task and --config-name from the command list
            task_arg = cmd[cmd.index("--task") + 1]
            config_name = cmd[cmd.index("--config-name") + 1]
            task_id = Path(task_arg).stem
            results_dir.mkdir(parents=True, exist_ok=True)
            run_id = f"r{int(time.time() * 1000) % 100000000:08d}"
            _write_result(results_dir, task_id, config_name, run_id)
            recorded.update(cmd=cmd, timeout=kwargs.get("timeout"))
            return SimpleNamespace(returncode=0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    return recorded


class TestPodLifecycle:
    @pytest.mark.parametrize("concurrency", [1, 3])
    def test_multi_task_terminates_pod_once(
        self, monkeypatch, tmp_path, concurrency
    ):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", tmp_path / "logs")

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        for tid in ("df_task_12", "df_task_13", "df_task_18"):
            (fake_tasks / f"{tid}.json").write_text(
                json.dumps(
                    {
                        "id": tid,
                        "pre_task_commit": "deadbeef",
                        "verify_commands": {"lint": "true", "typecheck": "true"},
                    }
                )
            )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)
        _patch_subprocess_run_success(monkeypatch, results)

        # Skip preflight (no real lint/typecheck environment).
        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                "df_task_12,df_task_13,df_task_18",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                str(concurrency),
            ]
        )

        assert rc == 0
        assert len(fake_client.create_calls) == 1
        assert fake_client.terminate_calls == ["pod-fake-1"]

    def test_pod_terminated_when_middle_task_crashes(self, monkeypatch, tmp_path):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        for tid in ("df_task_12", "df_task_13", "df_task_18"):
            (fake_tasks / f"{tid}.json").write_text(
                json.dumps({"id": tid, "pre_task_commit": "deadbeef"})
            )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)

        crash_count = {"n": 0}

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                task_arg = cmd[cmd.index("--task") + 1]
                config_name = cmd[cmd.index("--config-name") + 1]
                task_id = Path(task_arg).stem
                if task_id == "df_task_13":
                    crash_count["n"] += 1
                    raise RuntimeError("simulated subprocess crash")
                results.mkdir(parents=True, exist_ok=True)
                _write_result(results, task_id, config_name, f"r{crash_count['n']:08d}")
                return SimpleNamespace(returncode=0)
            return subprocess.run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                "df_task_12,df_task_13,df_task_18",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
            ]
        )

        # Exit 1 because one task crashed
        assert rc == 1
        # All 3 tasks attempted (loop kept going past the crash)
        assert crash_count["n"] == 1
        # Pod still terminated exactly once
        assert fake_client.terminate_calls == ["pod-fake-1"]

    def test_pod_terminated_on_keyboard_interrupt(self, monkeypatch, tmp_path):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps({"id": "df_task_12", "pre_task_commit": "deadbeef"})
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                raise KeyboardInterrupt
            return subprocess.run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        with pytest.raises(KeyboardInterrupt):
            launcher.main(
                [
                    "--config",
                    "reap-139b-nvfp4-new",
                    "--task",
                    "df_task_12",
                    "--verify-baseline-clean",
                    "skip",
                    "--concurrency",
                    "1",
                ]
            )

        # finally still terminated the pod
        assert fake_client.terminate_calls == ["pod-fake-1"]

    def test_pod_bringup_failure_short_circuits(self, monkeypatch, tmp_path):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps({"id": "df_task_12", "pre_task_commit": "deadbeef"})
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        # Patch infra so wait_for_vllm fails (simulates vLLM never becoming healthy)
        _seed_fake_credentials(monkeypatch)
        fake_client = _FakeClient()
        monkeypatch.setattr(launcher, "RunPodClient", lambda config: fake_client)
        monkeypatch.setattr(
            launcher,
            "wait_for_vllm",
            lambda port, expected_model, timeout=900, tunnel_proc=None: False,
        )
        fake_tunnel = SimpleNamespace(
            terminate=lambda: None,
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )
        monkeypatch.setattr(
            launcher.subprocess, "Popen", lambda *args, **kwargs: fake_tunnel
        )
        monkeypatch.setattr(launcher.time, "sleep", lambda *_: None)

        # Subprocess.run for eval should NEVER be called.
        eval_called = {"n": 0}

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                eval_called["n"] += 1
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
            ]
        )

        assert rc == 1
        assert eval_called["n"] == 0
        # Pod was created then torn down by bring_up_pod's own except path
        assert fake_client.terminate_calls == ["pod-fake-1"]

    def test_single_task_path_runs_subprocess_once(self, monkeypatch, tmp_path):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps({"id": "df_task_12", "pre_task_commit": "deadbeef"})
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)

        eval_calls = {"n": 0}
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                eval_calls["n"] += 1
                task_arg = cmd[cmd.index("--task") + 1]
                config_name = cmd[cmd.index("--config-name") + 1]
                task_id = Path(task_arg).stem
                results.mkdir(parents=True, exist_ok=True)
                _write_result(results, task_id, config_name, "single001")
                return SimpleNamespace(returncode=0)
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
            ]
        )

        assert rc == 0
        assert eval_calls["n"] == 1
        assert fake_client.terminate_calls == ["pod-fake-1"]


def _flag_value(cmd: list[str], flag: str) -> str | None:
    """The argument following ``flag`` in ``cmd``, or None when ``flag`` is absent."""
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


class TestOuterTimeoutPairing:
    """The launcher's kill deadline outlasts the ceiling the cell runs under,
    so the orchestrator hits its own ceiling first and writes a result file.
    """

    def _run_launcher(
        self, monkeypatch, tmp_path, *, extra_argv: list[str], spec_extra: dict | None = None
    ) -> tuple[int, dict[str, Any]]:
        results, _ = _setup_launcher_fixture(
            monkeypatch, tmp_path, ["df_task_12"], spec_extra=spec_extra
        )
        monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_fake_key")
        recorded = _patch_subprocess_run_success(monkeypatch, results)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
                *extra_argv,
            ]
        )
        return rc, recorded

    @pytest.mark.parametrize(
        ("extra_argv", "spec_extra", "inner_minutes", "forwarded_timeout"),
        [
            ([], None, WORKFLOW_CELL_TIMEOUT_MINUTES, None),
            (["--orch-timeout-min", "360"], None, 360, "360"),
            ([], {"timeout_minutes": 240}, 240, None),
        ],
        ids=["workflow-default", "orch-timeout-flag", "fixture-ceiling"],
    )
    def test_the_default_kill_deadline_outlasts_the_cells_own_ceiling(
        self, monkeypatch, tmp_path, extra_argv, spec_extra, inner_minutes, forwarded_timeout
    ):
        rc, recorded = self._run_launcher(
            monkeypatch, tmp_path, extra_argv=extra_argv, spec_extra=spec_extra
        )

        assert rc == 0
        assert recorded["timeout"] > inner_minutes * 60
        assert _flag_value(recorded["cmd"], "--timeout") == forwarded_timeout

    def test_an_explicit_kill_deadline_past_the_ceiling_is_honoured_quietly(
        self, monkeypatch, tmp_path, capsys
    ):
        rc, recorded = self._run_launcher(
            monkeypatch, tmp_path, extra_argv=["--task-timeout-min", "240"]
        )

        assert rc == 0
        assert recorded["timeout"] == 240 * 60
        assert "--task-timeout-min" not in capsys.readouterr().out

    def test_an_explicit_kill_deadline_within_the_ceiling_is_honoured_with_a_warning(
        self, monkeypatch, tmp_path, capsys
    ):
        rc, recorded = self._run_launcher(
            monkeypatch, tmp_path, extra_argv=["--task-timeout-min", "90"]
        )

        assert rc == 0
        assert recorded["timeout"] == 90 * 60
        [warning] = [
            line for line in capsys.readouterr().out.splitlines() if "--task-timeout-min" in line
        ]
        assert "WARNING" in warning
        assert "90" in warning
        assert f"{WORKFLOW_CELL_TIMEOUT_MINUTES} min" in warning

    def test_the_help_states_the_default_ceiling_and_margin_in_minutes(self, capsys):
        with pytest.raises(SystemExit):
            launcher.parse_args(["--help"])

        help_text = " ".join(capsys.readouterr().out.split())
        assert f"{WORKFLOW_CELL_TIMEOUT_MINUTES} min" in help_text
        assert f"{launcher.OUTER_TIMEOUT_MARGIN_MIN} min" in help_text


# ---------------------------------------------------------------------------
# Per-task log file plumbing
# ---------------------------------------------------------------------------


class TestPerTaskLogFiles:
    """Concurrent mode redirects subprocess output to per-task log files;
    sequential mode keeps streaming live to the launcher TTY.
    """

    def _setup_one_task(self, monkeypatch, tmp_path):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps(
                {
                    "id": "df_task_12",
                    "pre_task_commit": "deadbeef",
                    "verify_commands": {"lint": "true", "typecheck": "true"},
                }
            )
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        log_dir = tmp_path / "eval-logs"
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", log_dir)
        return results, log_dir

    def test_log_file_created_in_concurrent_mode(self, monkeypatch, tmp_path):
        results, log_dir = self._setup_one_task(monkeypatch, tmp_path)

        fake_client = _patch_pod_infra(monkeypatch)

        captured_kwargs: list[dict] = []

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                captured_kwargs.append(kwargs)
                # Write a fake "subprocess wrote to my stdout" line into the log fh.
                fh = kwargs.get("stdout")
                if fh is not None and hasattr(fh, "write"):
                    fh.write("hello from fake subprocess\n")
                    fh.flush()
                task_arg = cmd[cmd.index("--task") + 1]
                config_name = cmd[cmd.index("--config-name") + 1]
                task_id = Path(task_arg).stem
                results.mkdir(parents=True, exist_ok=True)
                _write_result(results, task_id, config_name, "log00001")
                return SimpleNamespace(returncode=0)
            return subprocess.run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "2",
            ]
        )

        assert rc == 0
        assert fake_client.terminate_calls == ["pod-fake-1"]
        # Concurrent path took the redirect branch
        assert captured_kwargs and captured_kwargs[0]["stdout"] is not None
        assert captured_kwargs[0]["stderr"] == subprocess.STDOUT
        # Log file exists and contains the fake subprocess output
        log_files = list(log_dir.glob("eval-*-df_task_12-*.log"))
        assert len(log_files) == 1, f"expected 1 log file, got {log_files}"
        assert "hello from fake subprocess" in log_files[0].read_text()

    def test_log_file_in_sequential_mode(self, monkeypatch, tmp_path):
        results, log_dir = self._setup_one_task(monkeypatch, tmp_path)
        fake_client = _patch_pod_infra(monkeypatch)

        captured_kwargs: list[dict] = []
        real_run = subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                captured_kwargs.append(kwargs)
                task_arg = cmd[cmd.index("--task") + 1]
                config_name = cmd[cmd.index("--config-name") + 1]
                task_id = Path(task_arg).stem
                results.mkdir(parents=True, exist_ok=True)
                _write_result(results, task_id, config_name, "seq00001")
                return SimpleNamespace(returncode=0)
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
            ]
        )
        assert rc == 0
        assert fake_client.terminate_calls == ["pod-fake-1"]
        # Sequential mode (concurrency=1) streams to the terminal — no log redirect
        assert captured_kwargs and captured_kwargs[0].get("stdout") is None

    def test_log_file_path_in_summary(self, monkeypatch, tmp_path):
        results, log_dir = self._setup_one_task(monkeypatch, tmp_path)
        _patch_pod_infra(monkeypatch)

        captured: dict = {}
        real_print = launcher.print_summary_table

        def capture_print(summaries):
            captured["summaries"] = summaries
            return real_print(summaries)

        monkeypatch.setattr(launcher, "print_summary_table", capture_print)
        _patch_subprocess_run_success(monkeypatch, results)

        # Concurrent mode: log_path populated.
        launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "2",
            ]
        )
        assert len(captured["summaries"]) == 1
        assert captured["summaries"][0].log_path is not None
        assert captured["summaries"][0].log_path.parent == log_dir

        # Sequential mode (concurrency=1) streams to terminal — no per-task log file.
        captured.clear()
        launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
            ]
        )
        assert len(captured["summaries"]) == 1
        assert captured["summaries"][0].log_path is None

    def test_log_dir_created_if_missing(self, monkeypatch, tmp_path):
        log_dir = tmp_path / "deeply" / "nested" / "eval-logs"
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", log_dir)
        assert not log_dir.exists()

        path, fh = launcher._open_task_log("df_task_12", "cfg")
        try:
            assert log_dir.exists()
            assert path.parent == log_dir
            assert path.exists()
        finally:
            fh.close()


# ---------------------------------------------------------------------------
# Concurrent fanout (windowed ThreadPoolExecutor)
# ---------------------------------------------------------------------------

# Bind real time.sleep BEFORE _patch_pod_infra monkeypatches launcher.time.sleep,
# so helpers that call _REAL_SLEEP directly (test_concurrent_no_result_collision
# and other concurrency tests below) actually block.
_REAL_SLEEP = time.sleep


def _patch_subprocess_concurrency_probe(
    monkeypatch, results_dir: Path, expected_concurrency: int
) -> dict:
    """Patch launcher.subprocess.run to measure peak in-flight concurrency.

    Uses a threading.Event sentinel instead of a wall-clock budget:
    each fake worker blocks until ``expected_concurrency`` threads have arrived
    simultaneously (success path) or 5 s elapses (failure path).  The state
    dict returned to the caller carries:

    * ``max_in_flight`` — peak observed in-flight count across all waves.
    * ``arrived`` — True iff the target concurrency was reached at least once.
      For the windowed test (e.g. 5 tasks at concurrency=2) this reflects only
      the first wave; subsequent waves pass through the already-latched event.
    * ``timed_out`` — True if any fake_run invocation hit the 5 s barrier
      without the event being set, indicating the executor never scheduled
      ``expected_concurrency`` threads simultaneously.

    Writes the same fake result files expected by result-collection paths in
    main() so that the launcher can finish without errors.
    """
    real_run = subprocess.run

    lock = threading.Lock()
    in_flight = [0]
    state: dict = {"max_in_flight": 0, "arrived": False, "timed_out": False}
    event = threading.Event()

    def fake_run(cmd, *args, **kwargs):
        if (
            isinstance(cmd, list)
            and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
        ):
            with lock:
                in_flight[0] += 1
                if in_flight[0] > state["max_in_flight"]:
                    state["max_in_flight"] = in_flight[0]
                if in_flight[0] >= expected_concurrency:
                    state["arrived"] = True
                    event.set()

            # Block until the target concurrency is observed (or timeout).
            arrived = event.wait(timeout=5.0)
            if not arrived:
                # Sticky flag: executor never scheduled expected_concurrency
                # threads simultaneously before the deadline.
                state["timed_out"] = True

            # Write the fake result AFTER all threads have arrived so the
            # peak counter is captured before any thread exits.
            task_arg = cmd[cmd.index("--task") + 1]
            config_name = cmd[cmd.index("--config-name") + 1]
            task_id = Path(task_arg).stem
            results_dir.mkdir(parents=True, exist_ok=True)
            run_id = uuid4().hex[:8]
            _write_result(results_dir, task_id, config_name, run_id)
            fh = kwargs.get("stdout")
            if fh is not None and hasattr(fh, "write"):
                fh.write(f"fake subprocess for {task_id}\n")
                fh.flush()

            with lock:
                in_flight[0] -= 1

            return SimpleNamespace(returncode=0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    return state


def _release_on_summary(monkeypatch, task_id: str) -> threading.Event:
    """Return an Event set once the main loop has processed ``task_id``'s
    summary — a genuine happens-before, not a timing margin.

    ``launcher.log_one_summary`` is called from the refill-at-top /
    drain-in-body ``while`` loop in the concurrent branch of ``main()``
    (scripts/run_vllm_eval.py), immediately before the --stop-on-first-failure
    drain (``remaining = []``), in the same ``for fut in done`` iteration.
    The submission window can only refill at the top of the NEXT ``while``
    iteration, which cannot run until this iteration — including the drain —
    has finished on the main thread. So a worker thread that blocks on the
    returned Event, and only proceeds once it fires, can never be scheduled
    ahead of the drain, no matter how CPU scheduling delays thread start.

    Do NOT replace this with a sleep: two prior fixes (b94ae82154,
    ca05d20ffa) tuned a duration margin against unbounded thread-start
    latency, and both re-flaked, because completion order here is governed
    by when a thread starts, not how long its body runs.
    """
    event = threading.Event()
    real = launcher.log_one_summary

    def spy(s):
        if s.task_id == task_id:
            event.set()
        return real(s)

    monkeypatch.setattr(launcher, "log_one_summary", spy)
    return event


def _write_n_task_specs(
    fake_tasks: Path, task_ids: list[str], spec_extra: dict | None = None
) -> None:
    fake_tasks.mkdir(parents=True, exist_ok=True)
    for tid in task_ids:
        (fake_tasks / f"{tid}.json").write_text(
            json.dumps(
                {
                    "id": tid,
                    "pre_task_commit": "deadbeef",
                    "verify_commands": {"lint": "true", "typecheck": "true"},
                    **(spec_extra or {}),
                }
            )
        )


def _setup_launcher_fixture(
    monkeypatch, tmp_path: Path, task_ids: list[str], *, spec_extra: dict | None = None
) -> tuple[Path, _FakeClient]:
    """Shared RESULT_STORE / EVAL_LOG_DIR / TASKS_DIR / pod-infra wiring for
    tests that drive launcher.main() over fake task specs, each carrying
    ``spec_extra`` on top of the minimal spec.

    Returns ``(results_dir, fake_client)``.
    """
    results = tmp_path / "results"
    monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
    monkeypatch.setattr(launcher, "EVAL_LOG_DIR", tmp_path / "logs")

    fake_tasks = tmp_path / "tasks"
    _write_n_task_specs(fake_tasks, task_ids, spec_extra)
    monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

    fake_client = _patch_pod_infra(monkeypatch)
    return results, fake_client


def _capture_summaries(monkeypatch) -> dict:
    """Patch launcher.print_summary_table to record the final summaries
    list under ``captured["summaries"]`` while still calling through."""
    captured: dict = {}
    real_print = launcher.print_summary_table

    def capture_print(summaries):
        captured["summaries"] = summaries
        return real_print(summaries)

    monkeypatch.setattr(launcher, "print_summary_table", capture_print)
    return captured


def _patch_subprocess_gated(
    monkeypatch,
    results: Path,
    *,
    fail_task: str,
    gates: dict,
) -> tuple[list, list]:
    """Patch launcher.subprocess.run for the ordering-sensitive drain tests
    below. Returns ``(attempted, gate_timeouts)``.

    Every fake eval invocation appends its task_id to ``attempted``. If
    ``task_id`` has an entry in ``gates`` (a ``{task_id: threading.Event}``
    map, typically built with ``_release_on_summary``), the invocation
    blocks on that Event before completing — this is how the tests below
    pin adverse completion order deterministically instead of sleeping.
    The task matching ``fail_task`` completes as a "blocked" outcome with
    rc=1; every other task completes as a normal "done" outcome with rc=0.

    Gate waits use a 10 s deadlock backstop, but a failed wait is
    deliberately NOT asserted here. This closure runs on a
    ThreadPoolExecutor worker thread, and the production loop wraps
    ``fut.result()`` in ``except Exception``, converting a raised
    AssertionError into an ``EvalSummary.crashed(...)`` instead of letting
    it fail the test — so an assert here would be silently swallowed.
    Instead, a timed-out task_id is appended to the returned
    ``gate_timeouts`` list; callers MUST assert ``gate_timeouts == []`` on
    the main thread, after ``launcher.main(...)`` returns, to actually
    observe a stuck gate.
    """
    attempted: list = []
    gate_timeouts: list = []

    def fake_run(cmd, *args, **kwargs):
        if (
            isinstance(cmd, list)
            and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
        ):
            task_arg = cmd[cmd.index("--task") + 1]
            config_name = cmd[cmd.index("--config-name") + 1]
            task_id = Path(task_arg).stem
            attempted.append(task_id)

            gate = gates.get(task_id)
            if gate is not None and not gate.wait(timeout=10.0):
                gate_timeouts.append(task_id)

            results.mkdir(parents=True, exist_ok=True)
            if task_id == fail_task:
                _write_result(
                    results,
                    task_id,
                    config_name,
                    "fail00001",
                    outcome="blocked",
                    metrics={"cost_usd": 5.0},
                )
                return SimpleNamespace(returncode=1)
            _write_result(results, task_id, config_name, f"r{len(attempted):08d}")
            return SimpleNamespace(returncode=0)
        return subprocess.run(cmd, *args, **kwargs)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    return attempted, gate_timeouts


class TestConcurrentLoop:
    """Windowed-submission ThreadPoolExecutor path in main()."""

    def test_concurrent_runs_three_tasks_in_parallel(self, monkeypatch, tmp_path):
        """3 tasks at concurrency=3: the launcher must schedule all 3 worker
        threads in-flight simultaneously (peak concurrency == 3).

        Verified via a threading.Event sentinel instead of a wall-clock budget;
        deterministic on any CPU load.
        """
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", tmp_path / "logs")

        task_ids = ["df_task_12", "df_task_13", "df_task_18"]
        fake_tasks = tmp_path / "tasks"
        _write_n_task_specs(fake_tasks, task_ids)
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)
        state = _patch_subprocess_concurrency_probe(monkeypatch, results, expected_concurrency=3)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                ",".join(task_ids),
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "3",
            ]
        )

        assert rc == 0
        assert len(fake_client.create_calls) == 1
        assert fake_client.terminate_calls == ["pod-fake-1"]
        # All 3 worker threads must have been in-flight simultaneously.
        assert state["arrived"], "3 threads never arrived simultaneously within 5 s"
        assert state["max_in_flight"] == 3
        # All 3 result files written
        result_files = sorted(p.name for p in results.glob("*.json"))
        assert len(result_files) == 3

    def test_concurrent_with_higher_count_than_concurrency(
        self, monkeypatch, tmp_path
    ):
        """5 tasks at concurrency=2: windowed submission must cap in-flight
        workers at exactly 2 — never 3+ (cap not enforced) and never just 1
        (parallelism not happening).

        Verified via peak in-flight counter instead of a wall-clock window;
        deterministic on any CPU load.

        Note: the threading.Event is latching — it is set once when the first
        wave of 2 threads arrives and stays set for all subsequent waves.  The
        ``arrived`` / ``max_in_flight`` assertions therefore prove the cap on
        wave 1; later waves pass through the already-open event immediately.
        """
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", tmp_path / "logs")

        task_ids = [f"df_task_{i}" for i in (12, 13, 14, 15, 18)]
        fake_tasks = tmp_path / "tasks"
        _write_n_task_specs(fake_tasks, task_ids)
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)
        state = _patch_subprocess_concurrency_probe(monkeypatch, results, expected_concurrency=2)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                ",".join(task_ids),
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "2",
            ]
        )

        assert rc == 0
        assert len(fake_client.create_calls) == 1
        assert len(list(results.glob("*.json"))) == 5
        # Peak must be exactly 2: cap enforced (≤2) and parallelism occurs (≥2).
        assert state["arrived"], "2 threads never arrived simultaneously within 5 s"
        assert state["max_in_flight"] == 2

    def test_concurrent_no_result_collision(self, monkeypatch, tmp_path):
        """4 result files written with the same mtime — each task must
        find ITS own result, not a sibling's."""
        import os

        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", tmp_path / "logs")

        task_ids = ["df_task_12", "df_task_13", "df_task_14", "df_task_15"]
        fake_tasks = tmp_path / "tasks"
        _write_n_task_specs(fake_tasks, task_ids)
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        _patch_pod_infra(monkeypatch)

        # Force every result file to share an identical mtime, so the watermark
        # alone is insufficient and exclude_paths must do the work.
        forced_mtime = 1_700_000_000.0

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                _REAL_SLEEP(0.05)
                task_arg = cmd[cmd.index("--task") + 1]
                config_name = cmd[cmd.index("--config-name") + 1]
                task_id = Path(task_arg).stem
                results.mkdir(parents=True, exist_ok=True)
                p = _write_result(results, task_id, config_name, "collide00")
                os.utime(p, (forced_mtime, forced_mtime))
                return SimpleNamespace(returncode=0)
            return subprocess.run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        captured: dict = {}
        real_print = launcher.print_summary_table

        def capture_print(summaries):
            captured["summaries"] = summaries
            return real_print(summaries)

        monkeypatch.setattr(launcher, "print_summary_table", capture_print)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                ",".join(task_ids),
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "4",
            ]
        )
        assert rc == 0
        # Each summary's result_path must reference its own task_id.
        for s in captured["summaries"]:
            assert s.result_path is not None
            assert s.task_id in s.result_path.name, (
                f"task {s.task_id} got result_path {s.result_path} "
                f"belonging to a different task"
            )

    def test_concurrent_no_stop_flag_attempts_all_tasks_under_adverse_order(
        self, monkeypatch, tmp_path
    ):
        """Discrimination baseline for the --stop-on-first-failure drain
        tests below: the SAME adverse completion order (df_task_10's summary
        is processed by the main loop before df_task_11 even starts its
        body), but WITHOUT --stop-on-first-failure, must attempt all five
        tasks. This is what proves the narrower attempted sets asserted by
        the drain tests actually come from the drain, not from some
        incidental effect of the ordering fixture itself.
        """
        task_ids = ["df_task_10", "df_task_11", "df_task_12", "df_task_13", "df_task_14"]
        results, fake_client = _setup_launcher_fixture(monkeypatch, tmp_path, task_ids)
        captured = _capture_summaries(monkeypatch)

        # Force the adverse order: df_task_11 cannot even start its body
        # until the main loop has processed df_task_10's summary. No sleeps
        # anywhere below — ordering is pinned by the Event, not by duration.
        released = _release_on_summary(monkeypatch, "df_task_10")
        attempted, gate_timeouts = _patch_subprocess_gated(
            monkeypatch,
            results,
            fail_task="df_task_11",
            gates={"df_task_11": released},
        )

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                ",".join(task_ids),
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "2",
            ]
        )

        # A stuck gate raises on a worker thread, where the production
        # loop's `except Exception` around fut.result() would swallow it
        # into a "crashed" summary instead of failing this test outright
        # (see _patch_subprocess_gated's docstring) — so both the gate
        # outcome and the absence of any crashed summary are checked
        # explicitly here, on the main thread.
        assert gate_timeouts == [], f"gate(s) never fired: {gate_timeouts}"
        assert {s.status for s in captured["summaries"]} <= {"done", "blocked"}
        assert rc == 1  # df_task_11 blocked → non-zero exit
        assert fake_client.terminate_calls == ["pod-fake-1"]
        assert set(attempted) == set(task_ids)

    def test_concurrent_stop_on_first_failure_drains_after_sibling_completion(
        self, monkeypatch, tmp_path
    ):
        """Permanent, deterministic reproduction of the 2026-08-06 /
        2026-08-07 field failures, which no test previously covered: a
        non-failing sibling's summary is processed by the main loop before
        the failing task even starts, so the loop refills EXACTLY once
        before it observes the failure and drains.

        Contrast with test_concurrent_no_stop_flag_attempts_all_tasks_under_adverse_order
        above is the point: it shares this test's df_task_10-before-df_task_11
        ordering gate and the rest of the fixture, and differs only in the
        --stop-on-first-failure flag plus the absence of this test's second,
        drain-specific gate (see ``released_11`` below). No bound-style
        assertion (<=3, <=4, "the tail is never attempted") could
        distinguish this outcome from a regression that deleted the drain
        entirely — see the baseline above, which shows the undrained trace
        under the shared ordering gate is the full {10..14}. This test is
        green on arrival: it characterizes already-correct production code
        (main()'s refill-at-top / drain-in-body loop), it does not fix a
        bug.
        """
        task_ids = ["df_task_10", "df_task_11", "df_task_12", "df_task_13", "df_task_14"]
        results, fake_client = _setup_launcher_fixture(monkeypatch, tmp_path, task_ids)
        captured = _capture_summaries(monkeypatch)

        # Two chained gates, not one. df_task_11 waits for df_task_10's
        # summary (forces the one-sibling-first order). That alone is NOT
        # enough to pin the refill count: once df_task_12 is submitted, if
        # ITS completion were left unguarded it could race ahead of
        # df_task_11's failure and trigger a SECOND cascading refill
        # (df_task_13) — this was caught empirically (an earlier version of
        # this test flaked exactly that way under xdist scheduling delay).
        # So df_task_12 (and any further refill) additionally waits for
        # df_task_11's summary before it is allowed to *complete* (it can
        # still be *submitted* earlier — only its completion is gated),
        # which pins the drain to have already run before df_task_12
        # finishes, closing that window.
        released_10 = _release_on_summary(monkeypatch, "df_task_10")
        released_11 = _release_on_summary(monkeypatch, "df_task_11")
        gates = {"df_task_11": released_10}
        gates.update(
            {tid: released_11 for tid in ("df_task_12", "df_task_13", "df_task_14")}
        )
        attempted, gate_timeouts = _patch_subprocess_gated(
            monkeypatch, results, fail_task="df_task_11", gates=gates
        )

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                ",".join(task_ids),
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "2",
                "--stop-on-first-failure",
            ]
        )

        assert gate_timeouts == [], f"gate(s) never fired: {gate_timeouts}"
        assert {s.status for s in captured["summaries"]} <= {"done", "blocked"}
        assert rc == 1
        assert fake_client.terminate_calls == ["pod-fake-1"]
        # One initial wave of 2 (df_task_10, df_task_11) plus exactly one
        # refill (df_task_12) — derived from the loop's refill-at-top /
        # drain-in-body structure (see _release_on_summary's docstring), not
        # fitted to observed output. This is the set a bound-style assertion
        # cannot tell apart from a no-drain regression.
        assert set(attempted) == {"df_task_10", "df_task_11", "df_task_12"}
        summary_ids = {s.task_id for s in captured["summaries"]}
        assert summary_ids == set(attempted)
        blocked = [s for s in captured["summaries"] if s.task_id == "df_task_11"]
        assert blocked and blocked[0].status == "blocked"

    def test_concurrent_stop_on_first_failure_drains(self, monkeypatch, tmp_path):
        """Failing task stops the queue but in-flight tasks finish."""
        task_ids = ["df_task_10", "df_task_11", "df_task_12", "df_task_13", "df_task_14"]
        results, fake_client = _setup_launcher_fixture(monkeypatch, tmp_path, task_ids)
        captured = _capture_summaries(monkeypatch)

        # Load-bearing happens-before (task 3805): see _release_on_summary's
        # docstring for why this is a genuine happens-before rather than a
        # timing margin, and why it must not be replaced with a sleep — two
        # prior fixes (b94ae82154, ca05d20ffa) tried that and both re-flaked.
        released = _release_on_summary(monkeypatch, "df_task_11")
        gates = {tid: released for tid in task_ids if tid != "df_task_11"}
        attempted, gate_timeouts = _patch_subprocess_gated(
            monkeypatch, results, fail_task="df_task_11", gates=gates
        )

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--tasks",
                ",".join(task_ids),
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "2",
                "--stop-on-first-failure",
            ]
        )

        assert gate_timeouts == [], f"gate(s) never fired: {gate_timeouts}"
        assert {s.status for s in captured["summaries"]} <= {"done", "blocked"}
        assert rc == 1  # one task blocked → non-zero exit
        assert fake_client.terminate_calls == ["pod-fake-1"]
        # Still holds: the loop drains `remaining` on the first observed
        # failure while in-flight work finishes naturally, so the attempted
        # set is exactly the initial wave.
        # Falsified (ca05d20ffa): the old wording here claimed df_task_11
        # "always wins the FIRST_COMPLETED race against df_task_10 by a wide
        # margin ... deterministic, with no race window left to tolerate" —
        # disproven in the field on 2026-08-06 and again on 2026-08-07 under
        # ~24-way xdist load. See _release_on_summary's docstring for why a
        # duration margin can't fix this and what replaces it here; see
        # test_concurrent_stop_on_first_failure_drains_after_sibling_completion
        # for the deterministic reproduction of the inverted order this test
        # used to be vulnerable to.
        assert set(attempted) == {"df_task_10", "df_task_11"}
        # Summaries cover whatever was attempted.
        summary_ids = {s.task_id for s in captured["summaries"]}
        assert summary_ids == set(attempted)
        # The blocked task is in the summaries.
        blocked = [s for s in captured["summaries"] if s.task_id == "df_task_11"]
        assert blocked and blocked[0].status == "blocked"

    def test_concurrent_keyboard_interrupt_lets_in_flight_finish(
        self, monkeypatch, tmp_path
    ):
        """When the executor's wait() raises KeyboardInterrupt, the with-block's
        shutdown(wait=True) drains in-flight tasks before re-raising.

        Per plan risk #12, we test the *invariant* (pod terminated, KI
        propagated) by injecting KI through a wait() patch instead of via
        signal injection from another thread.
        """
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))
        monkeypatch.setattr(launcher, "EVAL_LOG_DIR", tmp_path / "logs")

        task_ids = ["df_task_12", "df_task_13", "df_task_18"]
        fake_tasks = tmp_path / "tasks"
        _write_n_task_specs(fake_tasks, task_ids)
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)

        completed_tasks: list[str] = []

        def fake_run(cmd, *args, **kwargs):
            if (
                isinstance(cmd, list)
                and cmd[:4] == ["uv", "run", "orchestrator", "eval"]
            ):
                task_arg = cmd[cmd.index("--task") + 1]
                config_name = cmd[cmd.index("--config-name") + 1]
                task_id = Path(task_arg).stem
                _REAL_SLEEP(0.2)  # let executor.shutdown(wait=True) actually wait
                results.mkdir(parents=True, exist_ok=True)
                _write_result(results, task_id, config_name, "ki000001")
                completed_tasks.append(task_id)
                return SimpleNamespace(returncode=0)
            return subprocess.run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", fake_run)

        # Make the FIRST call to launcher.wait raise KeyboardInterrupt.
        real_wait = launcher.wait
        wait_calls = {"n": 0}

        def interrupt_on_first_wait(*args, **kwargs):
            wait_calls["n"] += 1
            if wait_calls["n"] == 1:
                raise KeyboardInterrupt
            return real_wait(*args, **kwargs)

        monkeypatch.setattr(launcher, "wait", interrupt_on_first_wait)

        with pytest.raises(KeyboardInterrupt):
            launcher.main(
                [
                    "--config",
                    "reap-139b-nvfp4-new",
                    "--tasks",
                    ",".join(task_ids),
                    "--verify-baseline-clean",
                    "skip",
                    "--concurrency",
                    "3",
                ]
            )

        # Pod was still terminated by the outer finally
        assert fake_client.terminate_calls == ["pod-fake-1"]
        # All 3 in-flight tasks completed (executor.shutdown(wait=True) drained)
        assert sorted(completed_tasks) == sorted(task_ids)


# ---------------------------------------------------------------------------
# preflight_baseline (B3)
# ---------------------------------------------------------------------------


class TestPreflightBaseline:
    def test_clean_baseline_passes(self, tmp_repo):
        repo, sha = tmp_repo
        spec = {
            "id": "test_task",
            "pre_task_commit": sha,
            "verify_commands": {"lint": "true", "typecheck": "true"},
        }
        status = preflight_baseline(spec, repo_root=repo)
        assert status.is_clean
        assert status.head_matches
        assert status.lint_clean
        assert status.typecheck_clean

    def test_dirty_lint_fails(self, tmp_repo):
        repo, sha = tmp_repo
        spec = {
            "id": "test_task",
            "pre_task_commit": sha,
            "verify_commands": {"lint": "false", "typecheck": "true"},
        }
        status = preflight_baseline(spec, repo_root=repo)
        assert not status.is_clean
        assert not status.lint_clean
        assert status.typecheck_clean

    def test_dirty_typecheck_fails(self, tmp_repo):
        repo, sha = tmp_repo
        spec = {
            "id": "test_task",
            "pre_task_commit": sha,
            "verify_commands": {"lint": "true", "typecheck": "false"},
        }
        status = preflight_baseline(spec, repo_root=repo)
        assert not status.is_clean
        assert status.lint_clean
        assert not status.typecheck_clean

    def test_missing_verify_commands(self, tmp_repo):
        repo, sha = tmp_repo
        spec = {"id": "test_task", "pre_task_commit": sha}
        status = preflight_baseline(spec, repo_root=repo)
        assert not status.is_clean
        assert "missing verify_commands" in (status.error or "")

    def test_setup_commands_run_before_lint(self, tmp_repo):
        repo, sha = tmp_repo
        # Setup creates a marker file; lint checks for it.
        spec = {
            "id": "test_task",
            "pre_task_commit": sha,
            "setup_commands": ["touch SETUP_MARKER"],
            "verify_commands": {
                "lint": "test -f SETUP_MARKER",
                "typecheck": "true",
            },
        }
        status = preflight_baseline(spec, repo_root=repo)
        assert status.is_clean

    def test_cleans_up_worktree(self, tmp_repo):
        repo, sha = tmp_repo
        spec = {
            "id": "test_task",
            "pre_task_commit": sha,
            "verify_commands": {"lint": "true", "typecheck": "true"},
        }
        preflight_baseline(spec, repo_root=repo)

        # Either the directory was never created or only contains stale dirs
        # that are NOT registered as live worktrees.
        live = subprocess.run(
            ["git", "worktree", "list", "--porcelain"],
            cwd=str(repo),
            capture_output=True,
            text=True,
        ).stdout
        assert "preflight-" not in live

    def test_preflight_worktree_relocated_outside_repo(self, tmp_repo, monkeypatch):
        """Preflight worktree must be created OUTSIDE the repo (Defect B, 2881).

        Spy on the git-worktree-add argv to capture the checkout path while
        letting real git still run, then assert the path lives under
        eval_worktree_root(repo) and NOT under repo — so a nested pytest/
        cargo/clippy run inside it can't walk up into the live repo's
        ancestor config.
        """
        repo, sha = tmp_repo
        spec = {
            "id": "test_task",
            "pre_task_commit": sha,
            "verify_commands": {"lint": "true", "typecheck": "true"},
        }

        real_run = subprocess.run
        captured: dict[str, str] = {}

        def spy(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and "--detach" in cmd:
                captured["path"] = cmd[cmd.index("--detach") + 1]
            return real_run(cmd, *args, **kwargs)

        monkeypatch.setattr(launcher.subprocess, "run", spy)

        status = preflight_baseline(spec, repo_root=repo)
        assert status.is_clean  # real git still ran end-to-end

        assert "path" in captured, "git worktree add --detach never invoked"
        wt = Path(captured["path"])
        assert wt.is_relative_to(eval_worktree_root(repo))
        assert not wt.is_relative_to(repo)

    def test_strict_policy_aborts_before_pod(self, monkeypatch, tmp_path, tmp_repo):
        """Strict mode must refuse without ever creating a pod."""
        repo, sha = tmp_repo

        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps(
                {
                    "id": "df_task_12",
                    "pre_task_commit": sha,
                    "verify_commands": {"lint": "false", "typecheck": "true"},
                }
            )
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)
        monkeypatch.setattr(launcher, "PROJECT_ROOT", repo)
        # main() fail-fasts on missing RUNPOD_API_KEY before preflight runs.
        # PROJECT_ROOT is monkeypatched to a tmp dir without .env, so inject
        # a fake key via env so we exercise the preflight logic, not the
        # credential-loading guard.
        monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_fake_key")

        fake_client = _FakeClient()
        monkeypatch.setattr(launcher, "RunPodClient", lambda config: fake_client)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "strict",
            ]
        )
        assert rc == 2
        assert fake_client.create_calls == []
        assert fake_client.terminate_calls == []

    def test_warn_policy_proceeds(self, monkeypatch, tmp_path, tmp_repo):
        repo, sha = tmp_repo
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps(
                {
                    "id": "df_task_12",
                    "pre_task_commit": sha,
                    "verify_commands": {"lint": "false", "typecheck": "true"},
                }
            )
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)
        monkeypatch.setattr(launcher, "PROJECT_ROOT", repo)
        # See test_strict_policy_aborts_before_pod for why this env var is set.
        monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_fake_key")
        # Unlike the strict case, warn PROCEEDS — so this test runs on past
        # preflight into `build_eval_env`, which rosters
        # `PROJECT_ROOT/config/usage-accounts.yaml` and aborts when that
        # roster resolves no credential (task 4945). PROJECT_ROOT is redirected
        # to a bare tmp repo above, so the roster and its token have to be
        # seeded here; without them the run dies on the account precondition
        # before it can demonstrate anything about the warn policy.
        (repo / "config").mkdir()
        (repo / "config" / "usage-accounts.yaml").write_text(_SHARED_POOL_YAML)
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_B", "SENTINEL-POOL-B")

        fake_client = _patch_pod_infra(monkeypatch)
        _patch_subprocess_run_success(monkeypatch, results)

        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "warn",
                "--concurrency",
                "1",
            ]
        )
        assert rc == 0
        assert len(fake_client.create_calls) == 1
        assert fake_client.terminate_calls == ["pod-fake-1"]

    def test_skip_policy_does_not_run_lint(self, monkeypatch, tmp_path):
        results = tmp_path / "results"
        monkeypatch.setattr(launcher, "RESULT_STORE", ResultStore(results))

        fake_tasks = tmp_path / "tasks"
        fake_tasks.mkdir()
        (fake_tasks / "df_task_12.json").write_text(
            json.dumps(
                {
                    "id": "df_task_12",
                    "pre_task_commit": "this-sha-does-not-exist",
                    "verify_commands": {
                        "lint": "this-command-would-fail",
                        "typecheck": "this-command-would-fail",
                    },
                }
            )
        )
        monkeypatch.setattr(launcher, "TASKS_DIR", fake_tasks)

        fake_client = _patch_pod_infra(monkeypatch)
        _patch_subprocess_run_success(monkeypatch, results)

        # If skip is honored, the bogus pre_task_commit and lint command should
        # never be touched, and the run proceeds normally.
        rc = launcher.main(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--verify-baseline-clean",
                "skip",
                "--concurrency",
                "1",
            ]
        )
        assert rc == 0
        assert len(fake_client.create_calls) == 1


# ---------------------------------------------------------------------------
# Summary + exit
# ---------------------------------------------------------------------------


def _make_summary(status: str, **overrides) -> EvalSummary:
    # dict[str, Any]: the literal below is heterogeneous (str/float/bool/Path),
    # so an inferred `dict[str, str | float | Path]` value type cannot be
    # distributed across EvalSummary's per-field parameter types under
    # `EvalSummary(**defaults)` — pyright reports one reportArgumentType error
    # per field. The annotation is the narrowest fix that keeps `**overrides`
    # ergonomic; EvalSummary itself stays strictly typed.
    defaults: dict[str, Any] = dict(
        task_id="df_task_12",
        config_name="cfg",
        status=status,
        outcome=status,
        cost_usd=10.0,
        duration_s=120.0,
        tests_pass=True,
        lint_clean=True,
        typecheck_clean=True,
        run_id="abcd1234",
        result_path=Path("/tmp/r.json"),
    )
    defaults.update(overrides)
    return EvalSummary(**defaults)


class TestSummaryAndExit:
    def test_exit_zero_when_all_done(self):
        summaries = [
            _make_summary("done", task_id="df_task_12"),
            _make_summary("done", task_id="df_task_13"),
        ]
        assert compute_exit_code(summaries) == 0

    def test_exit_one_when_any_blocked(self):
        summaries = [
            _make_summary("done", task_id="df_task_12"),
            _make_summary("blocked", task_id="df_task_13"),
        ]
        assert compute_exit_code(summaries) == 1

    def test_exit_one_when_any_crashed(self):
        summaries = [
            _make_summary("done", task_id="df_task_12"),
            _make_summary("crashed", task_id="df_task_13", error="boom"),
        ]
        assert compute_exit_code(summaries) == 1

    def test_exit_one_when_empty(self):
        assert compute_exit_code([]) == 1

    def test_summary_table_renders(self, capsys):
        summaries = [
            _make_summary("done", task_id="df_task_12"),
            _make_summary(
                "blocked",
                task_id="df_task_13",
                tests_pass=False,
                lint_clean=False,
            ),
        ]
        print_summary_table(summaries)
        out = capsys.readouterr().out
        assert "df_task_12" in out
        assert "df_task_13" in out
        assert "done" in out
        assert "blocked" in out
        assert "RUN SUMMARY" in out
        # No log_path on either summary → both rows show "(stdout)"
        assert out.count("(stdout)") == 2

    def test_summary_table_shows_log_path(self, capsys):
        summaries = [
            _make_summary(
                "done",
                task_id="df_task_12",
                log_path=Path("/var/tmp/dark-factory-evals/eval-cfg-df_task_12-x.log"),
            ),
            _make_summary("done", task_id="df_task_13"),  # log_path=None → (stdout)
        ]
        print_summary_table(summaries)
        out = capsys.readouterr().out
        assert "/var/tmp/dark-factory-evals/eval-cfg-df_task_12-x.log" in out
        assert "(stdout)" in out


# ---------------------------------------------------------------------------
# tear_down_pod safety
# ---------------------------------------------------------------------------


class TestTearDownPod:
    def test_none_handle_is_safe(self):
        tear_down_pod(None)  # should not raise

    def test_partial_handle_no_pod(self):
        fake_tunnel = SimpleNamespace(
            terminate=lambda: None,
            wait=lambda timeout=None: 0,
            kill=lambda: None,
        )
        handle = PodHandle(
            pod=None,
            # fake_tunnel is a duck-typed SimpleNamespace stand-in exposing only
            # the terminate/wait/kill surface tear_down_pod actually uses; it is
            # deliberately not a real subprocess.Popen, which is what
            # PodHandle.tunnel_proc declares.
            tunnel_proc=fake_tunnel,  # type: ignore[arg-type]
            client=_FakeClient(),
            vllm_url="http://localhost:8100",
            local_port=8100,
            config_name="cfg",
        )
        tear_down_pod(handle)  # should not raise

    def test_partial_handle_no_tunnel(self):
        fake_client = _FakeClient()
        handle = PodHandle(
            pod=_FakePod(),
            tunnel_proc=None,
            client=fake_client,
            vllm_url="http://localhost:8100",
            local_port=8100,
            config_name="cfg",
        )
        tear_down_pod(handle)
        assert fake_client.terminate_calls == ["pod-fake-1"]


# ---------------------------------------------------------------------------
# Port and SSH tunnel — regression tests for the 2026-04-08 vLLM /v1/messages
# 404 bug (ssh -L port collision + no ExitOnForwardFailure).
# See docs/plan-vllm-404-bug-fix.md.
# ---------------------------------------------------------------------------


class TestPortAndTunnel:
    def test_pick_free_port_returns_usable_port(self):
        port = _pick_free_port()
        assert 1024 < port < 65536
        # Verify it's actually free right now.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))

    def test_pick_free_port_returns_distinct_ports_under_contention(self):
        # Hold one port so the OS must pick a different one next call.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held_port = held.getsockname()[1]
            other = _pick_free_port()
        assert other != held_port

    def test_ssh_tunnel_argv_includes_exit_on_forward_failure(self):
        argv = _build_ssh_tunnel_argv(
            local_port=12345,
            ssh_host="1.2.3.4",
            ssh_port=22001,
            ssh_key="/tmp/key",
        )
        # The single critical assertion for the 2026-04-08 404 bug.
        assert "-o" in argv
        assert "ExitOnForwardFailure=yes" in argv
        # Sanity: port is threaded through.
        assert "127.0.0.1:12345:127.0.0.1:8000" in argv
        # Sanity: host + port + key flow through unchanged.
        assert "root@1.2.3.4" in argv
        assert "22001" in argv
        assert "/tmp/key" in argv

    def test_parse_args_default_port_is_none(self):
        # --port not passed → argparse default is None (resolution happens
        # in main() via _pick_free_port).
        args = parse_args(
            ["--config", "reap-139b-nvfp4-new", "--task", "df_task_12"]
        )
        assert args.port is None

    def test_parse_args_explicit_port_honored(self):
        args = parse_args(
            [
                "--config",
                "reap-139b-nvfp4-new",
                "--task",
                "df_task_12",
                "--port",
                "8299",
            ]
        )
        assert args.port == 8299


class TestWaitForVllmModelCheck:
    """Layer 3: /v1/models membership guards against sibling-tunnel bleed."""

    def _fake_urlopen(
        self,
        responses: dict[str, tuple[int, bytes] | Exception],
    ):
        """Return a urllib.request.urlopen stub that dispatches on URL.

        ``responses`` maps URL → either a ``(status, body)`` tuple or an
        Exception instance to raise.
        """

        class _Resp:
            def __init__(self, status: int, body: bytes):
                self.status = status
                self._body = body

            def read(self):
                return self._body

        def _stub(url, timeout=None):
            r = responses[url]
            if isinstance(r, Exception):
                raise r
            status, body = r
            return _Resp(status, body)

        return _stub

    def test_passes_when_model_served(self, monkeypatch):
        import urllib.request

        port = 19999
        expected = "nvidia/MiniMax-M2.5-NVFP4"
        body = json.dumps(
            {"data": [{"id": expected}, {"id": "other/model"}]}
        ).encode()
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            self._fake_urlopen(
                {
                    f"http://127.0.0.1:{port}/health": (200, b"ok"),
                    f"http://127.0.0.1:{port}/v1/models": (200, body),
                }
            ),
        )
        assert wait_for_vllm(port, expected_model=expected, timeout=1)

    def test_fails_when_sibling_serves_different_model(self, monkeypatch):
        import urllib.request

        port = 19999
        expected = "lukealonso/MiniMax-M2.5-REAP-139B-A10B-NVFP4"
        # Sibling tunnel has a different model loaded.
        body = json.dumps(
            {"data": [{"id": "Qwen/Qwen3-Coder-Next-FP8"}]}
        ).encode()
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            self._fake_urlopen(
                {
                    f"http://127.0.0.1:{port}/health": (200, b"ok"),
                    f"http://127.0.0.1:{port}/v1/models": (200, body),
                }
            ),
        )
        # Speed this up: patch time.sleep so the 1-second timeout trips fast.
        monkeypatch.setattr(launcher.time, "sleep", lambda _s: None)
        assert not wait_for_vllm(port, expected_model=expected, timeout=1)


# ---------------------------------------------------------------------------
# Pyright scope parity (task 3931 / esc-3805-1, esc-3805-6)
# ---------------------------------------------------------------------------


class TestPyrightScopeParity:
    """``orchestrator``'s pyright config must resolve repo-root ``scripts/``.

    Task 3931 — the guard for the ROOT-vs-PACKAGE invocation-scope gap that
    produced esc-3805-1 (2026-08-09) and esc-3805-6 (2026-08-12), closed by
    break-glass hotfix 27ac22a6a6.

    THIS module's ``import run_vllm_eval`` (line 57, carrying a
    ``# type: ignore[import-not-found]``) resolves for pyright only when
    repo-root ``scripts/`` is on pyright's search path. The root
    ``pyproject.toml``'s ``[tool.pyright] extraPaths`` lists ``scripts``, so
    ROOT-scoped pyright resolves it and ``EvalSummary``/``PodHandle`` become
    real types; ``orchestrator/pyproject.toml``'s list did NOT, so
    PACKAGE-scoped pyright saw ``Unknown`` and reported nothing.

    MEASURED on this branch at pyright 1.1.408, with the hotfix
    reverse-applied so the defect is present:

      * ``npx pyright orchestrator/tests/test_run_vllm_eval.py`` from the
        worktree ROOT               -> 14 reportArgumentType errors (first at
                                       :1827)
      * ``cd orchestrator && npx pyright tests/test_run_vllm_eval.py``
                                    -> 0 errors

    That 14-vs-0 divergence is the escalation: verify's FILE_SCOPED fallback
    path runs pyright from the worktree ROOT, while pre-commit
    (``hooks/project-checks``) and the fleet chain both run it PACKAGE-scoped,
    so a defect one gate reports the other cannot see. This test pins the
    entry that keeps the two scopes in agreement.

    Asserted by RESOLUTION, not by string equality, so ``../scripts`` and any
    other spelling that lands on the same directory both pass.
    """

    def test_orchestrator_pyright_extrapaths_resolves_repo_root_scripts(self) -> None:
        import tomllib

        repo_root = Path(__file__).parents[2]
        orch_dir = repo_root / "orchestrator"
        pyproject = tomllib.loads(
            (orch_dir / "pyproject.toml").read_text(encoding="utf-8")
        )
        pyright = pyproject.get("tool", {}).get("pyright")
        assert pyright is not None, (
            "orchestrator/pyproject.toml declares no [tool.pyright] table "
            "(task 3931) — the scope-parity invariant cannot be evaluated"
        )
        extra_paths = pyright.get("extraPaths")
        assert extra_paths, (
            "orchestrator/pyproject.toml [tool.pyright] declares no extraPaths "
            "(task 3931) — this invariant would pass vacuously"
        )

        scripts_dir = (repo_root / "scripts").resolve()
        resolved = [(orch_dir / entry).resolve() for entry in extra_paths]
        assert scripts_dir in resolved, (
            "orchestrator/pyproject.toml [tool.pyright] extraPaths "
            f"{list(extra_paths)!r} contains no entry resolving to "
            f"{scripts_dir} (task 3931, esc-3805-1/esc-3805-6). This module's "
            "`import run_vllm_eval` (line 57) then stays UNRESOLVED for "
            "package-scoped pyright, so EvalSummary/PodHandle degrade to "
            "Unknown and every argument-type defect in this 2000-line module "
            "goes unreported — while the ROOT-scoped verify gate, whose config "
            "DOES list scripts/, reports them. MEASURED at 1.1.408 with hotfix "
            "27ac22a6a6 reverse-applied: 14 reportArgumentType errors "
            "root-scoped, 0 package-scoped. Restore the entry rather than "
            "narrowing the root config — removing `scripts` from root would "
            "achieve parity by deleting all type checking of this module "
            f"instead; resolved: {[str(p) for p in resolved]}"
        )


# ---------------------------------------------------------------------------
# build_eval_env: the eval account roster
# ---------------------------------------------------------------------------


_SHARED_POOL_YAML = """\
accounts:
  - name: max-b
    oauth_token_env: CLAUDE_OAUTH_TOKEN_B
  - name: max-g
    oauth_token_env: CLAUDE_OAUTH_TOKEN_G
"""


class TestBuildEvalEnvSharedPool:
    """``build_eval_env`` must roster the SHARED fleet pool, unmodified.

    Task 4945, discharging the follow-up filed from the 2026-08-30 ruling
    (task 4741). Account A is Leo's INTERACTIVE account, not an eval
    reserve: his own sessions exhaust its weekly cap most weeks, so it
    cannot double as a private eval reserve. Evals have no dedicated
    account — they draw on the same pool as the rest of the fleet and
    tolerate cap/429 events via ``invoke_with_cap_retry``'s shared default
    cap-wait patience
    (``shared/src/shared/cli_invoke.py::_DEFAULT_CAP_WAIT_SANITY_SECS``,
    reached from ``orchestrator.evals.runner``) instead.

    The ``USAGE_ACCOUNTS_FILE`` override itself is NOT the defect and is
    deliberately kept (see the plan's design decision): it is the
    established cross-project seam for "which roster does this run use",
    read by ``shared.config_models.UsageCapConfig`` and by reify's own
    orchestrator config. What is retired is APPENDING max-a to the roster
    it points at.
    """

    @staticmethod
    def _fake_project_root(
        monkeypatch,
        tmp_path: Path,
        dotenv: str = "RUNPOD_API_KEY=rpa_test_fake_key\n",
        roster: str = _SHARED_POOL_YAML,
    ) -> Path:
        """A tmp PROJECT_ROOT holding a shared pool config and a ``.env``.

        THE ``PROJECT_ROOT`` MONKEYPATCH IS HERMETICITY, NOT EVIDENCE OF
        DYNAMISM. ``launcher.PROJECT_ROOT`` is a module constant fixed at
        import to the launcher's own checkout; it is redirected here only so
        a test reads a roster and a ``.env`` it owns instead of that
        checkout's. Nothing in this class should be read as a claim that the
        launcher resolves its root per call — it does not.

        A pool credential is seeded by default because ``build_eval_env``
        now ABORTS when the roster resolves none (see
        ``test_a_missing_pool_credential_aborts_the_run``); tests that want
        a different arrangement re-clear and set their own.
        """
        (tmp_path / "config").mkdir()
        (tmp_path / "config" / "usage-accounts.yaml").write_text(roster)
        # Exercise the dotenv branch. It overwrites os.environ values into
        # the returned dict, so the fixture must control its content to keep
        # the token assertions deterministic; the default body deliberately
        # sets no CLAUDE_OAUTH_TOKEN_*, leaving monkeypatch.setenv in charge.
        (tmp_path / ".env").write_text(dotenv)
        monkeypatch.setattr(launcher, "PROJECT_ROOT", tmp_path)
        TestBuildEvalEnvSharedPool._clear_oauth_tokens(monkeypatch)
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_G", "SENTINEL-POOL-G")
        return tmp_path

    @staticmethod
    def _clear_oauth_tokens(monkeypatch) -> None:
        """Drop every ambient ``CLAUDE_OAUTH_TOKEN_*`` so a case is closed."""
        for letter in "ABCDEFGH":
            monkeypatch.delenv(f"CLAUDE_OAUTH_TOKEN_{letter}", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    def test_usage_accounts_file_points_at_the_shared_config(
        self, monkeypatch, tmp_path
    ) -> None:
        root = self._fake_project_root(monkeypatch, tmp_path)

        env = launcher.build_eval_env()

        shared = root / "config" / "usage-accounts.yaml"
        assert env["USAGE_ACCOUNTS_FILE"] == str(shared), (
            "build_eval_env must point USAGE_ACCOUNTS_FILE at the repo's own "
            "shared config/usage-accounts.yaml, not at a generated tempfile "
            f"(got {env['USAGE_ACCOUNTS_FILE']!r}). Task 4945: the temp-file "
            "generator existed only to append account A to the roster, which "
            "the 2026-08-30 ruling retires."
        )

    def test_roster_contains_no_interactive_account(
        self, monkeypatch, tmp_path
    ) -> None:
        self._fake_project_root(monkeypatch, tmp_path)

        env = launcher.build_eval_env()
        rostered = yaml.safe_load(
            Path(env["USAGE_ACCOUNTS_FILE"]).read_text()
        )["accounts"]

        assert [a.get("name") for a in rostered] == ["max-b", "max-g"], (
            "the eval roster must be the shared pool verbatim; got "
            f"{[a.get('name') for a in rostered]!r}"
        )
        assert not any(a.get("name") == "max-a" for a in rostered), (
            "account max-a is reserved for INTERACTIVE use and must never be "
            f"rostered for an eval run (ruling 2026-08-30, task 4741): {rostered!r}"
        )
        assert not any(
            a.get("oauth_token_env") == "CLAUDE_OAUTH_TOKEN_A" for a in rostered
        ), (
            "no eval-rostered account may reference the interactive account's "
            f"token env var CLAUDE_OAUTH_TOKEN_A: {rostered!r}"
        )

    def test_shared_roster_file_is_passed_through_byte_identical(
        self, monkeypatch, tmp_path
    ) -> None:
        root = self._fake_project_root(monkeypatch, tmp_path)

        env = launcher.build_eval_env()

        assert Path(env["USAGE_ACCOUNTS_FILE"]).read_bytes() == (
            root / "config" / "usage-accounts.yaml"
        ).read_bytes(), (
            "the launcher must not rewrite, reorder or append to the shared "
            "roster — pointing at it is the whole mechanism. Order matters: "
            "UsageGate tries accounts in list order during failover."
        )

    def test_seed_oauth_token_does_not_prefer_the_interactive_account(
        self, monkeypatch, tmp_path
    ) -> None:
        """The bootstrap seed must be a POOL credential, never account A.

        ``CLAUDE_CODE_OAUTH_TOKEN`` is only the BOOTSTRAP credential — per
        invocation account selection is UsageGate's job, driven by the
        roster in ``USAGE_ACCOUNTS_FILE``. But seeding it from A still
        spends A on an eval, which is exactly what the 2026-08-30 ruling
        forbids: A is interactive-only.
        """
        self._fake_project_root(monkeypatch, tmp_path)
        self._clear_oauth_tokens(monkeypatch)
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_A", "SENTINEL-INTERACTIVE-A")
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_G", "SENTINEL-POOL-G")

        env = launcher.build_eval_env()

        assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "SENTINEL-POOL-G", (
            "an eval run must bootstrap from a shared-pool credential; got "
            f"{env['CLAUDE_CODE_OAUTH_TOKEN']!r}. Account A is reserved for "
            "INTERACTIVE use only (ruling 2026-08-30, task 4741) — Leo's own "
            "sessions exhaust its weekly cap most weeks, so spending it on an "
            "eval costs him the account it was held back for."
        )

    def test_a_missing_pool_credential_aborts_the_run(
        self, monkeypatch, tmp_path
    ) -> None:
        """With no pool token, ABORT — a print-and-continue is not loud.

        The first version of this test pinned a warning plus an empty seed.
        That is not failing loud: nothing stopped, and ``env[...] = ""``
        additionally clobbered any valid ``CLAUDE_CODE_OAUTH_TOKEN``
        inherited from the ambient environment, so the campaign launched a
        pod and only then failed, at an invocation boundary, with a much
        less legible error. An eval run with no credential cannot succeed;
        continuing only defers and disguises the failure.
        """
        self._fake_project_root(monkeypatch, tmp_path)
        self._clear_oauth_tokens(monkeypatch)
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_A", "SENTINEL-INTERACTIVE-A")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "SENTINEL-AMBIENT-SEED")

        with pytest.raises(SystemExit) as excinfo:
            launcher.build_eval_env()

        message = str(excinfo.value)
        assert "CLAUDE_OAUTH_TOKEN_B" in message and "CLAUDE_OAUTH_TOKEN_G" in message, (
            "the abort must name the pool credentials it tried, or an "
            f"operator cannot tell which one to set: {message!r}"
        )
        assert "SENTINEL-INTERACTIVE-A" not in message, (
            "the interactive account's token must never be adopted OR echoed; "
            f"it is not rostered, so it is not a candidate at all: {message!r}"
        )

    def test_the_seed_is_drawn_from_the_roster_in_failover_order(
        self, monkeypatch, tmp_path
    ) -> None:
        """Any POOL credential will do — take the first the roster names.

        The seed used to be hardcoded to one account, which contradicted
        the stated contract ("it only needs to be a valid pool credential,
        not a specific one") and stranded a whole campaign the day that one
        token was rotated or absent. Deriving it from the roster honours
        the contract, keeps UsageGate's failover order as the tie-break,
        and excludes account A structurally rather than by name.
        """
        self._fake_project_root(monkeypatch, tmp_path)
        self._clear_oauth_tokens(monkeypatch)
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_B", "SENTINEL-POOL-B")
        monkeypatch.setenv("CLAUDE_OAUTH_TOKEN_G", "SENTINEL-POOL-G")

        first = launcher.build_eval_env()["CLAUDE_CODE_OAUTH_TOKEN"]

        assert first == "SENTINEL-POOL-B", (
            "with both rostered credentials present the seed must be the "
            "roster's FIRST entry, matching the order UsageGate fails over "
            f"in: {first!r}"
        )

        # ...and the roster's later entries are real fallbacks, not decoration.
        monkeypatch.delenv("CLAUDE_OAUTH_TOKEN_B")
        fallback = launcher.build_eval_env()["CLAUDE_CODE_OAUTH_TOKEN"]

        assert fallback == "SENTINEL-POOL-G", (
            "with the roster's first credential absent the seed must fall "
            "through to the next rostered one; pinning a single hardcoded "
            f"env var strands the campaign on a rotation: {fallback!r}"
        )

    def test_an_ambient_usage_accounts_file_is_overridden(
        self, monkeypatch, tmp_path
    ) -> None:
        """Setting the var is what stops a stale roster choosing the accounts.

        This is the load-bearing half of "why set it rather than leave it
        unset": ``env`` starts as ``os.environ.copy()`` and the ``.env``
        loader writes into it too, so a shell still pointing at a retired
        campaign's roster — exactly the kind that carried the injected
        account this task removed — would otherwise silently win.
        """
        root = self._fake_project_root(monkeypatch, tmp_path)
        stale = tmp_path / "retired-campaign-accounts.yaml"
        stale.write_text(
            "accounts:\n  - name: max-a\n    oauth_token_env: CLAUDE_OAUTH_TOKEN_A\n"
        )
        monkeypatch.setenv("USAGE_ACCOUNTS_FILE", str(stale))

        env = launcher.build_eval_env()

        assert env["USAGE_ACCOUNTS_FILE"] == str(
            root / "config" / "usage-accounts.yaml"
        ), (
            "an ambient USAGE_ACCOUNTS_FILE must not survive: the launcher "
            "states the roster for the run it is launching, and the ambient "
            f"value here rosters the retired interactive account: {env['USAGE_ACCOUNTS_FILE']!r}"
        )


LAUNCHER_IMPORT_TIMEOUT_SECONDS = 120

_FAKE_TOOLKIT_MODULES = {
    "__init__.py": "",
    "compute.py": "class PodStatus:\n    RUNNING = 'RUNNING'\n\n\nclass RunPodClient:\n    pass\n",
    "config.py": "class RunPodConfig:\n    pass\n",
}

_IMPORT_THEN_READ_THE_PUBLIC_KEY = """\
import run_vllm_eval as launcher
print(launcher.PROJECT_ROOT)
try:
    launcher.read_ssh_pubkey()
except RuntimeError as exc:
    print(exc)
"""


def test_the_launcher_imports_on_a_host_with_nothing_in_the_operators_home(tmp_path: Path) -> None:
    """Importing reads no home file; the pod's public key is read only when asked for."""
    home = tmp_path / "home"
    home.mkdir()
    toolkit = tmp_path / "toolkit"
    (toolkit / "runpod_toolkit").mkdir(parents=True)
    for name, text in _FAKE_TOOLKIT_MODULES.items():
        (toolkit / "runpod_toolkit" / name).write_text(text)
    proc = subprocess.run(
        [sys.executable, "-c", _IMPORT_THEN_READ_THE_PUBLIC_KEY],
        cwd=_SCRIPTS,
        env={"HOME": str(home), "RUNPOD_TOOLKIT_PATH": str(toolkit), "PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=LAUNCHER_IMPORT_TIMEOUT_SECONDS,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    project_root, key_error = proc.stdout.splitlines()
    assert Path(project_root) == Path(__file__).resolve().parents[2]
    assert str(home / ".ssh" / "id_runpod.pub") in key_error


def test_a_launcher_without_its_toolkit_names_the_variable_to_set(tmp_path: Path) -> None:
    """From a checkout with no runpod-toolkit sibling the import says how to point at one."""
    proc = subprocess.run(
        [sys.executable, "-c", "import run_vllm_eval"],
        cwd=_SCRIPTS,
        env={"HOME": str(tmp_path), "RUNPOD_TOOLKIT_PATH": str(tmp_path), "PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=LAUNCHER_IMPORT_TIMEOUT_SECONDS,
        check=False,
    )
    assert proc.returncode != 0
    assert "ModuleNotFoundError" in proc.stderr
    assert "RUNPOD_TOOLKIT_PATH" in proc.stderr
