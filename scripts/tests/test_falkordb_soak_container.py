"""scripts/falkordb_soak_container.py: private FalkorDB containers for the 6.2.1-redis soak (task 12459).

FakeDocker answers the harness's docker and redis-cli commands from a small
model of containers. Each boot answers PING with ``refused_polls`` connection
refusals, then ``loading_polls`` LOADING replies, then PONG; a boot told to
crash leaves ``running`` after ``exit_after_polls`` polls and logs a crash
line. ``docker create`` takes its boots from the plan the fake was built with;
every later start, restart or kill moves the container to its next boot. Like
redis-cli 8.x, an error reply arrives on stdout with exit 0. FakeClock stands
in for time.
"""

import dataclasses
import json
import os
from collections.abc import Sequence
from pathlib import Path

import pytest
from falkordb_aof_gate import CommandResult
from falkordb_soak_container import (
    PRIVATE_NAME_PREFIX,
    NotAPrivateContainer,
    OutcomeKind,
    StartOutcome,
    main,
    require_private_name,
    wait_until_served,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

NAME = "falkordb-soak-12459-v621"
IMAGE = "falkordb/falkordb@sha256:50f95836dbd6b6624f407ffdf1372dfc076bd0c57588a7eb3c610345a431dc0c"
IMAGE_ID = "sha256:7bf6fde3f92b8914558575fad404f8acbb6ce6da5ebec54daf2b15e0334e1bc0"
HOST_PORT = 32771
LOADING = "LOADING Redis is loading the dataset in memory"
REFUSED = "Could not connect to Redis at 127.0.0.1:6379: Connection refused"
CRASH_LINE = "1:M 02 Dec 2026 14:00:00.000 # Redis 8.2.2 crashed by signal: 11, si_code: 1"
MANIFEST_PATH = "/var/lib/falkordb/data/appendonlydir/appendonly.aof.manifest"
MANIFEST = (
    "file appendonly.aof.1.base.rdb seq 1 type b\n"
    "file appendonly.aof.1.incr.aof seq 1 type i startoffset 0\n"
)
REWRITTEN_MANIFEST = (
    "file appendonly.aof.2.base.rdb seq 2 type b\n"
    "file appendonly.aof.2.incr.aof seq 2 type i startoffset 0\n"
)
REDIS_ARGS = "--appendonly yes --appendfsync everysec"
FALKORDB_ARGS = "MAX_QUEUED_QUERIES 25 TIMEOUT 30000 RESULTSET_SIZE 10000"
POLL_SECS = 2


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, secs: float) -> None:
        self.now += secs


@dataclasses.dataclass
class Boot:
    """How one boot of a container behaves; ``manifest`` replaces the AOF manifest when the boot begins."""

    loading_polls: int = 0
    exit_after_polls: int | None = None
    exit_code: int = 139
    oom_killed: bool = False
    refused_polls: int = 1
    manifest: str | None = None


@dataclasses.dataclass
class FakeContainer:
    boots: list[Boot]
    status: str = "running"
    boot_index: int = 0
    exit_code: int = 0
    oom_killed: bool = False
    polls: int = 0
    manifest: str = MANIFEST
    logs: list[str] = dataclasses.field(default_factory=list)

    @property
    def boot(self) -> Boot:
        return self.boots[min(self.boot_index, len(self.boots) - 1)]

    def start(self) -> None:
        self.boot_index += 1
        self.status, self.polls, self.exit_code, self.oom_killed = "running", 0, 0, False
        if self.boot.manifest is not None:
            self.manifest = self.boot.manifest
        self.logs.append("1:M * Ready to accept connections tcp")

    def kill(self) -> None:
        self.status, self.exit_code = "exited", 137


class FakeDocker:
    """``containers`` are already running on their first boot; ``planned`` ones come into being on
    ``docker create`` and run their first boot on ``docker start``."""

    def __init__(self, containers: dict[str, list[Boot]] | None = None,
                 planned: dict[str, list[Boot]] | None = None) -> None:
        self.containers = {name: FakeContainer(list(boots)) for name, boots in (containers or {}).items()}
        self.planned = dict(planned or {})
        self.commands: list[tuple[str, ...]] = []

    def issued(self, *prefix: str) -> list[tuple[str, ...]]:
        return [command for command in self.commands if command[:len(prefix)] == prefix]

    def __call__(self, argv: Sequence[str]) -> CommandResult:
        command = tuple(argv)
        self.commands.append(command)
        verb = command[1]
        if command[:4] == ("docker", "inspect", "--format", "{{json .State}}"):
            return self._inspect_state(command[4])
        if command[:4] == ("docker", "inspect", "--format", "{{.Image}}"):
            return CommandResult(0, IMAGE_ID + "\n", "")
        if verb == "exec":
            return self._exec(command[2], command[3:])
        if verb == "create":
            name = command[command.index("--name") + 1]
            self.containers[name] = FakeContainer(self.planned.pop(name), status="created", boot_index=-1)
            return CommandResult(0, "c0ffee\n", "")
        if verb == "cp":
            return CommandResult(0, "", "")
        if verb == "start":
            if self.containers[command[2]].status != "running":
                self.containers[command[2]].start()
            return CommandResult(0, command[2] + "\n", "")
        if command[:4] == ("docker", "restart", "-t", "10"):
            self.containers[command[4]].start()
            return CommandResult(0, command[4] + "\n", "")
        if verb == "kill":
            return self._kill(command[2])
        if command[:3] == ("docker", "port", NAME) and command[3:] == ("6379/tcp",):
            return CommandResult(0, f"127.0.0.1:{HOST_PORT}\n", "")
        if verb == "logs":
            return CommandResult(0, "\n".join(self.containers[command[2]].logs) + "\n", "")
        if verb == "rm":
            return CommandResult(0, command[-1] + "\n", "")
        raise AssertionError(f"unexpected command {command!r}")

    def _inspect_state(self, name: str) -> CommandResult:
        container = self.containers.get(name)
        if container is None:
            return CommandResult(1, "", f"Error: No such object: {name}")
        state = {"Status": container.status, "ExitCode": container.exit_code, "OOMKilled": container.oom_killed}
        return CommandResult(0, json.dumps(state) + "\n", "")

    def _kill(self, name: str) -> CommandResult:
        container = self.containers[name]
        if container.status != "running":
            return CommandResult(1, "", f"Error response from daemon: cannot kill container: {name}: "
                                        "container is not running")
        container.kill()
        return CommandResult(0, name + "\n", "")

    def _exec(self, name: str, args: tuple[str, ...]) -> CommandResult:
        container = self.containers[name]
        if container.status != "running":
            return CommandResult(1, "", f"Error response from daemon: container {name} is not running")
        if args == ("cat", MANIFEST_PATH):
            return CommandResult(0, container.manifest, "")
        if args == ("redis-cli", "PING"):
            return self._ping(container)
        raise AssertionError(f"unexpected exec {args!r}")

    def _ping(self, container: FakeContainer) -> CommandResult:
        boot = container.boot
        container.polls += 1
        if boot.exit_after_polls is not None and container.polls >= boot.exit_after_polls:
            container.status, container.exit_code, container.oom_killed = "exited", boot.exit_code, boot.oom_killed
            container.logs.append(CRASH_LINE)
            return CommandResult(1, "", "Error: server closed the connection")
        if container.polls <= boot.refused_polls:
            return CommandResult(1, "", REFUSED + "\n")
        if container.polls <= boot.refused_polls + boot.loading_polls:
            return CommandResult(0, LOADING + "\n", "")
        return CommandResult(0, "PONG\n", "")


def _wait(docker: FakeDocker, clock: FakeClock, deadline_secs: float = 120) -> StartOutcome:
    return wait_until_served(docker, NAME, deadline_secs, clock=clock.monotonic, sleep=clock.sleep,
                             poll_secs=POLL_SECS)


def _main(docker: FakeDocker, clock: FakeClock, *argv: str) -> int:
    return main([*argv, "--poll-secs", str(POLL_SECS)], run=docker, clock=clock.monotonic, sleep=clock.sleep)


def _record(path: Path) -> dict:
    return json.loads(path.read_text())


class TestRequirePrivateName:
    def test_accepts_a_soak_name(self) -> None:
        assert require_private_name(NAME) == NAME

    @pytest.mark.parametrize("name", [
        "docker-falkordb-1",
        "docker-falkordb-scratch-1",
        "falkordb-soak",
        PRIVATE_NAME_PREFIX,
        "my-falkordb-soak-12459",
        "/falkordb-soak-12459",
        "",
    ])
    def test_refuses_any_other_name_naming_value_and_prefix(self, name: str) -> None:
        with pytest.raises(NotAPrivateContainer) as raised:
            require_private_name(name)
        message = str(raised.value)
        assert repr(name) in message
        assert PRIVATE_NAME_PREFIX in message


class TestWaitUntilServed:
    def test_served_after_refusals_and_loading_replies(self) -> None:
        clock = FakeClock()
        docker = FakeDocker({NAME: [Boot(loading_polls=3, refused_polls=1)]})

        outcome = _wait(docker, clock)

        assert outcome.kind is OutcomeKind.SERVED
        assert outcome.seconds == 4 * POLL_SECS
        assert outcome.last_reply == "PONG"
        assert outcome.exit_code is None
        assert outcome.oom_killed is None

    def test_served_at_once_takes_no_time(self) -> None:
        clock = FakeClock()
        docker = FakeDocker({NAME: [Boot(refused_polls=0)]})

        outcome = _wait(docker, clock)

        assert (outcome.kind, outcome.seconds) == (OutcomeKind.SERVED, 0)

    def test_exited_carries_exit_code_and_oom_flag(self) -> None:
        clock = FakeClock()
        docker = FakeDocker({NAME: [Boot(loading_polls=10, exit_after_polls=3, exit_code=139)]})

        outcome = _wait(docker, clock)

        assert outcome.kind is OutcomeKind.EXITED
        assert (outcome.exit_code, outcome.oom_killed) == (139, False)
        assert outcome.status == "exited"
        assert outcome.seconds == 3 * POLL_SECS

    def test_exited_by_oom_kill(self) -> None:
        clock = FakeClock()
        docker = FakeDocker({NAME: [
            Boot(loading_polls=10, exit_after_polls=2, exit_code=137, oom_killed=True)]})

        outcome = _wait(docker, clock)

        assert outcome.kind is OutcomeKind.EXITED
        assert (outcome.exit_code, outcome.oom_killed) == (137, True)

    def test_stalled_when_the_deadline_passes_with_the_last_reply(self) -> None:
        clock = FakeClock()
        docker = FakeDocker({NAME: [Boot(loading_polls=1000)]})

        outcome = _wait(docker, clock, deadline_secs=10)

        assert outcome.kind is OutcomeKind.STALLED
        assert outcome.last_reply == LOADING
        assert outcome.seconds >= 10
        assert outcome.exit_code is None

    def test_only_reads_the_container(self) -> None:
        clock = FakeClock()
        docker = FakeDocker({NAME: [Boot(loading_polls=2)]})

        _wait(docker, clock)

        assert {command[:2] for command in docker.commands} == {("docker", "inspect"), ("docker", "exec")}
        assert all(NAME in command for command in docker.commands)

    def test_outcome_is_frozen_with_an_enum_kind(self) -> None:
        clock = FakeClock()
        outcome = _wait(FakeDocker({NAME: [Boot()]}), clock)

        assert isinstance(outcome.kind, OutcomeKind)
        field = "kind"
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(outcome, field, OutcomeKind.STALLED)


def _start_argv(out: Path, *extra: str, name: str = NAME) -> list[str]:
    return ["start", "--name", name, "--image", IMAGE, "--redis-args", REDIS_ARGS,
            "--falkordb-args", FALKORDB_ARGS, "--deadline-secs", "600", "--out", str(out), *extra]


class TestStart:
    def test_refuses_a_non_private_name_before_any_docker_command(self, tmp_path: Path) -> None:
        docker = FakeDocker()

        rc = _main(docker, FakeClock(), *_start_argv(tmp_path / "rec.json", name="docker-falkordb-1"))

        assert rc != 0
        assert docker.commands == []
        assert not (tmp_path / "rec.json").exists()

    def test_creates_copies_starts_and_records_a_served_boot(self, tmp_path: Path) -> None:
        clock = FakeClock()
        docker = FakeDocker(planned={NAME: [Boot(loading_polls=4)]})
        data = tmp_path / "copy"
        out = tmp_path / "rec.json"

        rc = _main(docker, clock, *_start_argv(out, "--data", str(data)))

        assert rc == 0
        assert docker.commands[:3] == [
            ("docker", "create", "--name", NAME, "--restart", "no", "--memory", "16g",
             "-p", "127.0.0.1::6379", "-e", f"REDIS_ARGS={REDIS_ARGS}", "-e", f"FALKORDB_ARGS={FALKORDB_ARGS}",
             IMAGE),
            ("docker", "cp", f"{data}/.", f"{NAME}:/var/lib/falkordb/data/"),
            ("docker", "start", NAME),
        ]
        record = _record(out)
        assert {key: record[key] for key in ("name", "image", "image_id", "host_port")} == {
            "name": NAME, "image": IMAGE, "image_id": IMAGE_ID, "host_port": HOST_PORT}
        assert record["outcome"]["kind"] == "served"
        assert record["seconds"] == record["outcome"]["seconds"] == 5 * POLL_SECS

    def test_without_data_copies_nothing(self, tmp_path: Path) -> None:
        docker = FakeDocker(planned={NAME: [Boot()]})

        rc = _main(docker, FakeClock(), *_start_argv(tmp_path / "rec.json", "--memory", "8g"))

        assert rc == 0
        assert docker.issued("docker", "cp") == []
        assert docker.commands[0][6:8] == ("--memory", "8g")

    def test_a_boot_that_exits_is_recorded_and_fails_the_command(self, tmp_path: Path) -> None:
        docker = FakeDocker(planned={NAME: [Boot(loading_polls=10, exit_after_polls=3)]})
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_start_argv(out))

        assert rc == 1
        record = _record(out)
        assert record["outcome"]["kind"] == "exited"
        assert record["outcome"]["exit_code"] == 139
        assert record["host_port"] is None
        assert docker.issued("docker", "port") == []


def _soak_argv(out: Path, *, restarts: int, mode: str, name: str = NAME) -> list[str]:
    return ["restart-soak", "--name", name, "--restarts", str(restarts), "--stop-mode", mode,
            "--deadline-secs", "120", "--out", str(out)]


class TestRestartSoak:
    def test_refuses_a_non_private_name_before_any_docker_command(self, tmp_path: Path) -> None:
        docker = FakeDocker()

        rc = _main(docker, FakeClock(), *_soak_argv(tmp_path / "rec.json", restarts=3, mode="term",
                                                    name="docker-falkordb-scratch-1"))

        assert rc != 0
        assert docker.commands == []

    def test_term_cycles_restart_and_tally_every_kind(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot(), Boot(loading_polls=2)]})
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_soak_argv(out, restarts=3, mode="term"))

        assert rc == 0
        assert docker.issued("docker", "restart") == [("docker", "restart", "-t", "10", NAME)] * 3
        assert docker.issued("docker", "kill") == []
        record = _record(out)
        assert [cycle["outcome"]["kind"] for cycle in record["cycles"]] == ["served"] * 3
        assert record["tallies"] == {"served": 3, "exited": 0, "stalled": 0}
        assert record["manifest_before"] == record["manifest_after"] == MANIFEST
        assert record["manifest_unchanged"] is True
        assert record["crashed_by_signal_lines"] == 0

    def test_kill_cycles_kill_then_start(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot()]})
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_soak_argv(out, restarts=2, mode="kill"))

        assert rc == 0
        cycle_commands = [c for c in docker.commands if c[1] in ("kill", "start", "restart")]
        assert cycle_commands == [("docker", "kill", NAME), ("docker", "start", NAME)] * 2
        assert _record(out)["tallies"] == {"served": 2, "exited": 0, "stalled": 0}

    def test_a_stalled_cycle_is_killed_before_the_next_restart(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot(), Boot(loading_polls=1000), Boot()]})
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_soak_argv(out, restarts=2, mode="term"))

        assert rc == 1
        cycle_commands = [c for c in docker.commands if c[1] in ("kill", "start", "restart")]
        assert cycle_commands == [
            ("docker", "restart", "-t", "10", NAME),
            ("docker", "kill", NAME),
            ("docker", "restart", "-t", "10", NAME),
        ]
        record = _record(out)
        assert [cycle["outcome"]["kind"] for cycle in record["cycles"]] == ["stalled", "served"]
        assert record["cycles"][0]["outcome"]["last_reply"] == LOADING
        assert record["tallies"] == {"served": 1, "exited": 0, "stalled": 1}

    def test_an_exited_cycle_is_tallied_with_its_crash_log_and_the_soak_goes_on(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot(), Boot(loading_polls=5, exit_after_polls=2), Boot()]})
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_soak_argv(out, restarts=2, mode="kill"))

        assert rc == 1
        cycle_commands = [c for c in docker.commands if c[1] in ("kill", "start", "restart")]
        assert cycle_commands == [
            ("docker", "kill", NAME), ("docker", "start", NAME),
            ("docker", "start", NAME),
        ]
        record = _record(out)
        assert record["tallies"] == {"served": 1, "exited": 1, "stalled": 0}
        assert record["cycles"][0]["outcome"]["exit_code"] == 139
        assert record["crashed_by_signal_lines"] == 1

    def test_a_stalled_boot_that_exits_at_the_deadline_is_not_killed_and_the_soak_goes_on(
            self, tmp_path: Path) -> None:
        deadline_poll = 120 // POLL_SECS + 1
        docker = FakeDocker({NAME: [Boot(), Boot(loading_polls=1000, exit_after_polls=deadline_poll), Boot()]})
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_soak_argv(out, restarts=2, mode="term"))

        assert rc == 1
        assert docker.issued("docker", "kill") == []
        record = _record(out)
        assert [cycle["outcome"]["kind"] for cycle in record["cycles"]] == ["stalled", "served"]
        assert record["aborted"] is None

    def test_a_docker_failure_mid_soak_keeps_the_cycles_already_recorded(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot()]})
        restarts = 0

        def second_restart_fails(argv: Sequence[str]) -> CommandResult:
            nonlocal restarts
            if argv[1] == "restart":
                restarts += 1
                if restarts == 2:
                    return CommandResult(1, "", "Error response from daemon: no space left on device")
            return docker(argv)

        out = tmp_path / "rec.json"
        rc = main([*_soak_argv(out, restarts=3, mode="term"), "--poll-secs", str(POLL_SECS)],
                  run=second_restart_fails, clock=FakeClock().monotonic, sleep=FakeClock().sleep)

        assert rc == 2
        record = _record(out)
        assert [cycle["cycle"] for cycle in record["cycles"]] == [1]
        assert record["tallies"] == {"served": 1, "exited": 0, "stalled": 0}
        assert "no space left on device" in record["aborted"]
        assert record["manifest_after"] == MANIFEST

    def test_crash_lines_logged_before_the_soak_are_not_counted_as_its_own(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot()]})
        docker.containers[NAME].logs.extend([CRASH_LINE, CRASH_LINE])
        out = tmp_path / "rec.json"

        rc = _main(docker, FakeClock(), *_soak_argv(out, restarts=2, mode="kill"))

        assert rc == 0
        record = _record(out)
        assert record["crashed_by_signal_lines"] == 0
        assert record["crashed_by_signal_lines_before_soak"] == 2

    def test_a_manifest_rewritten_during_the_soak_is_reported(self, tmp_path: Path) -> None:
        docker = FakeDocker({NAME: [Boot(), Boot(manifest=REWRITTEN_MANIFEST)]})
        out = tmp_path / "rec.json"

        _main(docker, FakeClock(), *_soak_argv(out, restarts=1, mode="term"))

        record = _record(out)
        assert record["manifest_before"] == MANIFEST
        assert record["manifest_after"] == REWRITTEN_MANIFEST
        assert record["manifest_unchanged"] is False


class TestRemove:
    def test_force_removes_a_private_container(self) -> None:
        docker = FakeDocker({NAME: [Boot()]})

        rc = main(["remove", "--name", NAME], run=docker)

        assert rc == 0
        assert docker.commands == [("docker", "rm", "-f", NAME)]

    @pytest.mark.parametrize("name", ["docker-falkordb-1", "docker-falkordb-scratch-1"])
    def test_refuses_a_non_private_name(self, name: str) -> None:
        docker = FakeDocker()

        rc = main(["remove", "--name", name], run=docker)

        assert rc != 0
        assert docker.commands == []


SOURCE = "docker-falkordb-1"
SOURCE_INFO_DEFAULTS = {
    "loading": "0",
    "aof_enabled": "1",
    "rdb_bgsave_in_progress": "0",
    "aof_rewrite_in_progress": "0",
    "aof_rewrite_scheduled": "0",
    "rdb_saves": "200",
    "aof_rewrites": "7",
    "rdb_last_bgsave_status": "ok",
    "aof_last_bgrewrite_status": "ok",
    "aof_last_write_status": "ok",
}
LIVE_MANIFEST = (
    "file appendonly.aof.6.base.rdb seq 6 type h\n"
    "file appendonly.aof.7.base.rdb seq 7 type b\n"
    "file appendonly.aof.7.incr.aof seq 7 type i startoffset 0\n"
)
LIVE_FILES = {
    "dump.rdb": b"dump-200",
    "appendonlydir/appendonly.aof.6.base.rdb": b"superseded",
    "appendonlydir/appendonly.aof.7.base.rdb": b"base-7-bytes",
    "appendonlydir/appendonly.aof.7.incr.aof": b"incr-7-more-bytes",
    "appendonlydir/appendonly.aof.manifest": LIVE_MANIFEST.encode(),
}
WRITE_COMMANDS = ("BGSAVE", "BGREWRITEAOF", "SAVE", "SET", "FLUSHALL", "SHUTDOWN")


class FakeSource:
    """A running server whose data dir is a host dir; each INFO read answers the next of ``infos``
    (the last one repeating), each a change over SOURCE_INFO_DEFAULTS."""

    def __init__(self, host_dir: Path, *infos: dict[str, str]) -> None:
        self.host_dir = host_dir
        self.infos = list(infos) or [{}]
        self.commands: list[tuple[str, ...]] = []
        self._reads = 0

    def __call__(self, argv: Sequence[str]) -> CommandResult:
        command = tuple(argv)
        self.commands.append(command)
        if command == ("docker", "inspect", SOURCE):
            return CommandResult(0, json.dumps([self._inspect()]), "")
        if command == ("docker", "exec", SOURCE, "redis-cli", "--json", "CONFIG", "GET",
                       "appendonly", "dir", "appenddirname", "appendfilename"):
            config = {"appendonly": "yes", "dir": "/var/lib/falkordb/data",
                      "appenddirname": "appendonlydir", "appendfilename": "appendonly.aof"}
            return CommandResult(0, json.dumps(config) + "\n", "")
        if command == ("docker", "exec", SOURCE, "redis-cli", "INFO", "persistence"):
            info = {**SOURCE_INFO_DEFAULTS, **self.infos[min(self._reads, len(self.infos) - 1)]}
            self._reads += 1
            return CommandResult(0, "# Persistence\r\n" + "".join(f"{k}:{v}\r\n" for k, v in info.items()), "")
        raise AssertionError(f"unexpected command {command!r}")

    def _inspect(self) -> dict:
        return {
            "State": {"Status": "running"},
            "Mounts": [{"Type": "bind", "Source": str(self.host_dir), "Destination": "/var/lib/falkordb/data"}],
            "Config": {"Env": ["REDIS_ARGS=--appendonly yes --appendfsync everysec"]},
        }


@pytest.fixture
def live_dir(tmp_path: Path) -> Path:
    host_dir = tmp_path / "live"
    for index, (relative, data) in enumerate(LIVE_FILES.items()):
        path = host_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        mtime_ns = (1_793_000_000 + index) * 10**9
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return host_dir


def _copy_out(source: FakeSource, dest: Path, out: Path) -> int:
    return main(["copy-out", "--source-container", SOURCE, "--dest", str(dest), "--out", str(out)], run=source)


class TestCopyOut:
    def test_copies_dump_manifest_and_exactly_the_loaded_aof_files_keeping_mtimes(
            self, live_dir: Path, tmp_path: Path) -> None:
        dest = tmp_path / "copy"

        rc = _copy_out(FakeSource(live_dir), dest, tmp_path / "rec.json")

        assert rc == 0
        copied = sorted(str(path.relative_to(dest)) for path in dest.rglob("*") if path.is_file())
        assert copied == [
            "appendonlydir/appendonly.aof.7.base.rdb",
            "appendonlydir/appendonly.aof.7.incr.aof",
            "appendonlydir/appendonly.aof.manifest",
            "dump.rdb",
        ]
        for relative in copied:
            assert (dest / relative).read_bytes() == (live_dir / relative).read_bytes()
            assert (dest / relative).stat().st_mtime_ns == (live_dir / relative).stat().st_mtime_ns

    def test_issues_only_reads(self, live_dir: Path, tmp_path: Path) -> None:
        source = FakeSource(live_dir)

        _copy_out(source, tmp_path / "copy", tmp_path / "rec.json")

        execs = [command[3:] for command in source.commands if command[:2] == ("docker", "exec")]
        assert set(execs) == {
            ("redis-cli", "INFO", "persistence"),
            ("redis-cli", "--json", "CONFIG", "GET", "appendonly", "dir", "appenddirname", "appendfilename"),
        }
        for command in source.commands:
            words = {word.upper() for word in command}
            assert not words & set(WRITE_COMMANDS), command
            assert not any(word.upper().startswith("GRAPH.") for word in command), command
            assert ("CONFIG" not in words) or ("SET" not in words), command

    @pytest.mark.parametrize("infos", [
        ({}, {"aof_rewrites": "8"}),
        ({"aof_rewrite_in_progress": "1"}, {}),
        ({}, {"aof_rewrite_in_progress": "1"}),
        ({"aof_rewrite_scheduled": "1"}, {}),
        ({}, {"aof_rewrite_scheduled": "1"}),
    ])
    def test_refuses_a_rewrite_around_the_copy_leaving_no_manifest(
            self, live_dir: Path, tmp_path: Path, infos: tuple[dict[str, str], ...]) -> None:
        dest = tmp_path / "copy"
        stale = dest / "appendonlydir" / "appendonly.aof.manifest"
        stale.parent.mkdir(parents=True)
        stale.write_text("file appendonly.aof.1.base.rdb seq 1 type b\n")

        rc = _copy_out(FakeSource(live_dir, *infos), dest, tmp_path / "rec.json")

        assert rc != 0
        assert not stale.exists()
        assert not (tmp_path / "rec.json").exists()

    def test_accepts_an_rdb_save_landing_during_the_copy_and_records_both_counters(
            self, live_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "rec.json"

        rc = _copy_out(FakeSource(live_dir, {}, {"rdb_saves": "201"}), tmp_path / "copy", out)

        assert rc == 0
        record = _record(out)
        assert (record["before"]["rdb_saves"], record["after"]["rdb_saves"]) == (200, 201)
        assert (record["before"]["aof_rewrites"], record["after"]["aof_rewrites"]) == (7, 7)

    def test_record_names_source_files_and_sizes(self, live_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "rec.json"
        dest = tmp_path / "copy"

        _copy_out(FakeSource(live_dir), dest, out)

        record = _record(out)
        assert record["source_container"] == SOURCE
        assert record["host_dir"] == str(live_dir)
        assert record["dest"] == str(dest)
        assert record["files"] == {
            "dump.rdb": len(LIVE_FILES["dump.rdb"]),
            "appendonlydir/appendonly.aof.7.base.rdb": len(LIVE_FILES["appendonlydir/appendonly.aof.7.base.rdb"]),
            "appendonlydir/appendonly.aof.7.incr.aof": len(LIVE_FILES["appendonlydir/appendonly.aof.7.incr.aof"]),
            "appendonlydir/appendonly.aof.manifest": len(LIVE_MANIFEST),
        }
        assert record["manifest"] == LIVE_MANIFEST
