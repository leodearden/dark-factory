"""scripts/falkordb_soak_container.py: private FalkorDB containers for the 6.2.1-redis soak (task 12459).

FakeDocker answers the harness's docker and redis-cli commands from a small
model of private containers. Each boot answers PING with a connection refusal,
then ``loading_polls`` LOADING replies, then PONG; a container told to crash
leaves ``running`` after ``exit_after_polls`` polls. Like redis-cli 8.x, an
error reply arrives on stdout with exit 0. FakeClock stands in for time.
"""

import dataclasses
import json
from collections.abc import Sequence

import pytest
from falkordb_aof_gate import CommandResult
from falkordb_soak_container import (
    PRIVATE_NAME_PREFIX,
    NotAPrivateContainer,
    OutcomeKind,
    StartOutcome,
    require_private_name,
    wait_until_served,
)

NAME = "falkordb-soak-12459-v621"
LOADING = "LOADING Redis is loading the dataset in memory"
REFUSED = "Could not connect to Redis at 127.0.0.1:6379: Connection refused"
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
    """How one boot of a container behaves."""

    loading_polls: int = 0
    exit_after_polls: int | None = None
    exit_code: int = 139
    oom_killed: bool = False
    refused_polls: int = 1


@dataclasses.dataclass
class FakeContainer:
    boots: list[Boot]
    status: str = "running"
    exit_code: int = 0
    oom_killed: bool = False
    polls: int = 0

    @property
    def boot(self) -> Boot:
        return self.boots[0]


class FakeDocker:
    def __init__(self, containers: dict[str, list[Boot]]) -> None:
        self.containers = {name: FakeContainer(list(boots)) for name, boots in containers.items()}
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, argv: Sequence[str]) -> CommandResult:
        command = tuple(argv)
        self.commands.append(command)
        if command[:4] == ("docker", "inspect", "--format", "{{json .State}}"):
            return self._inspect_state(command[4])
        if command[:2] == ("docker", "exec") and command[3:] == ("redis-cli", "PING"):
            return self._ping(command[2])
        raise AssertionError(f"unexpected command {command!r}")

    def _inspect_state(self, name: str) -> CommandResult:
        container = self.containers.get(name)
        if container is None:
            return CommandResult(1, "", f"Error: No such object: {name}")
        state = {"Status": container.status, "ExitCode": container.exit_code, "OOMKilled": container.oom_killed}
        return CommandResult(0, json.dumps(state) + "\n", "")

    def _ping(self, name: str) -> CommandResult:
        container = self.containers[name]
        if container.status != "running":
            return CommandResult(1, "", f"Error response from daemon: container {name} is not running")
        boot = container.boot
        container.polls += 1
        if boot.exit_after_polls is not None and container.polls >= boot.exit_after_polls:
            container.status, container.exit_code, container.oom_killed = "exited", boot.exit_code, boot.oom_killed
            return CommandResult(1, "", "Error: server closed the connection")
        if container.polls <= boot.refused_polls:
            return CommandResult(1, "", REFUSED + "\n")
        if container.polls <= boot.refused_polls + boot.loading_polls:
            return CommandResult(0, LOADING + "\n", "")
        return CommandResult(0, "PONG\n", "")


def _wait(docker: FakeDocker, clock: FakeClock, deadline_secs: float = 120) -> StartOutcome:
    return wait_until_served(docker, NAME, deadline_secs, clock=clock.monotonic, sleep=clock.sleep,
                             poll_secs=POLL_SECS)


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
