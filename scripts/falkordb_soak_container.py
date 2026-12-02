#!/usr/bin/env python3
"""Run private FalkorDB containers for the 6.2.1-redis soak and classify how each boot ends (task 12459).

Every container this harness creates, starts, stops or removes carries the
``falkordb-soak-`` name prefix, checked before any docker command is issued,
so it never acts on production (docker-falkordb-1) or the shared scratch
instance. The single exception is ``copy-out``, which only READS a running
server: INFO and CONFIG GET through redis-cli, and the host files its data
mount holds. Stdlib only, beside falkordb_aof_gate.py whose helpers it reuses.
"""

import enum
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from falkordb_aof_gate import Runner, redis_cli

PRIVATE_NAME_PREFIX = "falkordb-soak-"
PONG = "PONG"
DEFAULT_POLL_SECS = 1.0


class NotAPrivateContainer(ValueError):
    pass


class HarnessFailed(Exception):
    pass


def require_private_name(name: str) -> str:
    if not name.startswith(PRIVATE_NAME_PREFIX) or name == PRIVATE_NAME_PREFIX:
        raise NotAPrivateContainer(
            f"refusing container {name!r}: this harness acts only on names starting {PRIVATE_NAME_PREFIX!r}, "
            "never on production or the shared scratch instance"
        )
    return name


class OutcomeKind(enum.Enum):
    SERVED = "served"
    EXITED = "exited"
    STALLED = "stalled"


@dataclass(frozen=True)
class StartOutcome:
    kind: OutcomeKind
    seconds: float
    last_reply: str
    status: str
    exit_code: int | None = None
    oom_killed: bool | None = None


@dataclass(frozen=True)
class ContainerState:
    status: str
    exit_code: int
    oom_killed: bool

    @classmethod
    def read(cls, run: Runner, name: str) -> "ContainerState":
        argv = ["docker", "inspect", "--format", "{{json .State}}", name]
        result = run(argv)
        if result.returncode != 0:
            raise HarnessFailed(f"`{' '.join(argv)}` exited {result.returncode}: {result.stderr.strip()}")
        state = json.loads(result.stdout)
        return cls(state["Status"], int(state["ExitCode"]), bool(state["OOMKilled"]))


def wait_until_served(
    run: Runner,
    name: str,
    deadline_secs: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    poll_secs: float = DEFAULT_POLL_SECS,
) -> StartOutcome:
    started = clock()
    last_reply = ""
    while True:
        state = ContainerState.read(run, name)
        if state.status != "running":
            return StartOutcome(OutcomeKind.EXITED, clock() - started, last_reply, state.status,
                                state.exit_code, state.oom_killed)
        ping = run(redis_cli(name, "PING"))
        last_reply = ping.stdout.strip() or ping.stderr.strip()
        elapsed = clock() - started
        if ping.returncode == 0 and last_reply == PONG:
            return StartOutcome(OutcomeKind.SERVED, elapsed, last_reply, state.status)
        if elapsed >= deadline_secs:
            return StartOutcome(OutcomeKind.STALLED, elapsed, last_reply, state.status)
        sleep(poll_secs)
