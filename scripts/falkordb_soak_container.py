#!/usr/bin/env python3
"""Run private FalkorDB containers for the 6.2.1-redis soak and classify how each boot ends (task 12459).

Every container this harness creates, starts, stops or removes carries the
``falkordb-soak-`` name prefix, checked before any docker command is issued,
so it never acts on production (docker-falkordb-1) or the shared scratch
instance. The single exception is ``copy-out``, which only READS a running
server: INFO and CONFIG GET through redis-cli, and the host files its data
mount holds. Stdlib only, beside falkordb_aof_gate.py whose helpers it reuses.
"""

import argparse
import dataclasses
import enum
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from falkordb_aof_gate import (
    AOF_CONFIG_KEYS,
    DATA_DIR_IN_CONTAINER,
    CommandResult,
    Container,
    Runner,
    ServerAofConfig,
    loaded_aof_file_names,
    redis_cli,
    run_command,
)
from falkordb_export_copy import RDB_FILE, ExportFailed, SaveState

PRIVATE_NAME_PREFIX = "falkordb-soak-"
PONG = "PONG"
DEFAULT_POLL_SECS = 1.0
DEFAULT_MEMORY = "16g"
REDIS_PORT = "6379/tcp"
COPY_TIMEOUT_SECS = 3600
RESTART_STOP_TIMEOUT_SECS = "10"
AOF_MANIFEST_IN_CONTAINER = f"{DATA_DIR_IN_CONTAINER}/appendonlydir/appendonly.aof.manifest"
CRASH_LOG_MARKER = "crashed by signal"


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


def run_soak_command(argv: Sequence[str]) -> CommandResult:
    """falkordb_aof_gate.run_command, except that a ``docker cp`` of a multi-GB data copy gets its own bound."""
    if list(argv[:2]) != ["docker", "cp"]:
        return run_command(argv)
    try:
        done = subprocess.run(list(argv), capture_output=True, text=True, timeout=COPY_TIMEOUT_SECS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return CommandResult(127, "", repr(exc))
    return CommandResult(done.returncode, done.stdout, done.stderr)


@dataclass(frozen=True)
class Harness:
    run: Runner
    clock: Callable[[], float]
    sleep: Callable[[float], None]
    poll_secs: float

    def check(self, argv: Sequence[str]) -> str:
        result = self.run(argv)
        if result.returncode != 0:
            raise HarnessFailed(f"`{' '.join(argv)}` exited {result.returncode}: {result.stderr.strip()}")
        return result.stdout

    def wait_until_served(self, name: str, deadline_secs: float) -> StartOutcome:
        return wait_until_served(self.run, name, deadline_secs, clock=self.clock, sleep=self.sleep,
                                 poll_secs=self.poll_secs)


def outcome_record(outcome: StartOutcome) -> dict[str, Any]:
    return {
        "kind": outcome.kind.value,
        "seconds": round(outcome.seconds, 3),
        "last_reply": outcome.last_reply,
        "status": outcome.status,
        "exit_code": outcome.exit_code,
        "oom_killed": outcome.oom_killed,
    }


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    os.replace(temp, path)


def log(message: str) -> None:
    print(f"[falkordb-soak-container] {message}", file=sys.stderr, flush=True)


def start(args: argparse.Namespace, harness: Harness) -> int:
    name = require_private_name(args.name)
    harness.check([
        "docker", "create", "--name", name, "--restart", "no", "--memory", args.memory,
        "-p", "127.0.0.1::6379", "-e", f"REDIS_ARGS={args.redis_args}", "-e", f"FALKORDB_ARGS={args.falkordb_args}",
        args.image,
    ])
    if args.data is not None:
        harness.check(["docker", "cp", f"{args.data}/.", f"{name}:{DATA_DIR_IN_CONTAINER}/"])
    harness.check(["docker", "start", name])
    outcome = harness.wait_until_served(name, args.deadline_secs)
    served = outcome.kind is OutcomeKind.SERVED
    record = {
        "name": name,
        "image": args.image,
        "image_id": harness.check(["docker", "inspect", "--format", "{{.Image}}", name]).strip(),
        "host_port": _host_port(harness.check(["docker", "port", name, REDIS_PORT])) if served else None,
        "redis_args": args.redis_args,
        "falkordb_args": args.falkordb_args,
        "data": str(args.data) if args.data is not None else None,
        "outcome": outcome_record(outcome),
        "seconds": round(outcome.seconds, 3),
    }
    write_record(args.out, record)
    log(f"{name}: {outcome.kind.value} after {outcome.seconds:.1f}s, port {record['host_port']}")
    return 0 if served else 1


def _host_port(port_reply: str) -> int:
    first = port_reply.strip().splitlines()[0]
    return int(first.rpartition(":")[2])


class StopMode(enum.Enum):
    TERM = "term"
    KILL = "kill"


@dataclass(frozen=True)
class SoakStart:
    """What restart_soak reads before its first cycle, so the record can report only the soak's own changes."""

    manifest: str | None
    crash_lines: int


def restart_soak(args: argparse.Namespace, harness: Harness) -> int:
    """Run the cycles; a failure part-way still writes every finished cycle, with the failure as ``aborted``."""
    name = require_private_name(args.name)
    mode = StopMode(args.stop_mode)
    head = {"name": name, "stop_mode": mode.value, "restarts": args.restarts, "deadline_secs": args.deadline_secs}
    before = SoakStart(_read_manifest(harness, name), _crash_lines(harness, name))
    cycles: list[dict[str, Any]] = []
    try:
        for cycle in range(1, args.restarts + 1):
            cycles.append(_soak_cycle(harness, name, mode, cycle, args.deadline_secs))
            outcome = cycles[-1]["outcome"]
            log(f"{name} cycle {cycle}/{args.restarts} ({mode.value}): {outcome['kind']} after "
                f"{outcome['seconds']:.1f}s")
    except BaseException as exc:
        aborted = f"{type(exc).__name__}: {exc}"
        write_record(args.out, {**head, **_soak_result(harness, name, before, cycles, aborted=aborted)})
        raise
    record = {**head, **_soak_result(harness, name, before, cycles, aborted=None)}
    write_record(args.out, record)
    log(f"{name}: tallies {record['tallies']}, manifest unchanged: {record['manifest_unchanged']}")
    return 0 if record["tallies"][OutcomeKind.SERVED.value] == args.restarts and record["manifest_unchanged"] else 1


def _soak_cycle(harness: Harness, name: str, mode: StopMode, cycle: int, deadline_secs: float) -> dict[str, Any]:
    began = harness.clock()
    _stop_and_start(harness, name, mode)
    command_secs = harness.clock() - began
    outcome = harness.wait_until_served(name, deadline_secs)
    if outcome.kind is OutcomeKind.STALLED:
        _kill_if_running(harness, name)
    return {"cycle": cycle, "command_secs": round(command_secs, 3), "outcome": outcome_record(outcome)}


def _soak_result(harness: Harness, name: str, before: SoakStart, cycles: list[dict[str, Any]], *,
                 aborted: str | None) -> dict[str, Any]:
    manifest_after = _read_manifest(harness, name)
    crash_lines_after = _crash_lines(harness, name)
    return {
        "aborted": aborted,
        "cycles": cycles,
        "tallies": {kind.value: sum(c["outcome"]["kind"] == kind.value for c in cycles) for kind in OutcomeKind},
        "manifest_before": before.manifest,
        "manifest_after": manifest_after,
        "manifest_unchanged": None if before.manifest is None or manifest_after is None
        else before.manifest == manifest_after,
        "crashed_by_signal_lines": crash_lines_after - before.crash_lines,
        "crashed_by_signal_lines_before_soak": before.crash_lines,
    }


def _stop_and_start(harness: Harness, name: str, mode: StopMode) -> None:
    if mode is StopMode.TERM:
        harness.check(["docker", "restart", "-t", RESTART_STOP_TIMEOUT_SECS, name])
        return
    _kill_if_running(harness, name)
    harness.check(["docker", "start", name])


def _kill_if_running(harness: Harness, name: str) -> None:
    """docker refuses to kill a container that is not running, so one that already exited is left as it is."""
    if ContainerState.read(harness.run, name).status == "running":
        harness.check(["docker", "kill", name])


def _read_manifest(harness: Harness, name: str) -> str | None:
    result = harness.run(["docker", "exec", name, "cat", AOF_MANIFEST_IN_CONTAINER])
    return result.stdout if result.returncode == 0 else None


def _crash_lines(harness: Harness, name: str) -> int:
    result = harness.run(["docker", "logs", name])
    return sum(CRASH_LOG_MARKER in line for line in (result.stdout + result.stderr).splitlines())


def remove(args: argparse.Namespace, harness: Harness) -> int:
    name = require_private_name(args.name)
    result = harness.run(["docker", "rm", "-f", name])
    log(f"docker rm -f {name}: exit {result.returncode} {(result.stdout + result.stderr).strip()}")
    return result.returncode


def copy_out(args: argparse.Namespace, harness: Harness) -> int:
    """Copy a running server's restore set by reading its host data dir; the server is never driven."""
    source = args.source_container
    container = Container.parse(source, harness.check(["docker", "inspect", source]))
    if container.status != "running" or container.data_mount is None:
        raise HarnessFailed(f"{source} is {container.status} with data mount {container.data_mount}; "
                            f"copy-out reads a running server's mounted {DATA_DIR_IN_CONTAINER}")
    host_dir = Path(container.data_mount)
    config = ServerAofConfig.parse(harness.check(redis_cli(source, "--json", "CONFIG", "GET", *AOF_CONFIG_KEYS)))
    if config.dir != DATA_DIR_IN_CONTAINER or config.appendonly != "yes":
        raise HarnessFailed(f"{source} has dir {config.dir} and appendonly {config.appendonly}; copy-out needs "
                            f"the AOF on and written to the mounted {DATA_DIR_IN_CONTAINER}")
    copied_manifest = args.dest / config.appenddirname / config.manifest_name
    began = harness.clock()
    try:
        copied_manifest.unlink(missing_ok=True)
        before = _persistence(harness, source)
        manifest_text, files = _copy_restore_set(host_dir, config, args.dest)
        after = _persistence(harness, source)
        _require_no_rewrite(before, after)
    except BaseException:
        copied_manifest.unlink(missing_ok=True)
        log(f"left no {config.manifest_name} under {args.dest}, so the partial copy is not loadable")
        raise
    record = {
        "source_container": source,
        "host_dir": str(host_dir),
        "dest": str(args.dest),
        "manifest": manifest_text,
        "files": files,
        "before": dataclasses.asdict(before),
        "after": dataclasses.asdict(after),
        "rdb_saved_during_copy": after.rdb_saves != before.rdb_saves,
        "seconds": round(harness.clock() - began, 3),
    }
    write_record(args.out, record)
    log(f"copied {len(files)} files ({sum(files.values())} bytes) from {host_dir} to {args.dest}")
    return 0


def _persistence(harness: Harness, source: str) -> SaveState:
    try:
        return SaveState.parse(harness.check(redis_cli(source, "INFO", "persistence")))
    except ExportFailed as exc:
        raise HarnessFailed(str(exc)) from exc


def _require_no_rewrite(before: SaveState, after: SaveState) -> None:
    problems = [f"aof_rewrites {before.aof_rewrites}->{after.aof_rewrites}"] if (
        before.aof_rewrites != after.aof_rewrites) else []
    for when, state in (("before", before), ("after", after)):
        busy = {"loading": state.loading, "aof_rewrite_in_progress": state.aof_rewrite_in_progress,
                "aof_rewrite_scheduled": state.aof_rewrite_scheduled}
        problems += [f"{field}:{value} {when} the copy" for field, value in busy.items() if value != "0"]
        if state.aof_enabled != "1":
            problems.append(f"aof_enabled:{state.aof_enabled} {when} the copy")
    if problems:
        raise HarnessFailed(f"an AOF rewrite or load overlapped the copy ({'; '.join(problems)}): the manifest "
                            "may name files that were replaced mid-copy, so the copy is refused; re-run it")


def _copy_restore_set(host_dir: Path, config: ServerAofConfig, dest: Path) -> tuple[str, dict[str, int]]:
    manifest = Path(config.appenddirname) / config.manifest_name
    try:
        manifest_bytes = (host_dir / manifest).read_bytes()
        loaded = [Path(config.appenddirname) / name for name in loaded_aof_file_names(manifest_bytes.decode())]
        (dest / config.appenddirname).mkdir(parents=True, exist_ok=True)
        for relative in (Path(RDB_FILE), *loaded):
            shutil.copy2(host_dir / relative, dest / relative)
        (dest / manifest).write_bytes(manifest_bytes)
        shutil.copystat(host_dir / manifest, dest / manifest)
    except OSError as exc:
        raise HarnessFailed(f"copying the restore set failed ({exc}); a vanished file means a rewrite "
                            "replaced it mid-copy") from exc
    files = {str(relative): (dest / relative).stat().st_size for relative in (Path(RDB_FILE), *loaded, manifest)}
    return manifest_bytes.decode(), files


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run private FalkorDB containers for the 6.2.1-redis soak.")
    parser.set_defaults(poll_secs=DEFAULT_POLL_SECS)
    commands = parser.add_subparsers(dest="command", required=True)
    polling = argparse.ArgumentParser(add_help=False)
    polling.add_argument("--poll-secs", type=float, default=DEFAULT_POLL_SECS)
    polling.add_argument("--deadline-secs", type=float, required=True,
                         help="a boot still not answering PONG after this long is STALLED")
    polling.add_argument("--out", type=Path, required=True, help="JSON record to write")

    start_cmd = commands.add_parser("start", parents=[polling], help="create and start a private container")
    start_cmd.add_argument("--name", required=True)
    start_cmd.add_argument("--image", required=True)
    start_cmd.add_argument("--data", type=Path, help="host dir whose contents are copied into the data dir")
    start_cmd.add_argument("--redis-args", required=True)
    start_cmd.add_argument("--falkordb-args", required=True)
    start_cmd.add_argument("--memory", default=DEFAULT_MEMORY)
    start_cmd.set_defaults(handler=start)

    soak_cmd = commands.add_parser("restart-soak", parents=[polling], help="restart a private container N times")
    soak_cmd.add_argument("--name", required=True)
    soak_cmd.add_argument("--restarts", type=int, required=True)
    soak_cmd.add_argument("--stop-mode", choices=[mode.value for mode in StopMode], required=True)
    soak_cmd.set_defaults(handler=restart_soak)

    copy_cmd = commands.add_parser("copy-out", help="read-only copy of a running server's restore set")
    copy_cmd.add_argument("--source-container", required=True)
    copy_cmd.add_argument("--dest", type=Path, required=True)
    copy_cmd.add_argument("--out", type=Path, required=True, help="JSON record to write")
    copy_cmd.set_defaults(handler=copy_out)

    remove_cmd = commands.add_parser("remove", help="force-remove a private container")
    remove_cmd.add_argument("--name", required=True)
    remove_cmd.set_defaults(handler=remove)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    run: Runner = run_soak_command,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    args = parse_args(argv)
    harness = Harness(run, clock, sleep, args.poll_secs)
    try:
        return args.handler(args, harness)
    except (NotAPrivateContainer, HarnessFailed) as exc:
        log(f"FAILED: {exc}")
        return 2
    except (ValueError, LookupError, TypeError) as exc:
        log(f"FAILED: docker or redis-cli gave a reply this harness cannot read ({type(exc).__name__}: {exc})")
        return 2


if __name__ == "__main__":
    sys.exit(main())
