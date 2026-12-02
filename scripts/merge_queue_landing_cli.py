#!/usr/bin/env python3
"""The merge-queue landing command a target project's own script calls to
land a file change on its main through its own merge queue, without waiting
for the queue to settle it.

    uv run --no-sync --project /home/leo/src/dark-factory/shared python \\
        /home/leo/src/dark-factory/scripts/merge_queue_landing_cli.py <op> ...

`submit` lands each `--file PATH CONTENT_FILE` pair as one commit through one
merge request and returns as soon as the queue has it, leaving the request
in flight. `status` reports, for every deploy of a label, whether it landed,
is still in flight, or settled without landing.

Stdout carries exactly one JSON object; the operator narration goes to
stderr. Exit 0: the operation answered. Exit 1: it was refused, and the
object's `failure` names why. Exit 2: a usage error. Exit 3: it crashed, the
object's `error` names the exception, and its traceback is on stderr. A run
that prints no object never reached an answer, whatever its exit status. The
implementation is scripts/_merge_queue_landing.py's.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from _merge_queue_landing import (
    DeployInFlight,
    LandingFailure,
    LandingNotConfirmed,
    Submitted,
    deploy_statuses,
    submit_files,
)

EXIT_ANSWERED = 0
EXIT_REFUSED = 1
EXIT_CRASHED = 3


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        answer = args.operation(args)
    except LandingNotConfirmed as refusal:
        print(refusal.detail, file=sys.stderr)
        _answer(_refused(refusal))
        return EXIT_REFUSED
    except Exception as crash:
        traceback.print_exc()
        _answer({"outcome": "crashed", "error": f"{type(crash).__name__}: {crash}"})
        return EXIT_CRASHED
    _answer(answer)
    return EXIT_ANSWERED


def _submit(args: argparse.Namespace) -> dict:
    outcome = submit_files(
        args.repo, _contents(args.file), args.base,
        port=args.port, label=args.label, message=args.message, main_branch=args.main_branch,
    )
    return {"outcome": "submitted" if isinstance(outcome, Submitted) else "landed",
            **asdict(outcome)}


def _status(args: argparse.Namespace) -> dict:
    statuses = deploy_statuses(args.repo, args.label, port=args.port, main_branch=args.main_branch)
    return {"deploys": [asdict(status) for status in statuses]}


def _contents(pairs: list[list[str]]) -> dict[str, bytes]:
    """Each landed path's new content, read from its content file."""
    contents: dict[str, bytes] = {}
    for path, content_file in pairs:
        if path in contents:
            raise LandingNotConfirmed(LandingFailure.INVALID_CHANGE, f"{path} is given twice")
        try:
            contents[path] = Path(content_file).read_bytes()
        except OSError as exc:
            raise LandingNotConfirmed(
                LandingFailure.INVALID_CHANGE,
                f"cannot read the content file {content_file} for {path}: {exc}",
            ) from exc
    return contents


def _refused(refusal: LandingNotConfirmed) -> dict:
    answer = {
        "outcome": "refused",
        "failure": refusal.failure.value,
        "state": refusal.state,
        "reason": refusal.reason,
        "detail": refusal.detail,
    }
    if isinstance(refusal, DeployInFlight):
        answer["in_flight"] = [asdict(status) for status in refusal.deploys]
    return answer


def _answer(answer: dict) -> None:
    print(json.dumps(answer))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Land a file change through a target project's merge queue.",
    )
    operations = parser.add_subparsers(required=True)

    submit = operations.add_parser(
        "submit", help="submit a file change and return with its request in flight",
    )
    _target_arguments(submit)
    submit.add_argument("--base", required=True, help="the commit the change branches from")
    submit.add_argument("--message", required=True, help="the deploy commit's message")
    submit.add_argument(
        "--file", nargs=2, action="append", required=True, metavar=("PATH", "CONTENT_FILE"),
        help="land CONTENT_FILE's bytes as PATH, relative to the checkout (repeatable)",
    )
    submit.set_defaults(operation=_submit)

    status = operations.add_parser(
        "status", help="report how each deploy of the label stands, tearing down every one "
                       "that can no longer land",
    )
    _target_arguments(status)
    status.set_defaults(operation=_status)
    return parser


def _target_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", required=True, help="the target project's checkout")
    parser.add_argument("--port", required=True,
                        help="the port of the target orchestrator's escalation MCP")
    parser.add_argument("--label", required=True, help="names the deploy branch: task/deploy-<label>-<stamp>")
    parser.add_argument("--main-branch", default="main", help="the target's main branch")


if __name__ == "__main__":
    sys.exit(main())
