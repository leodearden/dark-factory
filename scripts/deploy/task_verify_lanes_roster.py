#!/usr/bin/env python3
"""The roster side of task-verify lanes on a verify host (plans/task-verify-lanes-prd.md C1, C10).

A host's per-project YAML is a render of its entry in the verify-host roster
(scripts/deploy/verify_host_contract.py), so the three lane keys are set in
``hosts.<host>.projects.<project>.host_config.git`` and reach the host through
``provision_verify_host.sh <host> --sync-config``. The roster is the one
ORCH_VERIFY_HOSTS_FILE names, else the default location.

Usage:
  task_verify_lanes_roster.py validate --lane-root PATH --lanes N --min-free-gib N
                              [--backup-label LABEL]
  task_verify_lanes_roster.py resolve HOST PROJECT
  task_verify_lanes_roster.py set HOST PROJECT --lane-root PATH --lanes N
                              --min-free-gib N [--check] [--backup-label LABEL]
  task_verify_lanes_roster.py check-host-yaml --lane-root PATH --lanes N
                              --min-free-gib N  < host.yaml

validate checks the requested values without reading the roster, so a driver
can refuse a bad request before it touches a host. resolve prints the entry's
SSH_HOST, CONFIG_PATH, PROJECT_ROOT and WORKTREE_BASE as shell assignments.
set writes the three keys after copying
the roster to <roster>.bak-<label>; with --check it only compares. A rewritten
roster keeps its data but not its comments, which stay in the backup.
check-host-yaml compares the git block of a host YAML read from stdin.

Exit 0 ok, 1 a refusal or a difference, 2 a usage error.
"""
import argparse
import os
import posixpath
import re
import shlex
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# A bare sys.path call, the one statement ruff's E402 lets an import follow.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _checkout as _checkout
import yaml
from orchestrator.config import GitConfig
from orchestrator.verify_host_roster_file import (
    RosterFileError,
    RosterHost,
    RosterProject,
    load_roster,
    roster_file_path,
)
from pydantic import ValidationError
from shared.safe_io import atomic_write_text

LANE_ROOT_KEY = 'task_verify_lane_root'
LANES_KEY = 'task_verify_lanes'
MIN_FREE_GIB_KEY = 'task_verify_lane_min_free_gib'
LANE_KEYS = (LANE_ROOT_KEY, LANES_KEY, MIN_FREE_GIB_KEY)
GIT_KEY = 'git'
HOST_CONFIG_KEY = 'host_config'
PROJECT_ROOT_KEY = 'project_root'

_PROG = 'task_verify_lanes_roster'
_BACKUP_LABEL = re.compile(r'[A-Za-z0-9._-]+')
_COMMENT = re.compile(r'(^|\s)#')


class Refusal(Exception):
    """A request this helper will not carry out; the message says why."""


def _git_config(git: object) -> GitConfig:
    if not isinstance(git, Mapping):
        raise Refusal(f'the git block is {git!r}, not a mapping')
    try:
        return GitConfig.model_validate(dict(git))
    except ValidationError as exc:
        raise Refusal(f'the git block is not a valid GitConfig: {exc}') from exc


def _requested(args: argparse.Namespace) -> dict[str, Any]:
    if not posixpath.isabs(args.lane_root):
        raise Refusal(f'--lane-root must be an absolute path, got {args.lane_root!r}')
    if args.lanes < 1:
        raise Refusal(
            f'--lanes must be at least 1, got {args.lanes}; to switch lanes off set'
            f' {LANES_KEY}: 0 in the roster and run provision_verify_host.sh --sync-config'
        )
    if args.min_free_gib < 0:
        raise Refusal(f'--min-free-gib must be at least 0, got {args.min_free_gib}')
    requested = {
        LANE_ROOT_KEY: args.lane_root,
        LANES_KEY: args.lanes,
        MIN_FREE_GIB_KEY: args.min_free_gib,
    }
    _git_config(requested)
    return requested


def _check_backup_label(label: str) -> None:
    if not _BACKUP_LABEL.fullmatch(label):
        raise Refusal(f'--backup-label must match {_BACKUP_LABEL.pattern}, got {label!r}')


def validate(args: argparse.Namespace) -> tuple[int, str]:
    _requested(args)
    if args.backup_label is not None:
        _check_backup_label(args.backup_label)
    return 0, 'the requested lane keys are valid\n'


def _entry(roster_path: Path, host_name: str, project_name: str) -> tuple[RosterHost, RosterProject]:
    host = load_roster(roster_path).host(host_name)
    try:
        return host, host.projects[project_name]
    except KeyError:
        raise Refusal(
            f'{roster_path}: host {host_name!r} has no project {project_name!r}'
            f' (projects: {sorted(host.projects)})'
        ) from None


def resolve(args: argparse.Namespace) -> tuple[int, str]:
    roster_path = roster_file_path(os.environ)
    host, project = _entry(roster_path, args.host, args.project)
    where = f'{roster_path}: project {args.project!r} on host {args.host!r}'
    if project.config_path is None:
        raise Refusal(f'{where} has no config_path')
    project_root = project.host_config.get(PROJECT_ROOT_KEY)
    if not isinstance(project_root, str) or not project_root:
        raise Refusal(f'{where} has no {HOST_CONFIG_KEY}.{PROJECT_ROOT_KEY}')
    worktree_dir = _git_config(project.host_config.get(GIT_KEY) or {}).worktree_dir
    assignments = {
        'SSH_HOST': host.ssh_host,
        'CONFIG_PATH': project.config_path,
        'PROJECT_ROOT': project_root,
        'WORKTREE_BASE': posixpath.join(project_root, worktree_dir),
    }
    return 0, ''.join(f'{name}={shlex.quote(value)}\n' for name, value in assignments.items())


def _fresh(node: object) -> object:
    """*node* rebuilt with no shared containers, so a YAML alias is never edited twice."""
    if isinstance(node, dict):
        return {key: _fresh(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_fresh(value) for value in node]
    return node


def _git_block(document: dict[str, Any], host_name: str, project_name: str) -> dict[str, Any]:
    project = document['hosts'][host_name]['projects'][project_name]
    host_config = project.get(HOST_CONFIG_KEY)
    if host_config is None:
        host_config = project[HOST_CONFIG_KEY] = {}
    git = host_config.get(GIT_KEY)
    if git is None:
        git = host_config[GIT_KEY] = {}
    if not isinstance(git, dict):
        raise Refusal(f'{HOST_CONFIG_KEY}.{GIT_KEY} of {project_name!r} is {git!r}, not a mapping')
    return git


def _same(have: Mapping[str, Any], key: str, want: object) -> bool:
    return key in have and type(have[key]) is type(want) and have[key] == want


def _changes(have: Mapping[str, Any], requested: Mapping[str, Any]) -> list[str]:
    return [
        f'  {key}: {have.get(key)} -> {want}'
        for key, want in requested.items()
        if not _same(have, key, want)
    ]


def _prove(new_text: str, expected: object, roster_path: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        candidate = Path(scratch) / roster_path.name
        candidate.write_text(new_text)
        load_roster(candidate)
    if yaml.safe_load(new_text) != expected:
        raise Refusal(f'the rewritten {roster_path} does not read back as the edit; nothing written')


def set_keys(args: argparse.Namespace) -> tuple[int, str]:
    requested = _requested(args)
    _check_backup_label(args.backup_label)
    roster_path = roster_file_path(os.environ)
    _entry(roster_path, args.host, args.project)
    text = roster_path.read_text()
    document = _fresh(yaml.safe_load(text))
    if not isinstance(document, dict):
        raise Refusal(f'{roster_path}: the top level is not a mapping')
    git = _git_block(document, args.host, args.project)
    _git_config({**git, **requested})
    where = f'roster {roster_path}: {args.host}/{args.project} {HOST_CONFIG_KEY}.{GIT_KEY}'
    changes = _changes(git, requested)
    if not changes:
        return 0, f'{where}: lane keys unchanged\n'
    if args.check:
        return 1, f'{where} differs:\n' + ''.join(f'{line}\n' for line in changes)
    git.update(requested)
    new_text = yaml.safe_dump(document, sort_keys=False, default_flow_style=False)
    _prove(new_text, document, roster_path)
    backup = roster_path.with_name(f'{roster_path.name}.bak-{args.backup_label}')
    if backup.exists():
        raise Refusal(f'{backup} already exists; pass another --backup-label')
    shutil.copy2(roster_path, backup)
    atomic_write_text(roster_path, new_text, mode=stat.S_IMODE(roster_path.stat().st_mode))
    report = [f'{where} changed (backup {backup}):', *changes]
    if any(_COMMENT.search(line) for line in text.splitlines()):
        report.append(f'note: the rewrite did not keep the roster\'s comments; {backup} has them')
    return 0, ''.join(f'{line}\n' for line in report)


def check_host_yaml(args: argparse.Namespace) -> tuple[int, str]:
    requested = _requested(args)
    try:
        document = yaml.safe_load(sys.stdin.read())
    except yaml.YAMLError as exc:
        raise Refusal(f'the host YAML does not parse: {exc}') from exc
    git = document.get(GIT_KEY) if isinstance(document, dict) else None
    if not isinstance(git, dict):
        raise Refusal(f'the host YAML has no {GIT_KEY} mapping')
    typed = _git_config(git)
    have = {key: getattr(typed, key) for key in LANE_KEYS if key in git}
    differences = _changes(have, requested)
    if differences:
        return 1, 'the host YAML differs:\n' + ''.join(f'{line}\n' for line in differences)
    return 0, 'the host YAML carries the lane keys\n'


def _lane_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--lane-root', required=True)
    parser.add_argument('--lanes', type=int, required=True)
    parser.add_argument('--min-free-gib', type=int, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f'{_PROG}.py', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest='command', required=True)
    validate_parser = commands.add_parser('validate')
    _lane_arguments(validate_parser)
    validate_parser.add_argument('--backup-label')
    validate_parser.set_defaults(run=validate)
    resolve_parser = commands.add_parser('resolve')
    resolve_parser.add_argument('host')
    resolve_parser.add_argument('project')
    resolve_parser.set_defaults(run=resolve)
    set_parser = commands.add_parser('set')
    set_parser.add_argument('host')
    set_parser.add_argument('project')
    _lane_arguments(set_parser)
    set_parser.add_argument('--check', action='store_true')
    set_parser.add_argument('--backup-label', default=datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ'))
    set_parser.set_defaults(run=set_keys)
    check_parser = commands.add_parser('check-host-yaml')
    _lane_arguments(check_parser)
    check_parser.set_defaults(run=check_host_yaml)
    return parser


def main(argv: list[str] | None = None) -> int:
    unknown = [key for key in LANE_KEYS if key not in GitConfig.model_fields]
    if unknown:
        print(f'{_PROG}: GitConfig has no field {unknown}; update LANE_KEYS', file=sys.stderr)
        return 1
    args = build_parser().parse_args(argv)
    try:
        code, output = args.run(args)
    except (Refusal, RosterFileError) as exc:
        print(f'{_PROG}: {exc}', file=sys.stderr)
        return 1
    sys.stdout.write(output)
    return code


if __name__ == '__main__':
    sys.exit(main())
