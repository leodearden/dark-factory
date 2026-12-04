#!/usr/bin/env python3
"""Read-only sweep: found_on_main closes whose host half was never filed (task 4615).

Reports every done, non-deterministic task closed with
``done_provenance.kind='found_on_main'`` whose ``metadata.files`` names
host-install artifacts and that no deterministic task depends on or names in
``spawned_from``. The rule is ``shared/src/shared/host_half.py``; fused-memory
applies the same rule at close time, so this sweep enumerates the backlog that
predates that arm or that its kill switch let through. ``without_files`` counts
the found_on_main closes with no ``metadata.files``, which neither can judge.

Never writes. A missing or empty task store is refused before any backend is
built: ``main`` raises ``TargetStoreUnpopulated``
(``fused_memory/utils/target_store_preflight.py``).

Exit codes: 0 = no findings, 1 = findings. A refused store is a traceback, so
the interpreter also exits 1: a wrapper never reads a refusal as clean.

Usage:
  audit_found_on_main_host_half.py --project-root /path/to/main/checkout
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from shared.host_half import found_on_main_host_half, is_host_half_successor
from shared.task_metadata import parse_metadata

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.utils.target_store_preflight import assert_task_store_populated


def _metadata(task: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = task.get('metadata')
    return metadata if isinstance(metadata, Mapping) else {}


def _done_provenance(metadata: Mapping[str, Any]) -> tuple[object, object]:
    """``(kind, commit)`` of the validated done_provenance where it parses, else of the raw dict."""
    parsed = parse_metadata(dict(metadata), direction='read')[0].done_provenance
    if parsed is not None:
        return parsed.kind, parsed.commit
    raw = metadata.get('done_provenance')
    return (raw.get('kind'), raw.get('commit')) if isinstance(raw, Mapping) else (None, None)


def _has_successor(tasks: Sequence[Mapping[str, Any]], parent_id: object) -> bool:
    return any(is_host_half_successor(task, parent_id) for task in tasks)


def audit_host_halves(tasks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The sweep's report over *tasks*, raw ``get_tasks`` rows with metadata as a dict."""
    found_on_main_total = 0
    without_files = 0
    findings: list[dict[str, Any]] = []
    for task in tasks:
        if task.get('status') != 'done':
            continue
        metadata = _metadata(task)
        kind, commit = _done_provenance(metadata)
        if kind != 'found_on_main':
            continue
        found_on_main_total += 1
        if not metadata.get('files'):
            without_files += 1
            continue
        host_paths = found_on_main_host_half(metadata, kind)
        if host_paths and not _has_successor(tasks, task['id']):
            findings.append({
                'task_id': str(task['id']),
                'title': task.get('title'),
                'commit': commit,
                'host_install_paths': list(host_paths),
            })
    return {
        'found_on_main_total': found_on_main_total,
        'without_files': without_files,
        'findings': sorted(findings, key=lambda finding: int(finding['task_id'])),
    }


async def _read_tasks(project_root: str) -> list[dict[str, Any]]:
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=project_root))
    await backend.start()
    try:
        return list((await backend.get_tasks(project_root))['tasks'])
    finally:
        await backend.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', required=True, help='Checkout whose task store is swept.')
    parser.add_argument('--project', default='dark_factory', help='Project label for the report.')
    args = parser.parse_args(argv)
    assert_task_store_populated(args.project_root, operation='audit_found_on_main_host_half')
    report = {'project': args.project, **audit_host_halves(asyncio.run(_read_tasks(args.project_root)))}
    print(json.dumps(report, indent=2))
    return 1 if report['findings'] else 0


if __name__ == '__main__':
    sys.exit(main())
