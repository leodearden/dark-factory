#!/usr/bin/env python3
"""Read-only sweep: found_on_main closes whose host half was never filed (task 4615).

Reports every done, non-deterministic task, in every tag, closed with
``done_provenance.kind='found_on_main'`` whose ``metadata.files`` names
host-install artifacts and that no deterministic task in its tag depends on or
names in ``spawned_from``. Each close is judged by the close-time arm's own
reader, ``fused_memory/middleware/host_half_successor.py::unexecuted_host_half``
(rule: ``shared/src/shared/host_half.py``), so this sweep enumerates the backlog
that predates that arm or that its kill switch let through.
``found_on_main_total`` counts those closes; ``without_files`` counts the ones
with no ``metadata.files``, which neither can judge.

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
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from shared.host_half import is_host_half_successor

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import TaskmasterConfig
from fused_memory.middleware.host_half_successor import unexecuted_host_half
from fused_memory.middleware.metadata_dict import raw_metadata_dict
from fused_memory.utils.target_store_preflight import assert_task_store_populated

_METADATA_SOURCE = 'audit_found_on_main_host_half'


def _metadata(task: Mapping[str, Any]) -> dict[str, Any]:
    return raw_metadata_dict(task.get('metadata'), source=_METADATA_SOURCE)


def _found_on_main_closes(
    tasks: Sequence[Mapping[str, Any]],
) -> Iterator[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """``(task, done_provenance)`` of each done, non-deterministic found_on_main close in *tasks*."""
    for task in tasks:
        if task.get('status') != 'done':
            continue
        metadata = _metadata(task)
        provenance = metadata.get('done_provenance')
        if (
            metadata.get('task_kind') != 'deterministic'
            and isinstance(provenance, Mapping)
            and provenance.get('kind') == 'found_on_main'
        ):
            yield task, provenance


def _has_successor(tasks: Sequence[Mapping[str, Any]], parent_id: object) -> bool:
    return any(is_host_half_successor(task, parent_id) for task in tasks)


def _finding(
    tag: str, task: Mapping[str, Any], provenance: Mapping[str, Any], host_paths: Sequence[str],
) -> dict[str, Any]:
    return {
        'tag': tag,
        'task_id': str(task['id']),
        'title': task.get('title'),
        'commit': provenance.get('commit'),
        'host_install_paths': list(host_paths),
    }


def audit_host_halves(tasks_by_tag: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """The sweep's report over each tag's raw ``get_tasks`` rows; a successor counts only within its tag."""
    closes = [
        (tag, task, provenance)
        for tag, tasks in tasks_by_tag.items()
        for task, provenance in _found_on_main_closes(tasks)
    ]
    findings = [
        _finding(tag, task, provenance, host_paths)
        for tag, task, provenance in closes
        if (host_paths := unexecuted_host_half(task, provenance))
        and not _has_successor(tasks_by_tag[tag], task['id'])
    ]
    return {
        'found_on_main_total': len(closes),
        'without_files': sum(1 for _, task, _ in closes if not _metadata(task).get('files')),
        'findings': sorted(findings, key=lambda finding: (finding['tag'], int(finding['task_id']))),
    }


async def _read_tasks_by_tag(project_root: str) -> dict[str, list[dict[str, Any]]]:
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=project_root))
    await backend.start()
    try:
        return {
            tag: list((await backend.get_tasks(project_root, tag))['tasks'])
            for tag in await backend.list_tags(project_root)
        }
    finally:
        await backend.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', required=True, help='Checkout whose task store is swept.')
    parser.add_argument('--project', default='dark_factory', help='Project label for the report.')
    args = parser.parse_args(argv)
    assert_task_store_populated(args.project_root, operation='audit_found_on_main_host_half')
    report = {'project': args.project, **audit_host_halves(asyncio.run(_read_tasks_by_tag(args.project_root)))}
    print(json.dumps(report, indent=2))
    return 1 if report['findings'] else 0


if __name__ == '__main__':
    sys.exit(main())
