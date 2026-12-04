"""The host half of a task: repo paths that only take effect once installed onto the host.

A systemd unit, a unit drop-in or an installer script does nothing by landing
on main; someone has to run the installer. This module is the single home of
the rule that recognises those paths in ``metadata.files`` and of the
predicate that recognises the deterministic task carrying that host half.
Policy: docs/task-authoring.md §5 "Filing the host half".
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath

from shared.spawned_from import spawned_from_id

__all__ = ['found_on_main_host_half', 'host_install_paths', 'is_host_half_successor']

UNIT_SUFFIXES = ('.service', '.timer', '.socket', '.path', '.mount', '.target', '.slice')
UNRENDERED_SUFFIXES = ('.template', '.in')
DROP_IN_DIR_SUFFIXES = tuple(f'{suffix}.d' for suffix in UNIT_SUFFIXES)
INSTALLER_NAME = re.compile(r'install[-_].+\.sh')


def _strip_one_unrendered_suffix(name: str) -> str:
    for suffix in UNRENDERED_SUFFIXES:
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return name


def _is_host_install_path(path: str) -> bool:
    pure = PurePosixPath(path)
    return (
        _strip_one_unrendered_suffix(pure.name).endswith(UNIT_SUFFIXES)
        or any(part.endswith(DROP_IN_DIR_SUFFIXES) for part in pure.parts[:-1])
        or INSTALLER_NAME.fullmatch(pure.name) is not None
    )


def host_install_paths(paths: Iterable[object]) -> tuple[str, ...]:
    """The entries of *paths* naming a unit, a unit drop-in or an installer, deduped in first-seen order."""
    return tuple(
        dict.fromkeys(path for path in paths if isinstance(path, str) and _is_host_install_path(path))
    )


def found_on_main_host_half(metadata: Mapping[str, object], provenance_kind: object) -> tuple[str, ...]:
    """The host-install paths a found_on_main close of a non-deterministic task leaves unexecuted.

    Empty for any other provenance kind, for a deterministic task (it IS the
    host half), and when ``metadata['files']`` is absent or not a list.
    """
    files = metadata.get('files')
    if (
        provenance_kind != 'found_on_main'
        or metadata.get('task_kind') == 'deterministic'
        or not isinstance(files, list)
    ):
        return ()
    return host_install_paths(files)


def is_host_half_successor(task: Mapping[str, object], parent_id: object) -> bool:
    """True iff *task* is deterministic and depends on *parent_id* or names it in ``spawned_from``.

    Ids compare as strings: stored dependencies and ``spawned_from`` occur as
    both ints and strings, and ``spawned_from`` is read by
    :func:`shared.spawned_from.spawned_from_id`.
    """
    metadata = task.get('metadata')
    if not isinstance(metadata, Mapping) or metadata.get('task_kind') != 'deterministic':
        return False
    parent = str(parent_id)
    dependencies = task.get('dependencies')
    depends_on_parent = isinstance(dependencies, list) and parent in {str(dep) for dep in dependencies}
    return depends_on_parent or spawned_from_id(metadata.get('spawned_from')) == parent
