"""Read-only reads of a dispatched git tree, by content address, never from the
working copy (INV-3)."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path

from shared.git_async import run_git

GIT_READ_TIMEOUT_SECS = 60.0

_STDERR_TAIL_CHARS = 500
_PLAIN_FILE_MODE = '100644'
_MODE_LOOKUP_PATHS_PER_CALL = 1000
_OBJECT_LINE = re.compile(r'([0-9a-f]{40}|[0-9a-f]{64}) (blob|tree|commit)')
_BLOB_HEADER = re.compile(rb'(?:[0-9a-f]{40}|[0-9a-f]{64}) blob (\d+)')


class TreeReadError(RuntimeError):
    """git could not answer a read of the dispatched tree."""


async def tree_of(repo: Path, rev: str) -> str:
    """The tree object id *rev* names; a tree id names itself."""
    return await _git(repo, ['rev-parse', '--verify', f'{rev}^{{tree}}'])


async def root_blobs(repo: Path, tree: str) -> tuple[tuple[str, str], ...]:
    """Every root-level file of *tree* as ``(name, blob oid)``, sorted by name."""
    listing = await _git(repo, ['ls-tree', '--full-tree', '-z', tree])
    blobs = []
    for record in filter(None, listing.split('\0')):
        meta, _tab, name = record.partition('\t')
        _mode, kind, oid = meta.split(' ')
        if kind == 'blob':
            blobs.append((name, oid))
    return tuple(sorted(blobs))


async def directories(repo: Path, tree: str) -> tuple[str, ...]:
    """Every directory of *tree*, recursively, as a tree-root-relative path."""
    listing = await _git(repo, ['ls-tree', '--full-tree', '-r', '-d', '--name-only', '-z', tree])
    return tuple(filter(None, listing.split('\0')))


async def object_ids(repo: Path, tree: str, paths: Iterable[str]) -> dict[str, str | None]:
    """{path: git object id} for each of *paths* in *tree*, None where the path
    is absent. One ``git cat-file --batch-check`` whatever the path count."""
    return {path: None if entry is None else entry[0] for path, entry in (await _objects(repo, tree, paths)).items()}


async def keyed_ids(repo: Path, tree: str, paths: Iterable[str]) -> dict[str, str | None]:
    """{path: the id a key reads it by} for each of *paths* in *tree*, None where
    the path is absent: its object id, led by its git mode where it is a blob
    whose mode is not a plain file's (an executable, a symlink), so a mode-only
    change moves it. Never an object name to hand back to git."""
    found = await _objects(repo, tree, paths)
    blobs = [path for path, entry in found.items() if entry is not None and entry[1] == 'blob']
    modes = await _special_modes(repo, tree, blobs) if blobs else {}
    return {
        path: None if entry is None else _mode_led(entry[0], modes.get(path))
        for path, entry in found.items()
    }


async def _objects(repo: Path, tree: str, paths: Iterable[str]) -> dict[str, tuple[str, str] | None]:
    """{path: (object id, object type)} for each of *paths* in *tree*, None where absent."""
    wanted = list(dict.fromkeys(paths))
    for path in wanted:
        if '\n' in path:
            raise TreeReadError(f'cannot batch-check a path containing a newline: {path!r}')
    if not wanted:
        return {}
    answer = await _git(
        repo, ['cat-file', '--batch-check=%(objectname) %(objecttype)'],
        input_text=''.join(f'{tree}:{path}\n' for path in wanted),
    )
    lines = answer.split('\n')
    if len(lines) != len(wanted):
        raise TreeReadError(
            f'git cat-file --batch-check answered {len(lines)} lines for {len(wanted)} paths of {tree}',
        )
    return {path: _object_id(tree, path, line) for path, line in zip(wanted, lines, strict=True)}


async def _special_modes(repo: Path, tree: str, blob_paths: Sequence[str]) -> dict[str, str]:
    """{path: git mode} for each of *blob_paths* in *tree* whose mode is not a
    plain file's, listed by literal pathspec from the tree root, whatever the
    cwd, in argv-sized batches."""
    modes = {}
    for start in range(0, len(blob_paths), _MODE_LOOKUP_PATHS_PER_CALL):
        batch = blob_paths[start:start + _MODE_LOOKUP_PATHS_PER_CALL]
        listing = await _git(repo, ['--literal-pathspecs', 'ls-tree', '--full-tree', '-z', tree, '--', *batch])
        for record in filter(None, listing.split('\0')):
            meta, _tab, path = record.partition('\t')
            mode = meta.split(' ', 1)[0]
            if mode != _PLAIN_FILE_MODE:
                modes[path] = mode
    return modes


def _mode_led(oid: str, mode: str | None) -> str:
    return oid if mode is None else f'{mode} {oid}'


async def blob_text(repo: Path, tree: str, path: str) -> str | None:
    """The text of the file at *path* in *tree*, stripped of surrounding
    whitespace as every ``run_git`` stdout is; None when the path is absent."""
    if (await object_ids(repo, tree, [path]))[path] is None:
        return None
    return await _git(repo, ['cat-file', 'blob', f'{tree}:{path}'])


async def blob_bytes(repo: Path, tree: str, paths: Iterable[str]) -> dict[str, bytes | None]:
    """{path: exact bytes} for each of *paths* in *tree*, None where the path
    is absent: one ``--batch-check`` for presence, then one ``git cat-file
    --batch`` over the present paths whatever their count."""
    present = [path for path, oid in (await object_ids(repo, tree, paths)).items() if oid is not None]
    contents = await asyncio.to_thread(_cat_file_batch, repo, tree, present) if present else {}
    return {path: contents.get(path) for path in dict.fromkeys(paths)}


def _cat_file_batch(repo: Path, tree: str, paths: Sequence[str]) -> dict[str, bytes]:
    """Each present *paths* blob's raw bytes, never decoded or stripped as
    ``run_git``'s stdout is; blocking, so callers offload it."""
    argv = ['git', 'cat-file', '--batch']
    try:
        done = subprocess.run(
            argv, cwd=repo, input=b''.join(f'{tree}:{path}\n'.encode() for path in paths),
            env={**os.environ, 'LC_ALL': 'C', 'LANG': 'C'}, capture_output=True,
            timeout=GIT_READ_TIMEOUT_SECS, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TreeReadError(f'{" ".join(argv)} could not run in {repo}: {exc}') from exc
    if done.returncode != 0:
        stderr = done.stderr.decode(errors='replace')[-_STDERR_TAIL_CHARS:]
        raise TreeReadError(f'{" ".join(argv)} failed in {repo} (rc={done.returncode}): {stderr}')
    return _batch_blobs(tree, paths, done.stdout)


def _batch_blobs(tree: str, paths: Sequence[str], answer: bytes) -> dict[str, bytes]:
    """Split a ``--batch`` answer, one ``<oid> blob <size>\\n<bytes>\\n`` record
    per path, by each record's byte size."""
    blobs = {}
    offset = 0
    for path in paths:
        header_end = answer.find(b'\n', offset)
        header = _BLOB_HEADER.fullmatch(answer, offset, header_end) if header_end >= 0 else None
        if header is None:
            raise TreeReadError(
                f'git cat-file --batch answered {answer[offset:offset + 120]!r} for {path!r} in {tree}, not a blob',
            )
        start = header_end + 1
        end = start + int(header.group(1))
        if answer[end:end + 1] != b'\n':
            raise TreeReadError(f'git cat-file --batch answered a short record for {path!r} in {tree}')
        blobs[path] = answer[start:end]
        offset = end + 1
    if offset != len(answer):
        raise TreeReadError(f'git cat-file --batch answered {len(answer) - offset} bytes past its last path in {tree}')
    return blobs


def _object_id(tree: str, path: str, line: str) -> tuple[str, str] | None:
    """(object id, object type) from one ``--batch-check`` answer, None where absent."""
    if line == f'{tree}:{path} missing':
        return None
    match = _OBJECT_LINE.fullmatch(line)
    if match is None:
        raise TreeReadError(f'git cat-file --batch-check answered {line!r} for {path!r} in {tree}')
    return match.group(1), match.group(2)


async def _git(repo: Path, args: Sequence[str], *, input_text: str | None = None) -> str:
    argv = ['git', *args]
    command = ' '.join(argv)
    try:
        result = await run_git(argv, cwd=repo, input_text=input_text, timeout=GIT_READ_TIMEOUT_SECS)
    except (OSError, UnicodeDecodeError) as exc:
        raise TreeReadError(f'{command} could not run in {repo}: {exc}') from exc
    if not result.ok:
        raise TreeReadError(
            f'{command} failed in {repo} (rc={result.returncode}, timed_out={result.timed_out}): '
            f'{result.stderr[-_STDERR_TAIL_CHARS:]}',
        )
    return result.stdout
