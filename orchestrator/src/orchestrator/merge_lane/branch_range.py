"""Git history probes over a task branch's range: ``plans/task-amendment-delivery-prd.md`` C6."""

from __future__ import annotations

from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from orchestrator.git_ops import _run
from orchestrator.merge_lane.git_read import GitReadFailed, git_read_in

_EMPTY_PATCH_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType({})
_PATCH_LOG = ('git', 'log', '-p', '--no-color', '--no-ext-diff', '--format=commit %H')


async def resolve_recorded_commit(checkout: Path, commit: str) -> str | None:
    """The full sha *commit* names in *checkout*, or ``None`` when no commit by that name exists."""
    command = ['git', 'rev-parse', '--verify', '--quiet', '--end-of-options', f'{commit}^{{commit}}']
    rc, out, err = await _run(command, cwd=checkout)
    if rc == 0:
        return out.strip()
    if rc == 1:
        return None
    raise GitReadFailed(command, err)


async def patch_id_of(checkout: Path, sha: str) -> str | None:
    """The stable patch-id of full sha *sha*'s own diff, or ``None`` when it has none (an empty or merge commit)."""
    pairs = await _patch_id_pairs(checkout, ['-1', sha], {sha})
    return pairs[0][0] if pairs else None


async def _patch_id_pairs(
    checkout: Path, revs: Sequence[str], fed: Container[str],
) -> tuple[tuple[str, str], ...]:
    """``(patch-id, sha)`` per commit ``git log`` lists for *revs*; a sha outside *fed* raises."""
    log = await git_read_in(checkout, [*_PATCH_LOG, *revs, '--'])
    if not log.strip():
        return ()
    command = ['git', 'patch-id', '--stable']
    pairs = _pid_sha_pairs(await git_read_in(checkout, command, input_text=log))
    stray = next((sha for _, sha in pairs if sha not in fed), None)
    if stray is not None:
        raise GitReadFailed(command, (
            f'patch-id named commit {stray!r}, which is not one of the commits it was fed'
            f' ({" ".join(revs)})'
        ))
    return pairs


def _pid_sha_pairs(out: str) -> tuple[tuple[str, str], ...]:
    """``(patch-id, sha)`` per non-blank line of ``git patch-id`` output."""
    pairs: list[tuple[str, str]] = []
    for line in out.splitlines():
        pid, _, sha = line.partition(' ')
        if pid:
            pairs.append((pid, sha))
    return tuple(pairs)


@dataclass(frozen=True)
class BranchRange:
    """``merge-base(main, HEAD)..HEAD``: its commits newest first, and each patch-id's commits."""

    head: str
    base: str
    commits: tuple[str, ...]
    patch_ids: Mapping[str, tuple[str, ...]]

    def twins(self, pid: str | None) -> tuple[str, ...]:
        """The range's commits whose patch-id is *pid*, newest first."""
        if pid is None:
            return ()
        return self.patch_ids.get(pid, ())


async def snapshot_branch_range(checkout: Path, main_ref: str) -> BranchRange:
    """The range of *checkout*'s HEAD that *main_ref* does not already carry."""
    head = (await git_read_in(checkout, ['git', 'rev-parse', '--verify', 'HEAD^{commit}'])).strip()
    base = (await git_read_in(checkout, ['git', 'merge-base', main_ref, head])).strip()
    span = f'{base}..{head}'
    listed = await git_read_in(checkout, ['git', 'rev-list', '--topo-order', span, '--'])
    commits = tuple(listed.split())
    patch_ids = await _patch_id_multimap(checkout, span, commits) if commits else _EMPTY_PATCH_IDS
    return BranchRange(head=head, base=base, commits=commits, patch_ids=patch_ids)


async def _patch_id_multimap(
    checkout: Path, span: str, commits: tuple[str, ...],
) -> Mapping[str, tuple[str, ...]]:
    order = {sha: index for index, sha in enumerate(commits)}
    grouped: dict[str, list[str]] = {}
    for pid, sha in await _patch_id_pairs(checkout, ['--topo-order', span], order):
        grouped.setdefault(pid, []).append(sha)
    return MappingProxyType({
        pid: tuple(sorted(shas, key=order.__getitem__)) for pid, shas in grouped.items()
    })


def _ls_tree_blobs(out: str) -> dict[str, str]:
    """``{path: object sha}`` from ``git ls-tree -r -z`` output."""
    blobs: dict[str, str] = {}
    for record in out.split('\0'):
        meta, _, path = record.partition('\t')
        fields = meta.split()
        if path and len(fields) == 3:
            blobs[path] = fields[2]
    return blobs


class RestorationProbe:
    """Whether any path a commit changed returns to its pre-commit blob before *head*.

    One instance serves one gate call; it memoises every git read it makes.
    """

    def __init__(self, checkout: Path, head: str) -> None:
        self._checkout = checkout
        self._head = head
        self._paths: dict[str, tuple[str, ...]] = {}
        self._revs: dict[tuple[str, str], tuple[str, ...]] = {}
        self._blobs: dict[tuple[str, str], str | None] = {}

    async def any_path_restored_after(self, commit: str) -> bool:
        paths = await self._paths_of(commit)
        if not paths:
            return False
        before = await self._blobs_in(f'{commit}^', paths)
        for path in paths:
            if await self._restored(commit, path, before.get(path)):
                return True
        return False

    async def _restored(self, commit: str, path: str, before: str | None) -> bool:
        for later in await self._revs_touching(commit, path):
            if await self._blob(later, path) == before:
                return True
        return False

    async def _paths_of(self, commit: str) -> tuple[str, ...]:
        if commit not in self._paths:
            out = await git_read_in(self._checkout, [
                'git', 'diff-tree', '-r', '-z', '--no-commit-id', '--name-only',
                '--no-renames', commit,
            ])
            self._paths[commit] = tuple(path for path in out.split('\0') if path)
        return self._paths[commit]

    async def _revs_touching(self, commit: str, path: str) -> tuple[str, ...]:
        key = (commit, path)
        if key not in self._revs:
            out = await git_read_in(self._checkout, [
                'git', '--literal-pathspecs', 'rev-list', '--ancestry-path',
                f'{commit}..{self._head}', '--', path,
            ])
            self._revs[key] = tuple(out.split())
        return self._revs[key]

    async def _blob(self, commit: str, path: str) -> str | None:
        key = (commit, path)
        if key not in self._blobs:
            self._blobs[key] = (await self._blobs_in(commit, (path,))).get(path)
        return self._blobs[key]

    async def _blobs_in(self, rev: str, paths: tuple[str, ...]) -> dict[str, str]:
        out = await git_read_in(self._checkout, [
            'git', '--literal-pathspecs', 'ls-tree', '-r', '-z', rev, '--', *paths,
        ])
        wanted = set(paths)
        return {path: sha for path, sha in _ls_tree_blobs(out).items() if path in wanted}


__all__ = [
    'BranchRange',
    'RestorationProbe',
    'patch_id_of',
    'resolve_recorded_commit',
    'snapshot_branch_range',
]
