"""Git history probes over a task branch's range: ``plans/task-amendment-delivery-prd.md`` C6."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from orchestrator.git_ops import _run
from orchestrator.merge_lane.git_read import GitReadFailed, git_read_in

_EMPTY_PATCH_IDS: Mapping[str, tuple[str, ...]] = MappingProxyType({})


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
    """The stable patch-id of *sha*'s own diff, or ``None`` when it has none (an empty or merge commit)."""
    diff = await git_read_in(
        checkout, ['git', 'log', '-p', '-1', '--no-color', '--no-ext-diff', sha, '--'],
    )
    if not diff.strip():
        return None
    out = await git_read_in(checkout, ['git', 'patch-id', '--stable'], input_text=diff)
    tokens = out.split()
    return tokens[0] if tokens else None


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
    log = await git_read_in(
        checkout, ['git', 'log', '-p', '--topo-order', '--no-color', '--no-ext-diff', span, '--'],
    )
    ids = await git_read_in(checkout, ['git', 'patch-id', '--stable'], input_text=log)
    order = {sha: index for index, sha in enumerate(commits)}
    grouped: dict[str, list[str]] = {}
    for line in ids.splitlines():
        pid, _, sha = line.partition(' ')
        if sha in order:
            grouped.setdefault(pid, []).append(sha)
    return MappingProxyType({
        pid: tuple(sorted(shas, key=order.__getitem__)) for pid, shas in grouped.items()
    })


__all__ = ['BranchRange', 'patch_id_of', 'resolve_recorded_commit', 'snapshot_branch_range']
