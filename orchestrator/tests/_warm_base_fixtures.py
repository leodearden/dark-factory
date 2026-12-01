"""Builders for the warm-lane base layout and the built-at pin, shared by the warm-base tests.

The layout is the one ``orchestrator/src/orchestrator/warm_base_promote.py::read_base_stamp``
reads: ``target -> target.gen.N`` (a relative sibling) stamped in ``target.gen.N.basecommit``.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from orchestrator.warm_base_promote import MERGE_VERIFY_BUILT_AT_REF

_GEN = 'target.gen.1'


def make_stamped_base(base_dir: Path, *, stamp: str | bytes | None) -> Path:
    """Build the base under *base_dir* and return its ``target`` symlink.

    *stamp* is the ``.basecommit`` file's content, written verbatim (bytes for
    a stamp that is not UTF-8); None writes no stamp file.
    """
    base_dir.mkdir(parents=True)
    (base_dir / _GEN).mkdir()
    target = base_dir / 'target'
    target.symlink_to(_GEN)
    basecommit = base_dir / f'{_GEN}.basecommit'
    if isinstance(stamp, bytes):
        basecommit.write_bytes(stamp)
    elif stamp is not None:
        basecommit.write_text(stamp)
    return target


def pinned_built_commit(repo: Path) -> str | None:
    """The commit :data:`MERGE_VERIFY_BUILT_AT_REF` names in *repo*, or None when it is absent."""
    out = subprocess.run(
        ['git', 'rev-parse', '--verify', '-q', MERGE_VERIFY_BUILT_AT_REF],
        cwd=repo, capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else None
