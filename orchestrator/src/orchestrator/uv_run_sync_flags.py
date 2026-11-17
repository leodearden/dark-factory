"""Set uv run's sync-selection flags aside around a structured command rewrite.

``verify_cmd.VerifyCmd`` models only ``--project`` and ``--directory`` on a
``uv run`` wrapper, so a command carrying ``--extra``, ``--locked`` or another
sync flag parses OPAQUE and no structured mutator can act on it. Peeling those
flags off yields a core the parser does understand; ``PeeledUvRun.restore``
puts them back after the rewrite.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass

from orchestrator.verify_cmd import parse_config_command

_VALUE_SYNC_FLAGS = frozenset({'--extra', '--group', '--only-group', '--no-group', '--no-extra'})
_BARE_SYNC_FLAGS = frozenset({
    '--all-extras',
    '--all-groups',
    '--locked',
    '--frozen',
    '--no-dev',
    '--only-dev',
    '--no-default-groups',
    '--no-sync',
    '--exact',
})
_KEPT_VALUE_FLAGS = frozenset({'--project', '--directory'})
_UV_RUN = ['uv', 'run']


@dataclass(frozen=True)
class PeeledUvRun:
    """A ``uv run`` command split into a parseable core and its sync flags."""

    core: str
    sync_flags: tuple[str, ...]

    def restore(self, rewritten: str) -> str:
        """Re-insert ``sync_flags`` right after the leading ``uv run`` of *rewritten*."""
        if not self.sync_flags:
            return rewritten
        tokens = shlex.split(rewritten)
        if tokens[:2] != _UV_RUN:
            raise ValueError(
                f'cannot restore uv sync flags {self.sync_flags!r}: '
                f'rewritten command {rewritten!r} does not start with `uv run`'
            )
        return shlex.join([*_UV_RUN, *self.sync_flags, *tokens[2:]])


def _is_value_flag_with_inline_value(token: str) -> bool:
    flag, sep, _ = token.partition('=')
    return bool(sep) and flag in _VALUE_SYNC_FLAGS


def peel_uv_run_sync_flags(raw: str) -> PeeledUvRun:
    """Peel *raw*'s uv sync flags when what remains is one structured command.

    The identity ``PeeledUvRun(raw, ())`` when *raw* is not a ``uv run``
    command, carries no sync flag before its tool head, or would still not
    parse structured once the flags are gone (a chain, an unrecognised tool).
    """
    identity = PeeledUvRun(core=raw, sync_flags=())
    try:
        tokens = shlex.split(raw)
    except ValueError:
        return identity
    if tokens[:2] != _UV_RUN:
        return identity

    peeled: list[str] = []
    kept: list[str] = []
    idx = 2
    while idx < len(tokens):
        token = tokens[idx]
        has_value = idx + 1 < len(tokens)
        if token in _VALUE_SYNC_FLAGS and has_value:
            peeled.extend(tokens[idx : idx + 2])
            idx += 2
        elif token in _BARE_SYNC_FLAGS or _is_value_flag_with_inline_value(token):
            peeled.append(token)
            idx += 1
        elif token in _KEPT_VALUE_FLAGS and has_value:
            kept.extend(tokens[idx : idx + 2])
            idx += 2
        else:
            break

    if not peeled:
        return identity
    core = shlex.join([*_UV_RUN, *kept, *tokens[idx:]])
    if parse_config_command(core).raw is not None:
        return identity
    return PeeledUvRun(core=core, sync_flags=tuple(peeled))
