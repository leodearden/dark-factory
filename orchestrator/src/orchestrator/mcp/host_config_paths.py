"""Finds the host configuration paths a plan's prose names (``~/.config``, in
any spelling of home, and ``/etc``), so plan-tools can report them to the
architect at authoring time. No task lane can write those paths.

It flags rather than refuses, because prose cannot tell a read from a write.
Rationale: ``docs/task-authoring.md`` §5 "Host-state mutation is
deterministic work".
"""
from __future__ import annotations

import re

__all__ = ['host_config_paths']

_DELIMITERS = r'\s`\'"()<>\[\]{},;|*'
_TRAILING_PUNCTUATION = '.:!?'

_HOST_CONFIG_TOKEN = re.compile(
    rf'(?<![\w.~/}}])'
    rf'(?:(?:~|\$HOME|\$\{{HOME\}}|/home/[^{_DELIMITERS}/]+)/\.config|/etc)'
    rf'(?:/[^{_DELIMITERS}]*)?'
    rf'(?=[{re.escape(_TRAILING_PUNCTUATION)}]*(?:[{_DELIMITERS}]|$))'
)


def host_config_paths(text: str) -> tuple[str, ...]:
    """The host configuration paths *text* names, as written, deduped in
    first-seen order."""
    found = (
        match.group().rstrip(_TRAILING_PUNCTUATION)
        for match in _HOST_CONFIG_TOKEN.finditer(text)
    )
    return tuple(dict.fromkeys(found))
