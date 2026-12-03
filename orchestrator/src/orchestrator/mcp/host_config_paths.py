"""Finds the host configuration paths a plan's prose names (``~/.config``, in
any spelling of home or as ``$XDG_CONFIG_HOME``, and ``/etc``), so plan-tools
can report them to the architect at authoring time. No task lane can write
those paths.

It flags rather than refuses, because prose cannot tell a read from a write.
Rationale: ``docs/task-authoring.md`` §5 "Host-state mutation is
deterministic work".
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    'HOST_CONFIG_PATHS_KEY',
    'HOST_CONFIG_PATHS_NOTE',
    'annotate',
    'host_config_paths',
    'step_findings',
]

HOST_CONFIG_PATHS_KEY = 'host_config_paths'

HOST_CONFIG_PATHS_NOTE = (
    'These paths are host configuration outside every task worktree. '
    'No lane of any normal task can write them: the OS sandbox grants only '
    'orchestrator/src/orchestrator/agents/write_set.py::WriteSet.writable_paths, '
    'and dangerouslyDisableSandbox does not lift it. Naming one is fine, as a '
    'read or as an edit to an in-repo template that is later installed there, '
    'but a step that WRITES one cannot be implemented. Keep the in-repo half '
    '(template edits, tests) in this task and file the host write as a '
    'follow-up via submit_task, shaped as docs/task-authoring.md §5 '
    '"Host-state mutation is deterministic work", "Filing the host half" '
    'describes. Do not route the write through systemd-run --user: it escapes '
    'the sandbox and is not a sanctioned route. Only ~/.config and /etc paths '
    'are checked.'
)

_DELIMITERS = r'\s`\'"()<>\[\]{},;|*'
_TRAILING_PUNCTUATION = '.:!?'

_HOME = rf'(?:~|\$HOME|\$\{{HOME\}}|"\$HOME"|"\$\{{HOME\}}"|/home/[^{_DELIMITERS}/]+)'
_XDG_CONFIG_HOME = r'(?:\$XDG_CONFIG_HOME|\$\{XDG_CONFIG_HOME\}|"\$XDG_CONFIG_HOME"|"\$\{XDG_CONFIG_HOME\}")'
_REST = rf'/[^{_DELIMITERS}]*'

_HOST_CONFIG_TOKEN = re.compile(
    rf'(?<![\w.~/}}])'
    rf'(?:(?:{_HOME}/\.config|/etc)(?:{_REST})?|{_XDG_CONFIG_HOME}{_REST})'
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


def step_findings(entries: Iterable[object]) -> dict[str, list[str]]:
    """Step or prerequisite id -> the host configuration paths its
    description names."""
    findings: dict[str, list[str]] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('description'), str):
            continue
        paths = host_config_paths(entry['description'])
        if paths:
            findings[str(entry.get('id'))] = list(paths)
    return findings


def annotate(response: dict[str, Any], findings: Mapping[str, list[str]]) -> dict[str, Any]:
    """Attach *findings* to a plan-tools *response*; the key is absent when
    there are none."""
    if findings:
        response[HOST_CONFIG_PATHS_KEY] = {'paths': dict(findings), 'note': HOST_CONFIG_PATHS_NOTE}
    return response
