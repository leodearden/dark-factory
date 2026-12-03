"""Offline-lane command names: the record-key slug and the reserved legacy leg names."""

from __future__ import annotations

import re

# Underscored because the slug alphabet cannot produce '_', so no slug is a legacy key.
LEGACY_NUMERIC_COMMAND = 'legacy_numeric'
LEGACY_INFRA_COMMAND = 'legacy_infra'
LEGACY_COMMANDS: frozenset[str] = frozenset({LEGACY_NUMERIC_COMMAND, LEGACY_INFRA_COMMAND})


def name_slug(name: str) -> str:
    """*name* lowercased, each run outside [a-z0-9] one hyphen, ends trimmed; '' when nothing survives."""
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def command_key(name: str) -> str:
    """The directory and sentinel-id slug of a command name; legacy names pass through."""
    if name in LEGACY_COMMANDS:
        return name
    return name_slug(name) or 'command'
