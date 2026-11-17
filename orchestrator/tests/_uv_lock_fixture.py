"""A minimal valid ``uv.lock`` text, for tests that decide on which packages a lock lists."""

from __future__ import annotations


def minimal_uv_lock(*names: str) -> str:
    """A uv.lock listing one ``[[package]]`` per *names*, in uv's own ``name = "..."`` spelling."""
    packages = ''.join(f'\n[[package]]\nname = "{name}"\nversion = "1.0.0"\n' for name in names)
    return f'version = 1\n{packages}'
