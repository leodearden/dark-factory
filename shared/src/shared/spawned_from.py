"""Which parent task a stored ``metadata.spawned_from`` names.

The live store holds str, int and dict values under that key; only the first
two name a task. :func:`spawned_from_id` is the one reading of them.
"""

from __future__ import annotations

__all__ = ['spawned_from_id']


def spawned_from_id(value: object) -> str | None:
    """The parent id *value* names as stripped text, or ``None`` when it names none.

    A str is stripped (empty names none) and an int that is not a bool is
    rendered as text; every other value, a bool or a dict included, names none.
    """
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return None
