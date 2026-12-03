"""The one reading of "would stamping topic T move this record off another
topic's scroll?" (task 5967).

Every reader asking that calls :func:`is_stamped_with_other_topic`: a record
holds exactly one ``metadata.topic``, so stamping T over any other non-None
value silently removes the record from that topic. A separate stdlib-only leaf,
like :mod:`fused_memory.canonical_marker`, so the stdlib-only
``reconciliation/consolidation_auto.py`` can import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeGuard

__all__ = ['is_stamped_with_other_topic']


def is_stamped_with_other_topic(
    meta: object, topic: str
) -> TypeGuard[Mapping[str, object]]:
    return (
        isinstance(meta, Mapping)
        and meta.get('topic') is not None
        and meta.get('topic') != topic
    )
