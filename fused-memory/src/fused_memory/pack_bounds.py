"""The packing sweep's hard bounds: plans/followup-packing-sweep-prd.md decision 6.

The candidate-pack generator enforces them; ``PackSweepConfig`` may tighten them, never loosen
them. Both import them from this leaf, which imports nothing of fused-memory's, so the config
layer stays below the middleware it configures.
"""

from __future__ import annotations

from typing import Final

from shared.followup_items import MAX_FOLLOWUP_ITEMS

__all__ = ['PACK_MAX_ITEMS', 'PACK_MAX_UNION_KEYS']

PACK_MAX_ITEMS: Final = MAX_FOLLOWUP_ITEMS
PACK_MAX_UNION_KEYS: Final = 15
