"""Routing experiment 2's task-metadata keys: written by the fused-memory curator, read by the experiment readout.

Contract: plans/routing-experiment-substrate-prd.md §"Experiment 2: the curator hint (ε)".
"""
from __future__ import annotations

from typing import Final

__all__ = ['ARM_KEY_METADATA_KEY', 'COMPLEXITY_HINT_METADATA_KEY']

COMPLEXITY_HINT_METADATA_KEY: Final = 'x_curator_complexity_hint'
ARM_KEY_METADATA_KEY: Final = 'x_routing_exp2_arm_key'
