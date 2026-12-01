"""Whether a claude child reaches its ANTHROPIC_BASE_URL through shared.vllm_bridge, and what that bridge did to the requests it fronted."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from shared.secret_env import ENDPOINT_BASE_URL_VAR

__all__ = [
    'VLLM_BRIDGE_ENV',
    'BridgeSettings',
    'bridge_off_env',
    'bridge_upstream',
    'combine_bridge_settings',
]

VLLM_BRIDGE_ENV = 'DF_VLLM_BRIDGE'
_BRIDGE_OFF = 'off'


def bridge_off_env() -> dict[str, str]:
    """The env_overrides entry that declares an endpoint Anthropic-format as-is, so the CLI reaches it directly."""
    return {VLLM_BRIDGE_ENV: _BRIDGE_OFF}


def bridge_upstream(env_overrides: Mapping[str, str] | None) -> str | None:
    """The URL the vLLM bridge must front for these overrides, or None when the CLI goes direct."""
    overrides = env_overrides or {}
    marker = overrides.get(VLLM_BRIDGE_ENV, '')
    if marker not in (_BRIDGE_OFF, ''):
        raise ValueError(f"{VLLM_BRIDGE_ENV}={marker!r}: expected 'off' or unset")
    upstream = overrides.get(ENDPOINT_BASE_URL_VAR)
    if not upstream or marker == _BRIDGE_OFF:
        return None
    return upstream


@dataclass(frozen=True)
class BridgeSettings:
    """What the vLLM bridge did to the /v1/messages requests it fronted."""

    stream_forced_off: bool
    output_cap: int


def combine_bridge_settings(
    a: BridgeSettings | None, b: BridgeSettings | None,
) -> BridgeSettings | None:
    """The settings a reader must assume for a run made of both."""
    if a is None:
        return b
    if b is None:
        return a
    return BridgeSettings(
        stream_forced_off=a.stream_forced_off or b.stream_forced_off,
        output_cap=min(a.output_cap, b.output_cap),
    )
