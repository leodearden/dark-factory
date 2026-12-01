"""Tests for shared.vllm_bridge_route: the bridge routing decision and the settings record."""

from __future__ import annotations

import dataclasses

import pytest

from shared.vllm_bridge_route import (
    VLLM_BRIDGE_ENV,
    BridgeSettings,
    bridge_off_env,
    bridge_upstream,
    combine_bridge_settings,
)


class TestBridgeUpstream:

    @pytest.mark.parametrize(
        'env_overrides',
        [None, {}, {'FOO': 'x'}, {'ANTHROPIC_BASE_URL': ''}],
    )
    def test_no_endpoint_url_means_no_bridge(self, env_overrides):
        assert bridge_upstream(env_overrides) is None

    def test_an_endpoint_url_is_bridged_by_default(self):
        assert bridge_upstream({'ANTHROPIC_BASE_URL': 'http://vllm:8000'}) == 'http://vllm:8000'

    def test_an_empty_marker_counts_as_unset(self):
        env = {'ANTHROPIC_BASE_URL': 'http://vllm:8000', VLLM_BRIDGE_ENV: ''}
        assert bridge_upstream(env) == 'http://vllm:8000'

    def test_the_off_marker_sends_the_cli_to_the_endpoint_directly(self):
        env = {'ANTHROPIC_BASE_URL': 'https://api.z.ai/api/anthropic', **bridge_off_env()}
        assert bridge_upstream(env) is None

    def test_the_off_marker_without_an_endpoint_url_is_still_no_bridge(self):
        assert bridge_upstream(bridge_off_env()) is None

    @pytest.mark.parametrize('value', ['on', 'OFF', '0', 'true'])
    def test_a_malformed_marker_beside_a_url_is_refused(self, value):
        env = {'ANTHROPIC_BASE_URL': 'https://x', VLLM_BRIDGE_ENV: value}
        with pytest.raises(ValueError) as excinfo:
            bridge_upstream(env)
        assert 'DF_VLLM_BRIDGE' in str(excinfo.value)
        assert repr(value) in str(excinfo.value)

    @pytest.mark.parametrize('value', ['on', 'OFF', '0', 'true'])
    def test_a_malformed_marker_is_refused_whatever_the_url(self, value):
        with pytest.raises(ValueError) as excinfo:
            bridge_upstream({VLLM_BRIDGE_ENV: value})
        assert 'DF_VLLM_BRIDGE' in str(excinfo.value)
        assert repr(value) in str(excinfo.value)


class TestBridgeOffEnv:

    def test_the_marker_key_and_value(self):
        assert VLLM_BRIDGE_ENV == 'DF_VLLM_BRIDGE'
        assert bridge_off_env() == {VLLM_BRIDGE_ENV: 'off'}

    def test_each_call_returns_a_fresh_dict(self):
        first = bridge_off_env()
        first[VLLM_BRIDGE_ENV] = 'mutated'
        first['EXTRA'] = 'x'
        assert bridge_off_env() == {VLLM_BRIDGE_ENV: 'off'}


class TestBridgeSettings:

    def test_is_frozen(self):
        settings = BridgeSettings(stream_forced_off=True, output_cap=8192)
        field = 'output_cap'
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(settings, field, 1)


class TestCombineBridgeSettings:

    def test_two_unbridged_sides_stay_unbridged(self):
        assert combine_bridge_settings(None, None) is None

    def test_one_bridged_side_is_the_result(self):
        settings = BridgeSettings(stream_forced_off=True, output_cap=8192)
        assert combine_bridge_settings(None, settings) == settings
        assert combine_bridge_settings(settings, None) == settings

    def test_the_lowest_cap_wins(self):
        combined = combine_bridge_settings(
            BridgeSettings(True, 32768), BridgeSettings(True, 8192),
        )
        assert combined == BridgeSettings(True, 8192)

    def test_stream_forced_off_on_either_side_carries(self):
        combined = combine_bridge_settings(
            BridgeSettings(False, 20000), BridgeSettings(True, 30000),
        )
        assert combined == BridgeSettings(True, 20000)
