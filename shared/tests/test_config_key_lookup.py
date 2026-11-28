"""Tests for shared.config_key_lookup: is a dotted path a key of a config class, and what kind."""

from enum import StrEnum
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from shared.config_key_lookup import (
    ConfigKey,
    NoSuchConfigKey,
    ReloadTier,
    describe_config_key,
)


class _Retention(BaseModel):
    max_age_days: int = 30


class _Archive(BaseModel):
    enabled: bool = True
    retention: _Retention = Field(default_factory=_Retention)


class _Git(BaseModel):
    main_branch: str = 'main'
    spare_warm_lanes: int = 2
    lane_mode: Literal['warm', 'cold'] = 'warm'


class _Quiet(BaseModel):
    knob: int = 0
    other: str = ''


class _Stage(StrEnum):
    OBSERVE = 'observe'
    ENFORCE = 'enforce'


class _Schema(BaseModel):
    max_tasks: int = Field(4, description='How many tasks run at once.')
    host_policy: Literal['prefer_local', 'prefer_remote'] = 'prefer_local'
    maybe_mode: Literal['a', 'b'] | None = None
    tags: list[Literal['x', 'y']] = Field(default_factory=list)
    stage: _Stage = _Stage.OBSERVE
    env: dict[str, str] = Field(default_factory=dict)
    old_knob: int = Field(1, deprecated=True)
    git: _Git = Field(default_factory=_Git)
    archive: _Archive = Field(default_factory=_Archive)
    quiet: _Quiet = Field(default_factory=_Quiet)


_RELOADABLE = frozenset({'host_policy', 'archive.enabled', 'archive.retention', 'git.lane_mode'})


def _describe(path: str) -> ConfigKey | NoSuchConfigKey:
    return describe_config_key(path, _Schema, _RELOADABLE)


def _key(path: str) -> ConfigKey:
    result = _describe(path)
    assert isinstance(result, ConfigKey), result
    return result


class TestKeyFacts:
    def test_plain_leaf(self):
        assert _key('max_tasks') == ConfigKey(
            path='max_tasks',
            type_name='int',
            accepted_values=(),
            reload_tier=ReloadTier.RESTART,
            child_keys=(),
            description='How many tasks run at once.',
            deprecated=False,
        )

    def test_resolves_case_insensitively_to_the_canonical_path(self):
        key = _key('HOST_Policy')
        assert key.path == 'host_policy'
        assert key.accepted_values == ('prefer_local', 'prefer_remote')
        assert key.reload_tier is ReloadTier.GREEN

    def test_literal_type_name_drops_the_typing_prefix(self):
        assert _key('host_policy').type_name == "Literal['prefer_local', 'prefer_remote']"

    @pytest.mark.parametrize(
        ('path', 'expected'),
        [('maybe_mode', ('a', 'b')), ('tags', ('x', 'y'))],
    )
    def test_accepted_values_are_found_through_wrappers(self, path, expected):
        assert _key(path).accepted_values == expected

    def test_an_enum_field_accepts_its_member_values(self):
        assert _key('stage').accepted_values == ('observe', 'enforce')

    def test_deprecated_field(self):
        assert _key('old_knob').deprecated is True

    def test_section_type_name_is_its_model_class(self):
        assert _key('git').type_name == '_Git'


class TestSections:
    def test_section_lists_its_child_keys_in_declaration_order(self):
        assert _key('git').child_keys == ('main_branch', 'spare_warm_lanes', 'lane_mode')

    def test_leaf_has_no_child_keys(self):
        assert _key('git.main_branch').child_keys == ()


class TestReloadTier:
    @pytest.mark.parametrize(
        ('path', 'tier'),
        [
            ('git', ReloadTier.MIXED),
            ('git.main_branch', ReloadTier.RESTART),
            ('git.lane_mode', ReloadTier.GREEN),
            ('archive', ReloadTier.GREEN),
            ('archive.retention', ReloadTier.GREEN),
            ('archive.retention.max_age_days', ReloadTier.GREEN),
            ('quiet', ReloadTier.RESTART),
            ('env', ReloadTier.RESTART),
        ],
    )
    def test_tier(self, path, tier):
        assert _key(path).reload_tier is tier


class TestNotAKey:
    @pytest.mark.parametrize(
        'path',
        ['no_such', 'git.bogus', 'env.FOO', '', 'git.', '.git', 'git..main_branch'],
    )
    def test_returns_no_such_key_carrying_the_queried_path(self, path):
        result = _describe(path)
        assert isinstance(result, NoSuchConfigKey)
        assert result.path == path
