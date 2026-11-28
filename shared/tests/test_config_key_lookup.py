"""Tests for shared.config_key_lookup: is a dotted path a key of a config class, and what kind."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shared.config_key_lookup import (
    ConfigKey,
    IfSet,
    NoSuchConfigKey,
    ReloadTier,
    describe_config_key,
    render_config_key_lookup,
)


class _Retention(BaseModel):
    max_age_days: int = 30


class _Archive(BaseModel):
    enabled: bool = True
    retention: _Retention = Field(default_factory=_Retention)


class _Lanes(BaseModel):
    main_branch: str = 'main'
    spare_warm_lanes: int = 2
    lane_mode: Literal['warm', 'cold'] = 'warm'


class _Quiet(BaseModel):
    knob: int = 0
    enabled: bool = False


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')
    level: int = 0


class _Loose(BaseModel):
    model_config = ConfigDict(extra='allow')
    level: int = 0


class _Stage(StrEnum):
    OBSERVE = 'observe'
    ENFORCE = 'enforce'


class _Role(StrEnum):
    ARCHITECT = 'architect'
    REVIEWER = 'reviewer'


class _Row(BaseModel):
    model_config = ConfigDict(extra='allow')
    model: str = 'opus'
    effort: Literal['low', 'high'] = 'low'


class _Schema(BaseModel):
    max_tasks: int = Field(4, description='How many tasks run at once.')
    host_policy: Literal['prefer_local', 'prefer_remote'] = 'prefer_local'
    maybe_mode: Literal['a', 'b'] | None = None
    tags: list[Literal['x', 'y']] = Field(default_factory=list)
    stage: _Stage = _Stage.OBSERVE
    env: dict[str, str] = Field(default_factory=dict)
    old_knob: int = Field(1, deprecated=True)
    lanes: _Lanes = Field(default_factory=_Lanes)
    archive: _Archive = Field(default_factory=_Archive)
    quiet: _Quiet = Field(default_factory=_Quiet)
    strict: _Strict = Field(default_factory=_Strict)
    loose: _Loose = Field(default_factory=_Loose)
    roles: Mapping[_Role, _Row] = Field(default_factory=dict)


_RELOADABLE = frozenset(
    {'host_policy', 'archive.enabled', 'archive.retention', 'lanes.lane_mode', 'roles.reviewer'}
)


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
        assert _key('lanes').type_name == '_Lanes'


class TestSections:
    def test_section_lists_its_child_keys_in_declaration_order(self):
        assert _key('lanes').child_keys == ('main_branch', 'spare_warm_lanes', 'lane_mode')

    def test_leaf_has_no_child_keys(self):
        assert _key('lanes.main_branch').child_keys == ()


class TestTableSections:
    def test_a_table_lists_its_rows_as_child_keys_and_accepts_no_values(self):
        table = _key('roles')
        assert table.child_keys == ('architect', 'reviewer')
        assert table.accepted_values == ()

    def test_a_row_is_a_section_of_the_row_model(self):
        assert _key('roles.architect') == ConfigKey(
            path='roles.architect',
            type_name='_Row',
            accepted_values=(),
            reload_tier=ReloadTier.RESTART,
            child_keys=('model', 'effort'),
            description=None,
            deprecated=False,
        )

    def test_a_row_field_is_a_key(self):
        assert _key('roles.architect.effort').accepted_values == ('low', 'high')

    def test_a_row_name_is_not_a_value_but_has_a_home(self):
        missing = _missing('architect')
        assert missing.value_of == ()
        assert missing.same_name_at == ('roles.architect',)

    def test_a_name_under_a_row_has_the_row_as_parent(self):
        assert _missing('roles.architect.bogus').nearest_parent == 'roles.architect'

    def test_a_case_variant_row_names_its_declared_spelling(self):
        missing = _missing('roles.ARCHITECT')
        assert missing.declared_spelling == 'roles.architect'
        assert missing.if_set is IfSet.REJECTED


class TestReloadTier:
    @pytest.mark.parametrize(
        ('path', 'tier'),
        [
            ('lanes', ReloadTier.MIXED),
            ('lanes.main_branch', ReloadTier.RESTART),
            ('lanes.lane_mode', ReloadTier.GREEN),
            ('archive', ReloadTier.GREEN),
            ('archive.retention', ReloadTier.GREEN),
            ('archive.retention.max_age_days', ReloadTier.GREEN),
            ('quiet', ReloadTier.RESTART),
            ('env', ReloadTier.RESTART),
            ('roles', ReloadTier.MIXED),
            ('roles.architect', ReloadTier.RESTART),
            ('roles.reviewer', ReloadTier.GREEN),
            ('roles.reviewer.effort', ReloadTier.GREEN),
        ],
    )
    def test_tier(self, path, tier):
        assert _key(path).reload_tier is tier


class TestNotAKey:
    @pytest.mark.parametrize(
        'path',
        ['no_such', 'lanes.bogus', 'env.FOO', '', 'lanes.', '.lanes', 'lanes..main_branch'],
    )
    def test_returns_no_such_key_carrying_the_queried_path(self, path):
        result = _describe(path)
        assert isinstance(result, NoSuchConfigKey)
        assert result.path == path


def _missing(path: str) -> NoSuchConfigKey:
    result = _describe(path)
    assert isinstance(result, NoSuchConfigKey), result
    return result


class TestNotAKeyHints:
    def test_a_value_of_a_field_names_that_field(self):
        missing = _missing('prefer_local')
        assert missing.value_of == ('host_policy',)
        assert missing.same_name_at == ()
        assert missing.nearest_parent is None

    @pytest.mark.parametrize(
        ('path', 'fields'),
        [
            ('a', ('maybe_mode',)),
            ('x', ('tags',)),
            ('observe', ('stage',)),
            ('PREFER_LOCAL', ('host_policy',)),
            ('lanes.prefer_local', ('host_policy',)),
        ],
    )
    def test_value_matching_sees_through_wrappers_and_case(self, path, fields):
        assert _missing(path).value_of == fields

    def test_a_misplaced_key_names_its_real_home(self):
        assert _missing('spare_warm_lanes').same_name_at == ('lanes.spare_warm_lanes',)

    def test_a_name_with_several_homes_lists_every_one(self):
        assert _missing('enabled').same_name_at == ('archive.enabled', 'quiet.enabled')
        assert _missing('Lanes.Enabled').same_name_at == ('archive.enabled', 'quiet.enabled')
        assert _missing('Lanes.Enabled').declared_spelling is None

    @pytest.mark.parametrize(
        ('path', 'parent'),
        [
            ('lanes.bogus', 'lanes'),
            ('env.FOO', 'env'),
            ('archive.retention.nope', 'archive.retention'),
            ('archive.retention.max_age_days.deeper', 'archive.retention.max_age_days'),
            ('lanes..main_branch', 'lanes'),
        ],
    )
    def test_nearest_parent_is_the_longest_prefix_that_resolves(self, path, parent):
        assert _missing(path).nearest_parent == parent

    def test_a_wholly_absent_name_has_no_hints(self):
        missing = _missing('totally_absent')
        hints = (missing.value_of, missing.same_name_at, missing.nearest_parent, missing.declared_spelling)
        assert hints == ((), (), None, None)


class TestCaseVariants:
    def test_a_case_variant_of_a_top_level_key_names_its_declared_spelling(self):
        missing = _missing('HOST_Policy')
        assert missing.declared_spelling == 'host_policy'
        assert missing.same_name_at == ()
        assert missing.nearest_parent is None
        assert missing.if_set is IfSet.IGNORED

    def test_a_case_variant_under_a_section_keeps_the_section_as_parent(self):
        missing = _missing('lanes.Main_Branch')
        assert missing.declared_spelling == 'lanes.main_branch'
        assert missing.nearest_parent == 'lanes'
        assert missing.if_set is IfSet.IGNORED

    def test_a_forbid_section_rejects_a_case_variant(self):
        missing = _missing('strict.LEVEL')
        assert missing.declared_spelling == 'strict.level'
        assert missing.if_set is IfSet.REJECTED

    def test_a_case_variant_prefix_is_not_a_parent(self):
        missing = _missing('LANES.main_branch')
        assert missing.declared_spelling == 'lanes.main_branch'
        assert missing.nearest_parent is None

    def test_a_case_variant_section_follows_the_top_level_extra_policy(self):
        assert _missing('STRICT.bogus').if_set is IfSet.IGNORED


class TestWhatSettingAnUndeclaredNameDoes:
    @pytest.mark.parametrize(
        ('path', 'if_set'),
        [
            ('totally_absent', IfSet.IGNORED),
            ('lanes.bogus', IfSet.IGNORED),
            ('lanes.bogus.deeper', IfSet.IGNORED),
            ('strict.bogus', IfSet.REJECTED),
            ('loose.bogus', IfSet.KEPT_AS_EXTRA),
            ('env.FOO', IfSet.INSIDE_A_VALUE),
            ('lanes.main_branch.x', IfSet.INSIDE_A_VALUE),
            ('roles.bogus', IfSet.REJECTED),
            ('roles.architect.bogus', IfSet.KEPT_AS_EXTRA),
            ('roles.architect.model.x', IfSet.INSIDE_A_VALUE),
        ],
    )
    def test_follows_the_extra_policy_of_the_model_that_would_hold_it(self, path, if_set):
        assert _missing(path).if_set is if_set

    @pytest.mark.parametrize(
        ('path', 'value'),
        [
            ('totally_absent', 1),
            ('lanes.bogus', 1),
            ('lanes.bogus.deeper', 1),
            ('lanes.Main_Branch', 'trunk'),
            ('STRICT.bogus', 1),
            ('strict.bogus', 1),
            ('strict.LEVEL', 1),
            ('loose.bogus', 1),
            ('roles.bogus', {}),
            ('roles.ARCHITECT', {}),
            ('roles.architect.bogus', 1),
        ],
    )
    def test_is_what_validating_the_schema_does(self, path, value):
        assert _missing(path).if_set is _what_validating_does(path, value)


def _nested(segments: list[str], leaf: object) -> object:
    for segment in reversed(segments):
        leaf = {segment: leaf}
    return leaf


def _what_validating_does(path: str, value: object) -> IfSet:
    *holder, name = path.split('.')
    try:
        with_name = _Schema.model_validate(_nested(holder, {name: value}))
    except ValidationError:
        return IfSet.REJECTED
    without_name = _Schema.model_validate(_nested(holder, {}))
    return IfSet.IGNORED if with_name == without_name else IfSet.KEPT_AS_EXTRA


def _rendered(path: str) -> str:
    return render_config_key_lookup(_describe(path))


def _reload_tier_line(rendered: str) -> str:
    (line,) = (line for line in rendered.splitlines() if line.startswith('  reload tier: '))
    return line


class TestRendering:
    def test_a_green_key_shows_its_type_tier_and_values(self):
        rendered = _rendered('host_policy')
        assert _reload_tier_line(rendered).startswith('  reload tier: green ')
        for fact in ('host_policy', 'Literal', 'prefer_local', 'prefer_remote'):
            assert fact in rendered

    def test_a_restart_key_shows_its_description(self):
        rendered = _rendered('max_tasks')
        assert _reload_tier_line(rendered).startswith('  reload tier: restart ')
        assert 'How many tasks run at once.' in rendered

    def test_a_mixed_section_lists_its_children(self):
        rendered = _rendered('lanes')
        assert _reload_tier_line(rendered).startswith('  reload tier: mixed ')
        for fact in ('main_branch', 'spare_warm_lanes', 'lane_mode'):
            assert fact in rendered

    def test_a_deprecated_key_says_so(self):
        assert 'deprecated' in _rendered('old_knob').lower()

    def test_a_value_says_it_is_not_a_key_and_names_its_field(self):
        rendered = _rendered('prefer_local')
        assert 'prefer_local' in rendered
        assert 'not' in rendered.lower()
        assert 'host_policy' in rendered

    def test_a_misplaced_key_names_its_real_home(self):
        assert 'lanes.spare_warm_lanes' in _rendered('spare_warm_lanes')

    def test_a_typo_under_a_section_names_the_section(self):
        hint_lines = _rendered('lanes.bogus').splitlines()[1:]
        assert any('lanes' in line for line in hint_lines)

    def test_a_case_variant_names_the_declared_spelling(self):
        rendered = _rendered('HOST_Policy')
        assert 'not' in rendered.splitlines()[0].lower()
        assert 'host_policy' in rendered

    def test_a_wholly_absent_name_is_one_statement_with_no_hints(self):
        lines = _rendered('totally_absent').strip().splitlines()
        assert len(lines) == 1
        assert 'totally_absent' in lines[0]
        assert 'not' in lines[0].lower()


class TestRenderingWhatSettingDoes:
    def test_an_ignored_name_says_it_is_silently_ignored(self):
        assert 'silently ignored' in _rendered('totally_absent')

    def test_a_forbidden_name_says_it_fails_validation(self):
        rendered = _rendered('strict.bogus')
        assert 'validation' in rendered
        assert 'silently ignored' not in rendered

    def test_a_name_inside_a_data_field_names_that_field_and_is_not_ignored(self):
        first_line = _rendered('env.FOO').splitlines()[0]
        assert 'env' in first_line.removeprefix('env.FOO')
        assert 'silently ignored' not in first_line
