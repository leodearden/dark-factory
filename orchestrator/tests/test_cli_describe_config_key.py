"""Tests for `orchestrator describe-config-key`, against the real OrchestratorConfig schema."""

from typing import TypeVar

import pytest
import yaml
from click.testing import CliRunner
from pydantic import BaseModel, ValidationError
from shared.config_key_lookup import ConfigKey, IfSet, ReloadTier, describe_config_key

from orchestrator.cli import main
from orchestrator.config import RELOADABLE_FIELDS, OrchestratorConfig, diff_config

_Model = TypeVar('_Model', bound=BaseModel)


def _describe(path: str):
    return CliRunner().invoke(main, ['describe-config-key', path])


def _reload_tier_line(output: str) -> str:
    (line,) = (line for line in output.splitlines() if line.startswith('  reload tier: '))
    return line


def test_a_value_of_a_real_key_is_not_a_key_and_names_its_field():
    result = _describe('prefer_local')
    assert result.exit_code == 1, result.output
    assert 'verify_host_policy' in result.output


def test_a_green_key_reports_its_tier_and_values():
    result = _describe('verify_host_policy')
    assert result.exit_code == 0, result.output
    assert _reload_tier_line(result.output).startswith('  reload tier: green ')
    assert 'prefer_remote' in result.output


def test_a_restart_key_reports_its_tier():
    result = _describe('git.main_branch')
    assert result.exit_code == 0, result.output
    assert _reload_tier_line(result.output).startswith('  reload tier: restart ')


def test_a_mixed_section_lists_its_children():
    result = _describe('git')
    assert result.exit_code == 0, result.output
    assert _reload_tier_line(result.output).startswith('  reload tier: mixed ')
    assert 'spare_warm_lanes' in result.output


def test_a_misplaced_key_names_its_real_home():
    result = _describe('spare_warm_lanes')
    assert result.exit_code == 1, result.output
    assert 'git.spare_warm_lanes' in result.output


@pytest.mark.parametrize(
    ('path', 'declared'),
    [('VERIFY_HOST_POLICY', 'verify_host_policy'), ('Git.main_branch', 'git.main_branch')],
)
def test_a_case_variant_is_not_a_key_and_names_the_declared_spelling(path, declared):
    result = _describe(path)
    assert result.exit_code == 1, result.output
    assert declared in result.output


def test_a_case_variant_in_a_forbid_section_says_it_fails_validation():
    result = _describe('verify_cache.TASK_MODE')
    assert result.exit_code == 1, result.output
    assert 'verify_cache.task_mode' in result.output
    assert 'validation' in result.output


@pytest.mark.usefixtures('code_default_config')
def test_needs_no_project_config():
    result = _describe('verify_host_policy')
    assert result.exit_code == 0, result.output


def test_never_reads_the_project_config(monkeypatch, tmp_path):
    broken = tmp_path / 'dark-factory-orchestrator.yaml'
    broken.write_text('max_concurrent_tasks: [not, an, int]\n')
    monkeypatch.setenv('ORCH_CONFIG_PATH', str(broken))
    result = _describe('verify_host_policy')
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize('path', sorted(RELOADABLE_FIELDS))
def test_every_reloadable_path_is_a_green_key(path):
    result = describe_config_key(path, OrchestratorConfig, RELOADABLE_FIELDS)
    assert isinstance(result, ConfigKey), result
    assert result.reload_tier is ReloadTier.GREEN


@pytest.mark.usefixtures('code_default_config')
def test_nothing_a_reload_leaves_for_a_restart_is_called_green():
    live = OrchestratorConfig()
    diff = diff_config(live, _every_leaf_changed(live))
    assert RELOADABLE_FIELDS - diff.applied_candidates.keys() == set()
    called_green = [
        path
        for path in diff.restart_required
        if _reload_tier_of(path) is not ReloadTier.RESTART
    ]
    assert called_green == []


def _reload_tier_of(path: str) -> ReloadTier:
    described = describe_config_key(path, OrchestratorConfig, RELOADABLE_FIELDS)
    assert isinstance(described, ConfigKey), described
    return described.reload_tier


def _every_leaf_changed(model: _Model) -> _Model:
    changes = {}
    for name in type(model).model_fields:
        value = model.__dict__[name]
        changes[name] = _every_leaf_changed(value) if isinstance(value, BaseModel) else object()
    return model.model_copy(update=changes)


_TOOK_EFFECT = 'took effect'


@pytest.mark.parametrize(
    ('path', 'value'),
    [
        ('idle_poll_secs', 7.5),
        ('IDLE_POLL_SECS', 7.5),
        ('verify_cache.task_mode', 'log'),
        ('verify_cache.TASK_MODE', 'log'),
        ('VERIFY_CACHE.task_mode', 'log'),
        ('spare_warm_lanes', 3),
    ],
)
def test_what_it_says_a_config_file_does_is_what_loading_one_does(path, value, monkeypatch, tmp_path):
    described = describe_config_key(path, OrchestratorConfig, RELOADABLE_FIELDS)
    said = _TOOK_EFFECT if isinstance(described, ConfigKey) else described.if_set
    assert _what_loading_does(path, value, monkeypatch, tmp_path) == said


def _what_loading_does(path, value, monkeypatch, tmp_path) -> IfSet | str:
    *holder, name = path.split('.')
    without_name = _load(_nested(holder, {}), tmp_path / 'without.yaml', monkeypatch)
    try:
        with_name = _load(_nested(holder, {name: value}), tmp_path / 'with.yaml', monkeypatch)
    except ValidationError:
        return IfSet.REJECTED
    return IfSet.IGNORED if with_name == without_name else _TOOK_EFFECT


def _nested(segments: list[str], leaf: object) -> object:
    for segment in reversed(segments):
        leaf = {segment: leaf}
    return leaf


def _load(data: object, config_file, monkeypatch) -> OrchestratorConfig:
    config_file.write_text(yaml.safe_dump(data))
    monkeypatch.setenv('ORCH_CONFIG_PATH', str(config_file))
    return OrchestratorConfig()
