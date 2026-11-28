"""Tests for `orchestrator describe-config-key`, against the real OrchestratorConfig schema."""

import pytest
from click.testing import CliRunner
from shared.config_key_lookup import ConfigKey, ReloadTier, describe_config_key

from orchestrator.cli import main
from orchestrator.config import RELOADABLE_FIELDS, OrchestratorConfig


def _describe(path: str):
    return CliRunner().invoke(main, ['describe-config-key', path])


def test_a_value_of_a_real_key_is_not_a_key_and_names_its_field():
    result = _describe('prefer_local')
    assert result.exit_code == 1, result.output
    assert 'verify_host_policy' in result.output


def test_a_green_key_reports_its_tier_and_values():
    result = _describe('verify_host_policy')
    assert result.exit_code == 0, result.output
    assert 'green' in result.output
    assert 'prefer_remote' in result.output


def test_a_restart_key_reports_its_tier():
    result = _describe('git.main_branch')
    assert result.exit_code == 0, result.output
    assert 'restart' in result.output


def test_a_mixed_section_lists_its_children():
    result = _describe('git')
    assert result.exit_code == 0, result.output
    assert 'mixed' in result.output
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
