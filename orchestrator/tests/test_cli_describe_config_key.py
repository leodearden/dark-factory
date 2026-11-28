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


def test_needs_no_project_config(monkeypatch):
    monkeypatch.delenv('ORCH_CONFIG_PATH', raising=False)
    result = _describe('verify_host_policy')
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize('path', sorted(RELOADABLE_FIELDS))
def test_every_reloadable_path_is_a_green_key(path):
    result = describe_config_key(path, OrchestratorConfig, RELOADABLE_FIELDS)
    assert isinstance(result, ConfigKey), result
    assert result.reload_tier is ReloadTier.GREEN
