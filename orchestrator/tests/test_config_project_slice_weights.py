"""The project slice's CPU weights: the slice's own (cross-project split) and
its orchestrator service's (beside the verify scopes), task 9984.

Fixtures are kept MODULE-LOCAL (not conftest.py): a conftest.py edit trips
verify.py's has_conftest and widens the merge-time verify to the whole
owning-package suite.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.config import OrchestratorConfig, diff_config

LEAVES = ['cpu_weight', 'service_cpu_weight']


@pytest.mark.usefixtures('code_default_config')
def test_defaults_on_bare_config():
    cfg = OrchestratorConfig()
    assert cfg.project_slice.cpu_weight == 100
    assert cfg.project_slice.service_cpu_weight == 33


@pytest.mark.parametrize('leaf', LEAVES)
@pytest.mark.parametrize('bad_value', [0, -1, 10001])
def test_out_of_cgroup_cpu_weight_range_rejected(leaf, bad_value):
    with pytest.raises(ValidationError):
        OrchestratorConfig.model_validate({'project_slice': {leaf: bad_value}})


@pytest.mark.parametrize('leaf', LEAVES)
@pytest.mark.parametrize('good_value', [1, 10000])
def test_range_endpoints_accepted(leaf, good_value):
    cfg = OrchestratorConfig.model_validate({'project_slice': {leaf: good_value}})
    assert getattr(cfg.project_slice, leaf) == good_value


@pytest.mark.usefixtures('code_default_config')
@pytest.mark.parametrize('leaf', LEAVES)
def test_weight_edit_requires_a_restart(leaf):
    """The daemon applies both weights only at startup."""
    diff = diff_config(
        OrchestratorConfig.model_validate({'project_slice': {leaf: 50}}),
        OrchestratorConfig.model_validate({'project_slice': {leaf: 60}}),
    )
    assert f'project_slice.{leaf}' in diff.restart_required
    assert f'project_slice.{leaf}' not in diff.applied_candidates
