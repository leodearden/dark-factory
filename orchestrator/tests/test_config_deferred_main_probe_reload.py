"""``deferred_main_probe_max_concurrent``: its default, its >= 1 invariant and
its green reload tier (design: plans/verify-oversubscription-control-prd.md §10).

Configs are constructed directly under ``code_default_config``, so no
operational yaml leaks in. Fixtures stay module-local, for the reason
test_config_verify_admission_reload.py gives: a conftest.py edit widens the
merge-time verify to the full owning-package suite.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.config import RELOADABLE_FIELDS, OrchestratorConfig, diff_config


@pytest.mark.usefixtures("code_default_config")
class TestDeferredMainProbeLimitField:
    def test_defaults_to_one_probe_at_a_time(self):
        assert OrchestratorConfig().deferred_main_probe_max_concurrent == 1

    def test_zero_is_rejected(self):
        with pytest.raises(ValidationError, match='deferred_main_probe_max_concurrent'):
            OrchestratorConfig(deferred_main_probe_max_concurrent=0)


class TestDeferredMainProbeLimitReloadDisposition:
    def test_field_is_reloadable(self):
        assert 'deferred_main_probe_max_concurrent' in RELOADABLE_FIELDS

    @pytest.mark.usefixtures("code_default_config")
    def test_edit_lands_in_applied_candidates_not_restart_required(self):
        live = OrchestratorConfig(deferred_main_probe_max_concurrent=1)
        fresh = OrchestratorConfig(deferred_main_probe_max_concurrent=3)
        diff = diff_config(live, fresh)
        assert diff.applied_candidates == {
            'deferred_main_probe_max_concurrent': {'old': 1, 'new': 3},
        }
        assert diff.restart_required == {}
