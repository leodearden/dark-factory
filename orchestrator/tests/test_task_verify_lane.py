"""Task-verify lanes on the executing host: PRD plans/task-verify-lanes-prd.md §6 rows 1–17."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from orchestrator.config import GitConfig
from orchestrator.verify import VerifyResult
from orchestrator.verify_runner import result_from_dict, result_from_json, result_to_json

_LANE_WIRE_KEYS = ('host_lane', 'host_lane_kept', 'host_lane_note')


def _plain_result(**overrides: object) -> VerifyResult:
    return VerifyResult(
        passed=True, test_output='', lint_output='', type_output='', summary='ok', **overrides,
    )


class TestLaneConfigKeys:
    def test_lanes_are_off_by_default(self) -> None:
        git = GitConfig()
        assert git.task_verify_lanes == 0
        assert git.task_verify_lane_root == ''
        assert git.task_verify_lane_min_free_gib == 0

    @pytest.mark.parametrize('field', ['task_verify_lanes', 'task_verify_lane_min_free_gib'])
    def test_a_negative_count_is_a_load_error(self, field: str) -> None:
        with pytest.raises(ValidationError):
            GitConfig(**{field: -1})

    @pytest.mark.parametrize('root', ['relative/dir', ''])
    def test_a_bad_root_loads_and_is_reported_at_use(self, root: str) -> None:
        git = GitConfig(task_verify_lanes=1, task_verify_lane_root=root)
        assert git.task_verify_lane_root == root


class TestLaneFactsOnTheWire:
    def test_a_result_built_without_lane_facts_carries_the_defaults(self) -> None:
        result = _plain_result()
        assert result.host_lane == ''
        assert result.host_lane_kept is False
        assert result.host_lane_note == ''

    def test_lane_facts_survive_the_wire(self) -> None:
        result = _plain_result(
            host_lane='_task-verify-0', host_lane_kept=True, host_lane_note='lane_recreated',
        )
        assert result_from_json(result_to_json(result)) == result

    def test_a_payload_without_lane_keys_decodes_to_the_defaults(self) -> None:
        payload = json.loads(result_to_json(_plain_result()))
        for key in _LANE_WIRE_KEYS:
            del payload[key]
        decoded = result_from_dict(payload)
        assert (decoded.host_lane, decoded.host_lane_kept, decoded.host_lane_note) == ('', False, '')
