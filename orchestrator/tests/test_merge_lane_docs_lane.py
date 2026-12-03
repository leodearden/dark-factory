"""The docs merge lane: a docs-only request is picked after high and before normal (task 10996).

The queue, not the submitter, places a request in the docs lane. These tests drive the
public doors: the lane vocabulary, the metadata normaliser, and the intake chokepoint.
"""
from __future__ import annotations

import logging
import typing

from orchestrator.merge_lane import intake, types, worker


class TestLaneVocabulary:
    def test_merge_lanes_are_in_pick_order_with_docs_between_high_and_normal(self):
        assert intake.MERGE_LANES == ('high', 'docs', 'normal')

    def test_submitter_lanes_are_the_lanes_a_caller_may_name(self):
        assert intake.SUBMITTER_LANES == ('high', 'normal')
        assert all(lane in intake.MERGE_LANES for lane in intake.SUBMITTER_LANES)

    def test_the_lane_type_and_the_runtime_tuple_are_one_vocabulary(self):
        assert set(typing.get_args(types.MergeLane)) == set(intake.MERGE_LANES)

    def test_normalize_lane_keeps_docs_and_maps_unknown_to_normal(self):
        assert intake.normalize_lane('docs') == 'docs'
        assert intake.normalize_lane('bogus') == 'normal'


class TestMetadataCannotNameTheDocsLane:
    def test_metadata_docs_is_refused_with_a_warning_and_reads_as_normal(self, caplog):
        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            lane = worker.lane_for_task_metadata({'merge_lane': 'docs'})
        assert lane == 'normal'
        assert any(
            record.levelno == logging.WARNING and 'queue assigns' in record.getMessage()
            for record in caplog.records
        )

    def test_metadata_high_is_still_honoured_without_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger='orchestrator.merge_lane'):
            lane = worker.lane_for_task_metadata({'merge_lane': 'high'})
        assert lane == 'high'
        assert not caplog.records
