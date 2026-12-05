"""Tests for :mod:`fused_memory.topic_marker` — the ONE reading of "would
stamping topic T move this record off another topic's scroll?" (task 5967).

The curator's retain arm and the automatic consolidation executor ask the
same question.  These tests pin the predicate's verdicts and that the leaf
stays import-light enough for the stdlib-only
``reconciliation/consolidation_auto.py`` to call it.
"""

import sys
import types

import pytest
from df_pytest_child_env import workspace_child_env
from shared.testing_own_time import run_on_own_time

from fused_memory.topic_marker import is_stamped_with_other_topic

pytestmark = pytest.mark.medium

TOPIC = 'topic-a'

_IMPORT_PROBE_BUDGET_S = 120.0

_TOPIC_CASES: list[tuple[object, bool, str]] = [
    ({'topic': 'topic-b'}, True, 'stamped with another topic'),
    ({'topic': 'topic-b', 'canonical': True}, True, 'other keys do not matter'),
    (types.MappingProxyType({'topic': 'topic-b'}), True, 'any Mapping, not only dict'),
    ({'topic': ''}, True, 'an empty string is a non-None value that is not T'),
    ({'topic': 123}, True, 'a non-str value that is not T'),
    ({'topic': [TOPIC]}, True, 'a container holding T is not T'),
    ({'topic': TOPIC}, False, 'already in this topic'),
    ({}, False, 'key absent'),
    ({'topic': None}, False, 'null value'),
    (None, False, 'no metadata at all'),
    ('topic-b', False, 'a string is not a metadata mapping'),
    ([('topic', 'topic-b')], False, 'pairs are not a Mapping'),
    (1, False, 'an int is not a metadata mapping'),
]


class TestTopicMarkerPredicate:
    @pytest.mark.parametrize(('meta', 'expected', 'why'), _TOPIC_CASES)
    def test_predicate_verdicts(self, meta, expected, why):
        assert is_stamped_with_other_topic(meta, TOPIC) is expected, f'{meta!r}: {why}'


class TestImportLight:
    def test_module_is_import_light(self):
        """Probed in a FRESH interpreter, so modules this test process has
        already loaded cannot make the check pass vacuously.
        """
        probe = (
            'import sys; import fused_memory.topic_marker as tm; '
            "heavy = ('mem0', 'pydantic', 'yaml', 'fused_memory.config.schema', "
            "'fused_memory.memory_metadata'); "
            'loaded = [m for m in heavy if m in sys.modules]; '
            'assert not loaded, loaded; '
            "assert tm.is_stamped_with_other_topic({'topic': 'b'}, 'a') is True"
        )
        result = run_on_own_time(
            [sys.executable, '-c', probe],
            budget=_IMPORT_PROBE_BUDGET_S, env=workspace_child_env(),
        )
        assert result.returncode == 0, result.stderr
