"""embedding_text composes the stored-task embedding text; clip_for_embedding bounds every curator embedding input."""

from __future__ import annotations

import logging

import pytest

from fused_memory.middleware.curator_types import (
    EMBEDDING_INPUT_MAX_BYTES,
    clip_for_embedding,
    embedding_text,
)

_TEXT_EMBEDDING_3_WINDOW_TOKENS = 8192
_OVER_THE_BOUND = 60_000
_CURATOR_TYPES_LOGGER = 'fused_memory.middleware.curator_types'


def _utf8_size(text: str) -> int:
    return len(text.encode('utf-8'))


class TestEmbeddingText:
    """`embedding_text` is the single owner of the curator corpus embedding text."""

    def test_title_alone(self):
        assert embedding_text('Fix the bug', '', []) == 'Fix the bug'

    def test_title_and_description_join_with_blank_line(self):
        assert embedding_text('T', 'D', []) == 'T\n\nD'

    def test_files_are_their_own_newline_block(self):
        assert embedding_text('T', 'D', ['a.py', 'b.py']) == 'T\n\nD\n\na.py\nb.py'

    def test_empty_description_contributes_nothing(self):
        assert embedding_text('T', '', ['a.py']) == 'T\n\na.py'

    def test_an_over_long_description_is_cut_to_the_bound_keeping_the_title(self):
        title = 'Sweep transcript secrets'

        text = embedding_text(title, 'x' * _OVER_THE_BOUND, [])

        assert _utf8_size(text) <= EMBEDDING_INPUT_MAX_BYTES
        assert text.startswith(title + '\n\n')

    def test_an_over_long_multibyte_description_is_cut_on_a_character_boundary(self):
        for char in ('€', '\U0001f600'):
            uncut = 'T\n\n' + char * _OVER_THE_BOUND

            text = embedding_text('T', char * _OVER_THE_BOUND, [])

            assert _utf8_size(text) <= EMBEDDING_INPUT_MAX_BYTES
            assert uncut.startswith(text)


class TestClipForEmbedding:
    def test_the_bound_fits_the_text_embedding_3_window(self):
        assert EMBEDDING_INPUT_MAX_BYTES < _TEXT_EMBEDDING_3_WINDOW_TOKENS

    def test_a_lone_surrogate_in_an_over_long_text_is_dropped_and_the_result_is_bounded(self):
        text = clip_for_embedding('\ud800' + 'x' * _OVER_THE_BOUND)

        assert _utf8_size(text) <= EMBEDDING_INPUT_MAX_BYTES

    def test_a_lone_surrogate_in_a_short_text_is_dropped(self):
        assert clip_for_embedding('a\ud800b') == 'ab'

    def test_a_short_text_is_returned_unchanged(self):
        assert clip_for_embedding('Fix the bug') == 'Fix the bug'

    def test_clipping_is_idempotent(self):
        once = clip_for_embedding('€' * _OVER_THE_BOUND)

        assert clip_for_embedding(once) == once


@pytest.fixture
def cut_facts(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """*caplog*, capturing what curator_types logs at INFO."""
    caplog.set_level(logging.INFO, logger=_CURATOR_TYPES_LOGGER)
    return caplog


def _from_curator_types(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == _CURATOR_TYPES_LOGGER]


class TestClipForEmbeddingCutFact:
    """Every cut input leaves one structured census fact; an uncut one leaves none."""

    def test_a_cut_names_its_subject_and_both_byte_counts(self, cut_facts):
        text = clip_for_embedding('x' * _OVER_THE_BOUND, subject='42')

        [record] = _from_curator_types(cut_facts)
        assert record.levelno == logging.INFO
        assert record.__dict__['subject'] == '42'
        assert record.__dict__['bytes_before'] == _OVER_THE_BOUND
        assert record.__dict__['bytes_kept'] == EMBEDDING_INPUT_MAX_BYTES
        assert text == 'x' * EMBEDDING_INPUT_MAX_BYTES

    def test_a_multibyte_cut_counts_bytes_not_characters(self, cut_facts):
        clip_for_embedding('€' * _OVER_THE_BOUND)

        [record] = _from_curator_types(cut_facts)
        assert record.__dict__['bytes_before'] == 180_000
        assert record.__dict__['bytes_kept'] == 7_998
        assert record.__dict__['subject'] is None

    def test_an_uncut_input_logs_nothing(self, cut_facts):
        for text in ('Fix the bug', 'x' * EMBEDDING_INPUT_MAX_BYTES, 'a\ud800b'):
            clip_for_embedding(text, subject='42')

        assert _from_curator_types(cut_facts) == []

    def test_embedding_text_forwards_its_subject_to_the_cut_fact(self, cut_facts):
        embedding_text('T', 'x' * _OVER_THE_BOUND, [], subject='7')

        [record] = _from_curator_types(cut_facts)
        assert record.__dict__['subject'] == '7'

    def test_an_uncut_embedding_text_logs_nothing(self, cut_facts):
        embedding_text('T', 'D', ['a.py'], subject='7')

        assert _from_curator_types(cut_facts) == []
