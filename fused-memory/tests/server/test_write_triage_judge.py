"""Unit tests for the middle-band write-triage judge (task 3128, PRD leaf gamma).

``server/write_triage_judge.py`` replaces leaf beta's ``_stub_judge`` at the
``tools.py`` wiring point. It DETECTS the relationship between a submitted
write and the candidates retrieval found — ``distinct``/``restates``/
``amends``/``contests`` — and never adjudicates which text is true.

Three properties this file exists to pin, none of which are incidental:

* the output vocabulary is CLOSED and derived from ``write_triage``'s own
  ``TRIAGE_OUTCOMES``, so a fifth outcome added to beta fails here rather than
  drifting into an unwired verdict;
* every failure RAISES, because ``triage_write`` owns the fail-open counting
  (INV-4) and a parser that silently defaulted to ``stored`` would make a
  broken judge indistinguishable from a healthy one;
* nothing is captured at import — the config resolvers read live, which is
  what makes the green-tier reload registration real rather than
  restart-only in disguise.

No test in this file needs an API key, a network, or Qdrant.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import subprocess
import sys
import types
import uuid
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import openai
import pytest
from _mock_openai_server import mock_openai_server, responses_body
from _real_openai_sdk import connect_error, connect_timeout, read_timeout, real_sdk_over
from _sdk_client_stubs import sdk_client_double
from _unreached_provider import FailOpenCauses, skip_if_provider_unreached
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.config.reload import apply_reload
from fused_memory.config.schema import (
    FusedMemoryConfig,
    LLMConfig,
    LLMProvidersConfig,
    OpenAIProviderConfig,
    RoutingConfig,
    WriteTriageConfig,
)
from fused_memory.models.enums import MemoryCategory, SourceStore
from fused_memory.models.memory import MemoryResult
from fused_memory.routing.classifier import WriteClassifier
from fused_memory.server import write_triage_judge as judge_module
from fused_memory.server.grouped_read import AMENDMENT_KIND, PARENT_ID_KEY
from fused_memory.server.write_triage import (
    OUTCOME_AMENDED,
    OUTCOME_CONTESTED,
    OUTCOME_JUDGE,
    OUTCOME_RESTATED,
    OUTCOME_STORED,
    TRIAGE_OUTCOMES,
    BandDecision,
    JudgeUsage,
    TriageFailOpenCounter,
    TriageJudgeVerdict,
    triage_write,
)
from fused_memory.server.write_triage_judge import (
    _DEFAULT_JUDGE_CANDIDATE_COUNT,
    _DEFAULT_JUDGE_ENABLED,
    _DEFAULT_JUDGE_FIELD_CHARS,
    _DEFAULT_JUDGE_MODEL,
    _DEFAULT_JUDGE_PROVIDER,
    _DEFAULT_JUDGE_TIMEOUT_SECONDS,
    _DEFAULT_MODEL_BY_PROVIDER,
    _JUDGE_MAX_TOKENS,
    _KNOWN_PROVIDERS,
    CANDIDATE_ID_KEY,
    JUDGE_REPLY_SHAPE,
    JUDGE_SYSTEM_PROMPT,
    JUDGE_VERDICTS,
    VERDICT_KEY,
    JudgeOutputError,
    JudgePromptElisions,
    _call_llm,
    _provider_credentials,
    build_judge_prompt,
    judge_prompt_elisions,
    judge_write,
    parse_judge_verdict,
    resolve_judge_api_key,
    resolve_judge_api_url,
    resolve_judge_candidate_count,
    resolve_judge_enabled,
    resolve_judge_field_chars,
    resolve_judge_model,
    resolve_judge_provider,
    resolve_judge_reasoning_effort,
    resolve_judge_timeout,
    select_judge_candidates,
)
from fused_memory.services.memory_service import RRF_K, SearchResults
from fused_memory.utils.clip_disclosure import TruncationFact, elision_marker

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]


def _payload(word: object, candidate_id: object = None) -> str:
    """A verdict payload keyed off the module's own VERDICT_KEY and CANDIDATE_ID_KEY.

    Built rather than spelled, so a rename of either key is exercised by these
    tests instead of silently bypassing them. *candidate_id* is left out of the
    payload entirely when not given.
    """
    answer = {VERDICT_KEY: word}
    if candidate_id is not None:
        answer[CANDIDATE_ID_KEY] = candidate_id
    return json.dumps(answer)


# ---------------------------------------------------------------------------
# the closed 4-way vocabulary
# ---------------------------------------------------------------------------


class TestJudgeVerdictVocabulary:
    """The judge speaks four words and they map onto beta's ack vocabulary.

    The mapping's VALUE set is asserted against ``TRIAGE_OUTCOMES`` rather
    than restated as a literal set, so a fifth outcome added to leaf beta
    fails HERE — at the one place that would have to grow a fifth judge word
    and a fifth attach kind — instead of silently arriving as an
    out-of-vocabulary verdict counted as a fail-open forever.
    """

    def test_the_four_judge_words_are_exactly_these(self) -> None:
        """The judge-facing side of the mapping is closed at four words."""
        assert set(JUDGE_VERDICTS) == {'distinct', 'restates', 'amends', 'contests'}

    def test_the_mapped_values_are_exactly_the_triage_outcomes(self) -> None:
        """Derived from beta, not restated — a fifth outcome fails here."""
        assert set(JUDGE_VERDICTS.values()) == set(TRIAGE_OUTCOMES)
        assert len(JUDGE_VERDICTS) == len(TRIAGE_OUTCOMES)

    @pytest.mark.parametrize(
        ('word', 'outcome'),
        [
            ('distinct', OUTCOME_STORED),
            ('restates', OUTCOME_RESTATED),
            ('amends', OUTCOME_AMENDED),
            ('contests', OUTCOME_CONTESTED),
        ],
        ids=['distinct', 'restates', 'amends', 'contests'],
    )
    def test_each_word_maps_to_its_outcome(self, word: str, outcome: str) -> None:
        """Each judge word lands on the outcome the ack contract publishes."""
        assert JUDGE_VERDICTS[word] == outcome


# ---------------------------------------------------------------------------
# the worked examples that teach the vocabulary
# ---------------------------------------------------------------------------

#: The committed curator corpus the judge is MEASURED against. Named here so
#: the leakage guard below can ask whether an exemplar was drawn from it.
CALIBRATION_FIXTURE_PATH = (
    Path(__file__).parent.parent / 'fixtures' / 'write_triage_calibration.jsonl'
)


@pytest.fixture(scope='module')
def records() -> list[dict]:
    """The committed curator corpus, parsed with the stdlib.

    Parsed here rather than through the eval script's loader, so a loader bug
    cannot mask a data defect (and vice versa) — the discipline the sibling
    suite's own ``records`` fixture states.
    """
    assert CALIBRATION_FIXTURE_PATH.exists(), (
        f'fixture missing: {CALIBRATION_FIXTURE_PATH}'
    )
    return [
        json.loads(line)
        for line in CALIBRATION_FIXTURE_PATH.read_text().splitlines()
        if line.strip()
    ]


class TestJudgeExemplars:
    """The vocabulary's worked examples, held as DATA rather than as prose.

    Four words with no worked example is what the 2026-08-27 measurement
    indicts: 31 of 75 duplicates were answered ``stored`` with the correct
    canonical sitting in the slate, i.e. ``restates``/``amends`` were
    under-produced. A vocabulary word the model has never seen USED is the one
    it under-produces, so full verdict coverage is the invariant that targets
    the defect rather than a tidiness rule.

    Structured records, not a pre-formatted blob (heuristic 12): declaring
    ``entry``/``candidate``/``verdict`` as separate fields is what lets
    vocabulary closure, verdict coverage and corpus disjointness be CHECKED
    here instead of grepped for in a string. The renderer owns the formatting.
    """

    def test_the_exemplars_are_structured_records(self) -> None:
        """Three separate fields per record — the data carries no formatting.

        A pre-formatted blob would reduce every assertion below to substring
        grepping, and would move the prompt's layout out of the renderer and
        into the data, where two exemplars can disagree about it.
        """
        exemplars = judge_module.JUDGE_EXEMPLARS
        assert isinstance(exemplars, tuple), 'exemplars are an ordered, frozen tuple'
        assert exemplars, 'an empty exemplar tuple teaches nothing'
        for exemplar in exemplars:
            fields = (exemplar.entry, exemplar.candidate, exemplar.verdict)
            for field in fields:
                assert isinstance(field, str) and field.strip(), (
                    f'every field is a non-empty string: {exemplar!r}'
                )
                assert '\n' not in field, (
                    f'line breaks are the renderer\'s business, not the data\'s: '
                    f'{exemplar!r}'
                )
            assert len(set(fields)) == len(fields), (
                f'the three fields are distinct values, not one blob repeated: '
                f'{exemplar!r}'
            )

    def test_every_exemplar_verdict_is_in_the_closed_vocabulary(self) -> None:
        """An out-of-vocabulary exemplar teaches a word the parser REJECTS.

        ``parse_judge_verdict`` raises on anything outside ``JUDGE_VERDICTS``
        and ``write_triage`` counts that raise as a fail-open — so the damage
        surfaces as a storm escalation describing an outage, not as a bad
        verdict anyone would trace back to a typo in a prompt example.
        """
        for exemplar in judge_module.JUDGE_EXEMPLARS:
            assert exemplar.verdict in JUDGE_VERDICTS, (
                f'{exemplar.verdict!r} is not one of {sorted(JUDGE_VERDICTS)}'
            )

    def test_every_verdict_has_at_least_one_worked_example(self) -> None:
        """Coverage is the invariant aimed at the measured defect.

        Derived from ``JUDGE_VERDICTS`` rather than spelled as four literals,
        so a fifth word added to the vocabulary arrives here already demanding
        its example instead of shipping unexemplified.
        """
        covered = {exemplar.verdict for exemplar in judge_module.JUDGE_EXEMPLARS}
        assert covered == set(JUDGE_VERDICTS), (
            f'verdicts with no worked example: {sorted(set(JUDGE_VERDICTS) - covered)}'
        )

    def test_no_exemplar_text_is_drawn_from_the_eval_corpus(
        self, records: list[dict],
    ) -> None:
        """Exemplars are prompt content; fixture records are a MEASUREMENT.

        Hand-writing an exemplar is ordinary prompt engineering — nothing is
        scored against it. Drawing one from the corpus the judge is scored on
        is training on the test set, and would make the accuracy report
        unreadable as evidence. This is the one way an exemplar can corrupt a
        measurement, so it is asserted rather than remembered.
        """
        corpus = '\n'.join(str(record.get('content', '')) for record in records)
        assert corpus.strip(), 'the corpus parsed empty — the guard would be vacuous'
        for exemplar in judge_module.JUDGE_EXEMPLARS:
            for field_name in ('entry', 'candidate'):
                text = getattr(exemplar, field_name)
                assert text not in corpus, (
                    f'exemplar {field_name} is drawn from the eval corpus — '
                    f'that is training on the test set: {text!r}'
                )

    def test_each_exemplar_renders_as_an_answered_pair(self) -> None:
        """The PAIRING is the property. The three fields separately are not.

        A pair rendered without its verdict is a riddle, and a verdict
        rendered without its pair is an assertion — so what has to hold is
        that each exemplar's three fields reach the model AS ONE BLOCK.
        Checking the fields individually cannot see that: all four verdict
        words already appear in the vocabulary bullets above the examples, so
        ``exemplar.verdict in prompt`` is true whatever the renderer emits.
        Measured by simulation — a ``render_judge_exemplars`` that dropped its
        ``answer:`` line entirely, shipping four unanswered riddles, left the
        per-field version of this test green.

        Asserted as the contiguous triple, which is executable structure and
        not a wording pin. It restates ``render_judge_exemplars``' block layout on
        purpose — that layout IS the contract between the tuple and the model
        — while leaving the prompt's prose around the examples free to be
        reworded. It subsumes the per-field presence check, so there is no
        longer a separate one.
        """
        for exemplar in judge_module.JUDGE_EXEMPLARS:
            block = (
                f'new entry: {exemplar.entry}\n'
                f'candidate: {exemplar.candidate}\n'
                f'answer: {exemplar.verdict}'
            )
            assert block in JUDGE_SYSTEM_PROMPT, (
                f'exemplar does not reach the model as an ANSWERED pair — its '
                f'fields may all be present but not together: {block!r}'
            )

    def test_the_exemplars_render_once_each_in_declaration_order(self) -> None:
        """A REPRODUCIBLE measurement needs a prompt that does not move.

        This suite has been bitten once already by an iteration order moving
        between two processes — the committed `.json`/`.md` confusion-row
        disagreement that
        ``test_the_committed_markdown_is_the_render_of_the_committed_json``
        now pins. A tuple cannot reorder itself, so what is left to check is
        that the RENDERER walks it in order and does not double-render.

        Asserted on ``entry``, which uniquely identifies an exemplar and
        occurs nowhere else in the prompt. ``candidate`` and ``verdict``
        deliberately recur — one candidate is shared by all four exemplars, so
        the only variable is the relationship, and each verdict word already
        appears three to five times in the vocabulary section above the
        examples. Counting occurrences of either would measure the prompt's
        prose, not the renderer's determinism.
        """
        prompt = JUDGE_SYSTEM_PROMPT
        positions = []
        for exemplar in judge_module.JUDGE_EXEMPLARS:
            assert prompt.count(exemplar.entry) == 1, (
                f'exemplar rendered {prompt.count(exemplar.entry)} times, not '
                f'once: {exemplar.entry!r}'
            )
            positions.append(prompt.index(exemplar.entry))
        assert positions == sorted(positions), (
            f'the render walks JUDGE_EXEMPLARS out of declaration order: '
            f'{positions}'
        )

    def test_the_user_prompt_carries_no_exemplar_text(self) -> None:
        """Exemplars are constant, so they are paid for ONCE, system-side.

        Two reasons beyond the token bill. ``scripts/check_write_triage_attach_target.py``
        is the behavioural gate probe for flip-predicate item 1; its
        ``_echoes_argument`` / ``_swap_verdict`` controls attribute a
        rendering difference to a SPECIFIC candidate in the user turn, and
        constant example lines there would be extra material those controls
        would have to reason around. And the system half is the half a
        provider can cache — rendered per call, the exemplars would be paid
        for on all 102 cases of an eval run instead of once.

        Verdict WORDS are excluded: ``build_judge_prompt`` names the closed
        vocabulary by design, which is a different thing from carrying an
        example.
        """
        candidates = [
            _result('mem-aaa', 0.9, content='first candidate body'),
            _result('mem-bbb', 0.8, content='second candidate body'),
        ]
        prompt = build_judge_prompt('the new entry text', candidates)
        for exemplar in judge_module.JUDGE_EXEMPLARS:
            for field_name in ('entry', 'candidate'):
                text = getattr(exemplar, field_name)
                assert text not in prompt, (
                    f'exemplar {field_name} leaked into the per-call user turn: '
                    f'{text!r}'
                )

    def test_the_worst_case_prompt_stays_within_the_char_budget(self) -> None:
        """PRD C1 bounds the whole call, and the exemplars spend against it.

        The ceiling is a module constant, not a literal here, so the budget
        has one home — raising it is an edit to the thing being budgeted,
        made next to the C1 rationale, rather than a number quietly relaxed in
        a test.
        """
        worst_case = _worst_case_call_chars()
        assert worst_case <= judge_module.JUDGE_PROMPT_CHAR_BUDGET, (
            f'worst-case prompt is {worst_case} chars against a budget of '
            f'{judge_module.JUDGE_PROMPT_CHAR_BUDGET}'
        )

    def test_the_budget_admits_no_further_worked_example(self) -> None:
        """The ceiling's slack stays under the cheapest further exemplar.

        ``JUDGE_PROMPT_CHAR_BUDGET``'s rationale says a ceiling that admitted
        another worked example would have stopped bounding anything. Asserted
        so a prompt that SHRINKS — leaving the old ceiling roomy — fails here
        instead of silently widening what a future addition may spend.

        A further exemplar costs what the module's own renderer adds when it
        is appended, joiner included, so the layout is not restated here.
        """
        budget = judge_module.JUDGE_PROMPT_CHAR_BUDGET
        worst_case = _worst_case_call_chars()
        slack = budget - worst_case
        render = judge_module.render_judge_exemplars
        shipped = judge_module.JUDGE_EXEMPLARS
        cheapest = min(
            len(render((*shipped, exemplar))) - len(render(shipped))
            for exemplar in shipped
        )
        assert 0 <= slack < cheapest, (
            f'budget {budget} against a measured worst case of {worst_case} '
            f'leaves {slack} chars of slack; it must be at least 0 and under '
            f'the cheapest further worked example ({cheapest} chars)'
        )


class TestParseJudgeVerdict:
    """Parsing is where the closed output is ENFORCED (D3).

    A schema-forcing transport can still return a refusal, so the parse
    boundary is the only enforcement that always runs. Every rejection path
    raises ``JudgeOutputError``; none of them default to ``stored``, because
    ``triage_write`` counts a fail-open only for something that raises or
    returns out-of-vocabulary, and a silent default would make a broken judge
    read exactly like a healthy one answering "nothing matched".

    An attach verdict names the candidate it is about, and that id is checked
    against the slate the model was shown.
    """

    _SLATE = ('m1',)

    @pytest.mark.parametrize(
        ('word', 'candidate_id', 'expected'),
        [
            ('distinct', None, TriageJudgeVerdict(OUTCOME_STORED)),
            ('restates', 'm1', TriageJudgeVerdict(OUTCOME_RESTATED, 'm1')),
            ('amends', 'm1', TriageJudgeVerdict(OUTCOME_AMENDED, 'm1')),
            ('contests', 'm1', TriageJudgeVerdict(OUTCOME_CONTESTED, 'm1')),
        ],
        ids=['distinct', 'restates', 'amends', 'contests'],
    )
    def test_a_bare_json_object_round_trips(
        self, word: str, candidate_id: str | None, expected: TriageJudgeVerdict,
    ) -> None:
        """The happy path: exactly what `response_format=json_object` returns."""
        assert parse_judge_verdict(_payload(word, candidate_id), self._SLATE) == expected

    def test_distinct_may_name_its_candidate_as_an_explicit_null(self) -> None:
        raw = json.dumps({VERDICT_KEY: 'distinct', CANDIDATE_ID_KEY: None})
        assert parse_judge_verdict(raw, self._SLATE) == TriageJudgeVerdict(OUTCOME_STORED)

    @pytest.mark.parametrize(
        ('word', 'outcome'),
        [
            ('Restates', OUTCOME_RESTATED),
            (' restates ', OUTCOME_RESTATED),
            ('RESTATES', OUTCOME_RESTATED),
            ('\nAmends\n', OUTCOME_AMENDED),
            ('  Contests', OUTCOME_CONTESTED),
            ('Distinct\t', OUTCOME_STORED),
        ],
        ids=['title-case', 'padded', 'upper', 'newline-wrapped',
             'leading-space', 'trailing-tab'],
    )
    def test_case_and_whitespace_are_normalised(
        self, word: str, outcome: str,
    ) -> None:
        """`.strip().lower()` is load-bearing, and nothing else pinned it.

        Every other case in this class is already bare lowercase, so deleting
        the normalisation left the whole suite green while turning a model
        that answered `"Restates"` — an entirely reasonable thing for an LLM
        to emit through a JSON schema that does not enumerate the casing —
        into a `JudgeOutputError` on EVERY middle-band write. That is a
        counted fail-open per write, which surfaces as a storm escalation
        describing an outage that is not happening.
        """
        candidate_id = None if outcome == OUTCOME_STORED else 'm1'
        assert parse_judge_verdict(
            _payload(word, candidate_id), self._SLATE,
        ) == TriageJudgeVerdict(outcome, candidate_id)

    def test_a_fenced_json_block_parses(self) -> None:
        """A model that ignores the JSON mode and fences its answer still parses."""
        raw = f'```json\n{_payload("amends", "m1")}\n```'
        assert parse_judge_verdict(raw, self._SLATE) == TriageJudgeVerdict(OUTCOME_AMENDED, 'm1')

    def test_json_surrounded_by_prose_parses(self) -> None:
        """`extract_json` brace-scans, so leading/trailing prose is tolerated."""
        raw = (
            'Looking at candidate m1, the new entry adds a detail.\n'
            f'{_payload("amends", "m1")}\n'
            'That is my answer.'
        )
        assert parse_judge_verdict(raw, self._SLATE) == TriageJudgeVerdict(OUTCOME_AMENDED, 'm1')

    def test_a_verdict_with_extra_keys_still_parses(self) -> None:
        """Extra keys are ignored; only the verdict and the candidate are contractual."""
        raw = json.dumps({
            VERDICT_KEY: 'restates', CANDIDATE_ID_KEY: 'm1', 'reasoning': 'same fact',
        })
        assert parse_judge_verdict(raw, self._SLATE) == TriageJudgeVerdict(OUTCOME_RESTATED, 'm1')

    def test_an_array_wrapped_object_reads_as_that_object(self) -> None:
        """Pinned deliberately, because it is a behaviour and not an accident.

        ``extract_json`` brace-scans for the first BALANCED OBJECT, so an
        answer wrapped in a list is read as the object inside it. That
        leniency is inherited from the repo's one JSON extractor rather than
        chosen here, and it stays bounded because the id the object names is
        validated against the slate: whichever element is taken, the write can
        only attach to a record the model was shown, the canonical is never
        mutated, and the attach is always re-parentable (C1).

        Asserted so that a future change to ``extract_json`` surfaces here
        rather than silently changing what the judge is understood to have
        said.
        """
        raw = f'[{_payload("restates", "m1")}]'
        assert parse_judge_verdict(raw, self._SLATE) == TriageJudgeVerdict(OUTCOME_RESTATED, 'm1')

    @pytest.mark.parametrize(
        ('raw', 'label'),
        [
            (_payload('supersedes', 'm1'), 'unrecognised-verdict-word'),
            (_payload(OUTCOME_RESTATED, 'm1'), 'ack-word-not-judge-word'),
            (json.dumps({'answer': 'restates'}), 'missing-verdict-key'),
            (_payload(None), 'null-verdict'),
            (_payload(['restates']), 'non-string-verdict'),
            ('["restates"]', 'non-object-payload'),
            ('"restates"', 'bare-string-payload'),
            ('', 'empty-text'),
            ('   \n\t  ', 'whitespace-only-text'),
            ('I cannot answer that request.', 'prose-with-no-json'),
            (_payload('restates', 'm1').rstrip('}'), 'unbalanced-json'),
            (f'{{{VERDICT_KEY}: restates}}', 'unquoted-json'),
            (_payload('restates'), 'attach-word-naming-no-candidate'),
            (_payload('restates', 'm9'), 'id-not-on-the-slate'),
            (_payload('restates', 7), 'non-string-id'),
            (_payload('restates', ['m1']), 'list-id'),
            (_payload('restates', ''), 'empty-id'),
            (_payload('distinct', 'm1'), 'distinct-naming-a-candidate'),
        ],
        ids=[
            'unrecognised-verdict-word',
            'ack-word-not-judge-word',
            'missing-verdict-key',
            'null-verdict',
            'non-string-verdict',
            'non-object-payload',
            'bare-string-payload',
            'empty-text',
            'whitespace-only-text',
            'prose-with-no-json',
            'unbalanced-json',
            'unquoted-json',
            'attach-word-naming-no-candidate',
            'id-not-on-the-slate',
            'non-string-id',
            'list-id',
            'empty-id',
            'distinct-naming-a-candidate',
        ],
    )
    def test_every_rejection_raises_rather_than_defaulting(
        self, raw: str, label: str,
    ) -> None:
        """A raise is what `triage_write`'s fail-open counter can SEE."""
        with pytest.raises(JudgeOutputError):
            parse_judge_verdict(raw, self._SLATE)

    def test_the_rejection_message_quotes_the_offending_payload(self) -> None:
        """An operator reading the fail-open log needs the actual output."""
        with pytest.raises(JudgeOutputError) as excinfo:
            parse_judge_verdict(_payload('supersedes', 'm1'), self._SLATE)
        assert 'supersedes' in str(excinfo.value)

    def test_an_off_slate_rejection_names_the_id_and_the_slate(self) -> None:
        with pytest.raises(JudgeOutputError) as excinfo:
            parse_judge_verdict(_payload('restates', 'm9'), self._SLATE)
        assert 'm9' in str(excinfo.value)
        assert 'm1' in str(excinfo.value), 'the slate it is not on is named too'

    def test_a_pathological_payload_is_truncated_in_the_message(self) -> None:
        """The judge output reaches a log line; an unbounded one is a hazard."""
        raw = 'x' * 20_000
        with pytest.raises(JudgeOutputError) as excinfo:
            parse_judge_verdict(raw, self._SLATE)
        assert len(str(excinfo.value)) < 2_000

    def test_a_non_string_input_raises_rather_than_crashing(self) -> None:
        """An SDK that returned None for the body is a judge failure, not a TypeError."""
        with pytest.raises(JudgeOutputError):
            parse_judge_verdict(None, self._SLATE)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# candidate selection + prompt rendering
# ---------------------------------------------------------------------------

# The real post-RRF relevance_score for a rank-1 mem0 hit — an ORDINAL, not a
# cosine. Spelled the same way `test_write_triage.py` spells it, so a test
# that passes only because something read `relevance_score` instead of the
# per-store cosine fails here too.
_RRF_RANK1 = 1.0 / (RRF_K + 1)


def _result(
    id_: str,
    score: float | None,
    *,
    content: str = 'some procedural content',
    relevance_score: float = _RRF_RANK1,
    omit_store_score: bool = False,
    extra_metadata: dict | None = None,
) -> MemoryResult:
    """A POST-RRF ``MemoryResult``: *score* is the COSINE, in metadata.

    Same shape as ``test_write_triage.py::_result`` — kept local rather than
    imported across suites, matching how the two triage suites already stand
    alone.
    """
    metadata: dict = {'store_rank': 1}
    if not omit_store_score:
        metadata['store_score'] = score
    if extra_metadata:
        metadata.update(extra_metadata)
    return MemoryResult(
        id=id_,
        content=content,
        category=MemoryCategory.procedural_knowledge,
        source_store=SourceStore.mem0,
        relevance_score=relevance_score,
        metadata=metadata,
    )


def _decision(canonical_id: str | None, similarity: float | None = 0.80) -> BandDecision:
    """A middle-band decision naming *canonical_id* as the attach target."""
    return BandDecision(OUTCOME_JUDGE, canonical_id, similarity, 0.95, 0.70)


def _worst_case_call_chars() -> int:
    """Characters in the widest judge call the shipped defaults allow.

    The worst case is not hypothetical: the calibration fixture holds a
    ~9k-char canonical, so a full slate of over-long candidates plus an
    over-long entry is what a real call looks like when the corpus is at its
    largest. Built rather than arithmetic, so the scaffolding between the
    fields is counted too.

    BUILT THE WAY ``judge_write`` CALLS IT, which is the whole point — a
    construction the production path never makes bounds nothing. The
    candidate ids are the 36-char uuids every record actually carries (all
    104 in ``tests/fixtures/write_triage_calibration.jsonl`` are, and
    ``build_judge_prompt`` renders ``- id:`` UN-elided); a 5-char stand-in id
    under-measures every candidate line, so the length is asserted rather
    than assumed.

    THE FIELDS ARE CUT, AND BY A SIX-DIGIT COUNT. A field at the cap renders
    untouched, so it is not the worst case. A cut field renders as the cap
    plus a marker that counts what was cut, one char wider per digit of the
    count. So every field here is cut by 100,000, a six-digit count, more than
    ten times the ~9k largest canonical in the calibration fixture.
    ``JUDGE_PROMPT_CHAR_BUDGET``'s slack covers the further digits.
    """
    overshoot = 100_000
    maximal = 'x' * (_DEFAULT_JUDGE_FIELD_CHARS + overshoot)
    candidates = [
        _result(str(uuid.uuid4()), 0.9, content=maximal)
        for _ in range(_DEFAULT_JUDGE_CANDIDATE_COUNT)
    ]
    assert {len(c.id) for c in candidates} == {36}, (
        'the slate must carry the 36-char uuids production carries — a '
        'shorter stand-in id under-measures every candidate line'
    )
    rendered = build_judge_prompt(
        maximal, candidates, field_chars=_DEFAULT_JUDGE_FIELD_CHARS,
    )
    assert 'x' * _DEFAULT_JUDGE_FIELD_CHARS + elision_marker(overshoot) in rendered, (
        'the worst case must be an ELIDED render — otherwise it misses the '
        'marker _elide appends, and under-measures the real ceiling'
    )
    return len(JUDGE_SYSTEM_PROMPT) + len(rendered)


#: The repo root, reached from `<repo>/fused-memory/tests/server/`.
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The flip gate's own attach-target checker, and the tree it reads.
_PROBE_PATH = _REPO_ROOT / 'scripts' / 'check_write_triage_attach_target.py'
_JUDGE_SRC_ROOT = _REPO_ROOT / 'fused-memory' / 'src'


class TestSelectJudgeCandidates:
    """Which of the retrieved results the judge actually gets to see.

    ``triage_write`` hands the judge the WHOLE ``SearchResults`` object
    (un-transformed, so `degraded`/`failed_stores` survive). Trimming to the
    PRD's top 3-5 is the judge's own job, and this is where it happens.
    """

    def test_at_most_n_candidates_are_returned(self) -> None:
        """The width is a cap, and the prompt budget depends on it holding."""
        results = [_result(f'm{i}', 0.90 - i / 100) for i in range(12)]
        selected = select_judge_candidates(results, 5, canonical_id='m0')
        assert len(selected) == 5

    def test_candidates_are_ordered_by_descending_cosine(self) -> None:
        """Highest per-store cosine first: the judge reads the strongest evidence first."""
        results = [_result('lo', 0.62), _result('hi', 0.95), _result('mid', 0.70)]
        selected = select_judge_candidates(results, 3, canonical_id='hi')
        assert [r.id for r in selected] == ['hi', 'mid', 'lo']

    def test_the_ordering_follows_store_score_not_relevance_score(self) -> None:
        """The RRF ordinal is NOT a similarity — the same trap `decide_band` avoids.

        Mirrors ``test_write_triage.py::test_the_winner_is_not_the_max_relevance_score``:
        `relevance_score` is deliberately inverted against the cosine here, so
        a selector that sorted on it produces the opposite order and fails.
        """
        results = [
            _result('rank1', 0.61, relevance_score=1.0 / (RRF_K + 1)),
            _result('rank2', 0.96, relevance_score=1.0 / (RRF_K + 2)),
        ]
        selected = select_judge_candidates(results, 2, canonical_id='rank2')
        assert [r.id for r in selected] == ['rank2', 'rank1']

    @pytest.mark.parametrize(
        ('label', 'uncomparable'),
        [
            ('store_score key absent', _result('pin', None, omit_store_score=True)),
            ('store_score is None', _result('pin', None)),
            ('store_score is a bool', _result('pin', True)),  # type: ignore[arg-type]
            ('store_score is a string', _result('pin', '0.99')),  # type: ignore[arg-type]
        ],
        ids=['absent', 'none', 'bool', 'string'],
    )
    def test_an_uncomparable_candidate_is_dropped(
        self, label: str, uncomparable: MemoryResult,
    ) -> None:
        """A record with no numeric cosine spends a judge slot for nothing.

        A topic-anchored pin (services/topic_anchor.py) deliberately carries
        no ``store_score``. ``decide_band`` already drops it because it can
        never clear a threshold; the judge drops it for the adjacent reason —
        there is no measured similarity to put in front of the model, and the
        slot is better spent on a record that can actually be compared.
        """
        results = [uncomparable, _result('m1', 0.80)]
        selected = select_judge_candidates(results, 5, canonical_id='m1')
        assert [r.id for r in selected] == ['m1'], label

    def test_the_bands_winner_is_always_present(self) -> None:
        """A judge asked about a set excluding the attach target cannot answer.

        The verdict routes the write to `decision.canonical_id` and nowhere
        else (D3: the band names the target, the judge only names the
        relationship). If that record is not in the prompt, every verdict is
        about a different memory than the one the attach will touch.
        """
        results = [_result(f'm{i}', 0.95 - i / 100) for i in range(8)]
        # 'm7' is the weakest, so a plain top-3 would drop it.
        selected = select_judge_candidates(results, 3, canonical_id='m7')
        assert 'm7' in [r.id for r in selected]
        assert len(selected) <= 3

    def test_the_winner_is_present_even_when_hoisted(self) -> None:
        """`canonical_id_of` HOISTS a child winner to its parent id.

        So `decision.canonical_id` can name a record that is not itself in the
        result set at all. The parent is what the attach targets, so when the
        hoisted id is absent the CHILD that carried the evidence must stay —
        dropping both would leave the judge with no view of the match at all.

        The child is scored BELOW every peer on purpose. Scored above them it
        is plain top-1, an unconditional `sorted(...)[:n]` returns the same
        slate, and the branch this test names is never the reason it passes —
        which is why deleting the `PARENT_ID_KEY` fallback outright used to
        leave the whole suite green. At 0.55 against six records at
        0.90..0.85 the rescue arm is the ONLY thing that can put it in.

        The eviction victim is asserted too. The sibling
        `test_the_bands_winner_is_always_present` checks membership and
        `len <= n`, so a rescue that dropped the STRONGEST candidate instead
        of the weakest would satisfy both it and a bare `in` check here.
        """
        child = _result(
            'child-1', 0.55,
            extra_metadata={'kind': AMENDMENT_KIND, PARENT_ID_KEY: 'parent-1'},
        )
        peers = [_result(f'm{i}', 0.90 - i / 100) for i in range(6)]
        selected = select_judge_candidates(
            [child, *peers], 3, canonical_id='parent-1',
        )
        ids = [r.id for r in selected]
        assert 'child-1' in ids
        # The rescue EVICTS rather than widens: still exactly n.
        assert len(selected) == 3
        # And it evicts the WEAKEST of the window (m2 at 0.88), not an
        # arbitrary one — m0 and m1 are the two strongest and both survive.
        assert ids == ['m0', 'm1', 'child-1']

    def test_an_empty_input_returns_empty_without_raising(self) -> None:
        """Nothing to compare is a decision, not a failure."""
        assert select_judge_candidates([], 5, canonical_id=None) == []

    def test_a_wholly_uncomparable_input_returns_empty(self) -> None:
        """A slate of pins yields no candidates and still does not raise."""
        results = [_result(f'pin{i}', None, omit_store_score=True) for i in range(4)]
        assert select_judge_candidates(results, 5, canonical_id='pin0') == []

    def test_a_search_results_object_is_accepted(self) -> None:
        """`triage_write` passes the un-transformed SearchResults, not a list.

        That object is a sequence of `MemoryResult` carrying `degraded` and
        `failed_stores` alongside; the selector must iterate it as given
        rather than requiring the caller to slice it (which would drop those
        fields — the failure mode `retrieve_candidates` warns about).
        """
        results = SearchResults([_result('m1', 0.80), _result('m2', 0.60)])
        selected = select_judge_candidates(results, 5, canonical_id='m1')
        assert [r.id for r in selected] == ['m1', 'm2']


class TestBuildJudgePrompt:
    """What actually reaches the model — and, as loudly, what must not."""

    def test_the_submitted_content_is_rendered(self) -> None:
        prompt = build_judge_prompt('the new entry text', [_result('m1', 0.9)])
        assert 'the new entry text' in prompt

    def test_every_candidate_id_and_text_is_rendered(self) -> None:
        candidates = [
            _result('mem-aaa', 0.9, content='first candidate body'),
            _result('mem-bbb', 0.8, content='second candidate body'),
        ]
        prompt = build_judge_prompt('new', candidates)
        for candidate in candidates:
            assert candidate.id in prompt
            assert candidate.content in prompt

    def test_the_four_closed_verdicts_are_named(self) -> None:
        """A model cannot answer in a vocabulary it was never shown."""
        prompt = build_judge_prompt('new', [_result('m1', 0.9)])
        for word in JUDGE_VERDICTS:
            assert word in prompt

    def test_the_prompt_asks_for_a_bare_json_object(self) -> None:
        """The parser's happy path is what the instructions must request."""
        prompt = build_judge_prompt('new', [_result('m1', 0.9)])
        assert VERDICT_KEY in prompt
        assert 'JSON' in prompt or 'json' in prompt

    def test_both_halves_of_the_call_request_the_one_reply_shape(self) -> None:
        """One spelling of the output contract, so the two halves cannot disagree."""
        assert VERDICT_KEY in JUDGE_REPLY_SHAPE
        assert CANDIDATE_ID_KEY in JUDGE_REPLY_SHAPE
        assert JUDGE_REPLY_SHAPE in JUDGE_SYSTEM_PROMPT
        assert JUDGE_REPLY_SHAPE in build_judge_prompt('new', [_result('m1', 0.9)])

    def test_a_long_candidate_is_truncated_and_marked(self) -> None:
        """The fixture contains a ~9k-char canonical; the default cap is 4,000 chars.

        Truncating silently would be worse than not truncating: a model told
        nothing would treat a severed sentence as the whole record. The elided
        marker is what keeps the cut honest.
        """
        long_body = 'x' * 9_000
        prompt = build_judge_prompt('new', [_result('m1', 0.9, content=long_body)])
        assert long_body not in prompt
        assert len(prompt) < 9_000
        assert 'x' * _DEFAULT_JUDGE_FIELD_CHARS + elision_marker(9_000 - _DEFAULT_JUDGE_FIELD_CHARS) in prompt

    def test_a_long_submitted_content_is_truncated_and_marked(self) -> None:
        """The submitted side is bounded for the same reason as the candidates."""
        long_body = 'y' * 9_000
        prompt = build_judge_prompt(long_body, [_result('m1', 0.9)])
        assert long_body not in prompt
        assert 'y' * _DEFAULT_JUDGE_FIELD_CHARS + elision_marker(9_000 - _DEFAULT_JUDGE_FIELD_CHARS) in prompt

    def test_short_content_is_not_marked_as_elided(self) -> None:
        """The marker means something only if it is absent when nothing was cut."""
        prompt = build_judge_prompt('short', [_result('m1', 0.9, content='also short')])
        lines = prompt.splitlines()
        assert 'short' in lines
        assert '  text: also short' in lines

    def test_a_cut_field_tells_the_model_how_much_was_cut(self) -> None:
        """Two cuts of different size must read differently to the model.

        The size of the loss decides whether it mattered.
        """
        lines = build_judge_prompt(
            'e' * 12, [_result('m1', 0.9, content='c' * 1_837)], field_chars=10,
        ).splitlines()
        assert 'e' * 10 + elision_marker(2) in lines
        assert '  text: ' + 'c' * 10 + elision_marker(1_827) in lines

    def test_a_non_string_field_is_rendered_as_its_text_then_cut(self) -> None:
        """A field that is not a string is coerced to its text before the cut."""
        prompt = build_judge_prompt(
            cast(Any, None),
            [cast(Any, types.SimpleNamespace(id='m1', content=10**15))],
            field_chars=10,
        )
        assert 'NEW ENTRY:\n\n' in prompt
        assert '  text: ' + str(10**15)[:10] + elision_marker(6) in prompt.splitlines()

    def test_no_repo_or_task_context_reaches_the_model(self) -> None:
        """PRD C1: the judge sees CONTENT, and nothing about who wrote it.

        Structural rather than incidental — ``build_judge_prompt`` interpolates
        no metadata at all — so this holds for a candidate carrying every
        context key a real record can. Rendered with all of them present, so a
        future edit that started quoting `metadata` fails here.
        """
        leaky = _result(
            'mem-1', 0.9,
            content='candidate body',
            extra_metadata={
                'task_id': '3128',
                'agent_id': 'claude-task-3128-implementer',
                'project_id': 'dark_factory',
                'source': 'fused-memory/src/fused_memory/server/tools.py',
                'topic': 'write-triage',
            },
        )
        prompt = build_judge_prompt('new entry', [leaky])
        for forbidden in (
            'task_id', '3128',
            'agent_id', 'claude-task-3128-implementer',
            'project_id', 'dark_factory',
            'fused-memory/src/fused_memory/server/tools.py',
        ):
            assert forbidden not in prompt, forbidden

    def test_an_empty_candidate_list_still_renders(self) -> None:
        """Pure and total: rendering never raises, whatever it is handed."""
        assert isinstance(build_judge_prompt('new', []), str)

    def test_the_width_is_a_parameter(self) -> None:
        """A field at the width renders whole; one char over is cut there and marked."""
        prompt = build_judge_prompt(
            'e' * 10, [_result('m1', 0.9, content='c' * 11)], field_chars=10,
        )
        lines = prompt.splitlines()
        assert 'e' * 10 in lines
        assert '  text: ' + 'c' * 10 + elision_marker(1) in lines
        assert 'c' * 11 not in prompt


class TestJudgePromptElisions:
    """Which fields the prompt cuts, answered in the prompt's own terms."""

    def test_a_field_is_elided_only_when_longer_than_the_width(self) -> None:
        report = judge_prompt_elisions(
            'e' * 10,
            [_result('a', 0.9, content='a' * 11), _result('b', 0.8, content='b' * 3)],
            field_chars=10,
        )
        assert report == JudgePromptElisions(entry=False, candidates={'a': True, 'b': False})

    def test_every_candidate_given_is_reported(self) -> None:
        """No selection, no trim, no reorder: it describes the slate it was handed."""
        ids = ['m6', 'm2', 'm0', 'm5', 'm1', 'm4', 'm3']
        assert len(ids) > resolve_judge_candidate_count(types.SimpleNamespace())
        slate = [_result(id_, 0.50 + index * 0.05) for index, id_ in enumerate(ids)]
        assert list(judge_prompt_elisions('new', slate).candidates) == ids

    @pytest.mark.parametrize('entry_chars', [8, 9])
    def test_the_report_agrees_with_the_rendered_prompt(self, entry_chars: int) -> None:
        """A field is reported cut exactly when its full text is missing from the prompt."""
        width = 8
        content = 'e' * entry_chars
        slate = [
            _result('m1', 0.9, content='p' * width),
            _result('m2', 0.8, content='q' * (width + 1)),
            _result('m3', 0.7, content='r' * 3),
            _result('m4', 0.6, content='s' * 40),
        ]
        prompt = build_judge_prompt(content, slate, field_chars=width)
        report = judge_prompt_elisions(content, slate, field_chars=width)
        assert set(report.candidates.values()) == {True, False}
        assert report.entry == (content not in prompt)
        assert report.candidates == {c.id: c.content not in prompt for c in slate}

    def test_the_default_width_is_the_shipped_default(self) -> None:
        default = resolve_judge_field_chars(types.SimpleNamespace())
        assert judge_prompt_elisions('x' * default, []).entry is False
        assert judge_prompt_elisions('x' * (default + 1), []).entry is True

    def test_the_candidate_flags_are_read_only(self) -> None:
        """A frozen value crosses the boundary: the flags offer no mutation at all."""
        flags = judge_prompt_elisions('new', [_result('a', 0.9)]).candidates
        assert not isinstance(flags, MutableMapping)


class TestAttachTargetGateProbe:
    """The flip gate's own checker, run against this worktree's source.

    `scripts/check_write_triage_flip_preconditions.sh` item 1 delegates to
    `scripts/check_write_triage_attach_target.py`, which asserts the INVARIANT
    (a verdict binds to a determinate candidate) rather than any mechanism.
    Running the gate's own probe as the oracle is what keeps this suite and
    the gate from ever disagreeing about whether item 1 is closed — nothing
    about the invariant is re-implemented here.
    """

    def test_the_probe_reports_a_clean_pass(self) -> None:
        """Exit 0, and NOT the `PASS-NEEDS-CONFIRMATION` downgrade.

        The downgrade means the marker echoed its argument and was forgiven
        only because the parameter is target-NAMED; it demands an operator
        eyeball before the flip. A marker that matches against the slate earns
        the clean pass instead.
        """
        if not _PROBE_PATH.exists():
            pytest.skip(f'attach-target probe not present at {_PROBE_PATH}')
        completed = subprocess.run(
            [sys.executable, str(_PROBE_PATH), '--src-root', str(_JUDGE_SRC_ROOT)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert (
            'PASS  the judge path binds a verdict to a determinate candidate'
            in completed.stdout
        ), completed.stdout
        assert 'PASS-NEEDS-CONFIRMATION' not in completed.stdout, completed.stdout


# ---------------------------------------------------------------------------
# defensive config resolvers
# ---------------------------------------------------------------------------


def _svc(llm: object = None, **write_triage) -> types.SimpleNamespace:
    """A memory_service double whose config leaves are REAL namespaces.

    Same shape as ``test_write_triage.py::_svc``, extended with the ``llm``
    section the judge resolvers INHERIT from. A plain ``Mock()`` is used
    deliberately in the negative cases: an unspecced Mock auto-generates every
    attribute, so ``config.write_triage.judge_enabled`` yields a truthy Mock
    rather than a bool — which is precisely the shape these resolvers refuse.
    """
    return types.SimpleNamespace(
        config=types.SimpleNamespace(
            write_triage=types.SimpleNamespace(**write_triage),
            llm=llm,
        ),
    )


_MISSING_HOPS = [
    ('no config', types.SimpleNamespace()),
    ('config is None', types.SimpleNamespace(config=None)),
    (
        'write_triage is None',
        types.SimpleNamespace(config=types.SimpleNamespace(write_triage=None, llm=None)),
    ),
    ('no leaf', _svc()),
    ('unspecced mock', Mock()),
]


class TestResolveJudgeEnabled:
    """The judge's own kill switch — a finer lever than `write_triage.enabled`.

    Defaults TRUE, unlike its sibling, and that asymmetry is deliberate. The
    judge is structurally INERT while `write_triage.enabled` is false (no
    triage code runs at all), so default-True costs nothing on today's shipped
    config. Default-False would be the footgun: at the task-3169 flip the
    operator would turn `enabled` on, silently get stub behaviour, and read
    the resulting all-`stored` ack stream as evidence the corpus is novel.
    """

    @pytest.mark.parametrize('value', [True, False])
    def test_a_configured_bool_is_used(self, value: bool) -> None:
        assert resolve_judge_enabled(_svc(judge_enabled=value)) is value

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_falls_back_to_the_default(
        self, label: str, service: object,
    ) -> None:
        assert resolve_judge_enabled(service) is _DEFAULT_JUDGE_ENABLED, label

    @pytest.mark.parametrize('value', [1, 0, 'true', 'false', [], None, object()])
    def test_a_non_bool_falls_back_to_the_default(self, value: object) -> None:
        """`isinstance(bool)` only — a truthy 1 must not enable by accident.

        Nor may a falsy 0 DISABLE by accident: an operator who wrote `0` into
        the wrong leaf would otherwise silently turn the judge off and see the
        exact symptom the default-True choice exists to prevent.
        """
        assert resolve_judge_enabled(_svc(judge_enabled=value)) is _DEFAULT_JUDGE_ENABLED


class TestResolveJudgeProvider:
    """`judge_provider` — pinned, else INHERITED from `llm.provider`."""

    @pytest.mark.parametrize('value', ['openai', 'anthropic'])
    def test_a_known_provider_is_used(self, value: str) -> None:
        assert resolve_judge_provider(_svc(judge_provider=value)) == value

    def test_none_inherits_the_llm_provider(self) -> None:
        """The judge follows the model the deployment already trusts.

        Asserted explicitly against `anthropic`, not the module default, so
        an implementation that merely returned the default would fail here
        rather than passing by coincidence.
        """
        service = _svc(
            judge_provider=None,
            llm=types.SimpleNamespace(provider='anthropic', model=None),
        )
        assert resolve_judge_provider(service) == 'anthropic'

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_falls_back_to_the_default(
        self, label: str, service: object,
    ) -> None:
        assert resolve_judge_provider(service) == _DEFAULT_JUDGE_PROVIDER, label

    @pytest.mark.parametrize('value', ['gemini', '', 42, True, []])
    def test_an_unknown_provider_falls_back_rather_than_being_honoured(
        self, value: object,
    ) -> None:
        """A provider string no arm implements would fail every single write.

        Falling back is right here and RAISING is wrong: this resolver runs on
        the write path, where C1 forbids raising. The unresolvable-provider
        raise lives in the fan-out (`judge_write`), which IS inside
        `triage_write`'s fail-open arm.
        """
        service = _svc(
            judge_provider=value,
            llm=types.SimpleNamespace(provider=None, model=None),
        )
        assert resolve_judge_provider(service) == _DEFAULT_JUDGE_PROVIDER

    def test_an_unknown_llm_provider_falls_back_to_the_module_default(self) -> None:
        service = _svc(
            judge_provider=None,
            llm=types.SimpleNamespace(provider='gemini', model=None),
        )
        assert resolve_judge_provider(service) == _DEFAULT_JUDGE_PROVIDER


class TestResolveJudgeModel:
    """`judge_model` — pinned, else INHERITED from `llm.model`."""

    def test_a_configured_model_is_used(self) -> None:
        assert resolve_judge_model(_svc(judge_model='gpt-4.1-nano')) == 'gpt-4.1-nano'

    def test_none_inherits_the_llm_model(self) -> None:
        service = _svc(
            judge_model=None,
            llm=types.SimpleNamespace(provider=None, model='claude-3-5-haiku-latest'),
        )
        assert resolve_judge_model(service) == 'claude-3-5-haiku-latest'

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_falls_back_to_the_default(
        self, label: str, service: object,
    ) -> None:
        assert resolve_judge_model(service) == _DEFAULT_JUDGE_MODEL, label

    @pytest.mark.parametrize('value', ['', '   ', 42, True, [], object()])
    def test_a_non_string_or_empty_model_falls_back(self, value: object) -> None:
        """An empty model name reaches the SDK as a 404 on every write."""
        service = _svc(
            judge_model=value,
            llm=types.SimpleNamespace(provider=None, model=None),
        )
        assert resolve_judge_model(service) == _DEFAULT_JUDGE_MODEL

    def test_a_pinned_foreign_provider_does_not_borrow_the_llm_model(self) -> None:
        """The documented cross-provider pin must not post an openai id to anthropic.

        `judge_provider`'s schema description explicitly invites pinning the
        judge away from the rest of the server, and `judge_model` ships as
        `null`. Inheriting `llm.model` unconditionally would send
        `gpt-4o-mini` to `anthropic.messages.create` on THIS deployment
        (llm.provider=openai) — a 404 on every middle-band write, i.e. a total
        judge outage counted as a fail-open on every write and escalated as a
        storm whose stated cause is not what is wrong. That is the same
        outage the blank-name fallback above exists to prevent, arriving by a
        schema-VALID door.
        """
        service = _svc(
            judge_provider='anthropic',
            judge_model=None,
            llm=types.SimpleNamespace(provider='openai', model='gpt-4o-mini'),
        )
        assert resolve_judge_provider(service) == 'anthropic'
        assert resolve_judge_model(service) != 'gpt-4o-mini'
        assert resolve_judge_model(service) == _DEFAULT_MODEL_BY_PROVIDER['anthropic']

    def test_the_mirror_pin_does_not_borrow_either(self) -> None:
        """Symmetric: an anthropic-configured server with the judge on openai."""
        service = _svc(
            judge_provider='openai',
            judge_model=None,
            llm=types.SimpleNamespace(
                provider='anthropic', model='claude-3-5-haiku-latest',
            ),
        )
        assert resolve_judge_model(service) == _DEFAULT_MODEL_BY_PROVIDER['openai']

    def test_every_known_provider_has_a_default_model(self) -> None:
        """A provider with no entry would fall back to the OTHER vendor's id.

        `_DEFAULT_MODEL_BY_PROVIDER.get(provider, _DEFAULT_JUDGE_MODEL)` is a
        safe shape only while every arm `_call_llm` implements is a key here;
        a third arm added without an entry silently reintroduces the 404.
        """
        for provider in _KNOWN_PROVIDERS:
            assert _DEFAULT_MODEL_BY_PROVIDER.get(provider), provider

    def test_an_agreeing_provider_still_inherits(self) -> None:
        """The pin only SKIPS the inheritance when the two vendors differ."""
        service = _svc(
            judge_provider='openai',
            judge_model=None,
            llm=types.SimpleNamespace(provider='openai', model='gpt-4.1-nano'),
        )
        assert resolve_judge_model(service) == 'gpt-4.1-nano'

    def test_an_explicit_pin_wins_over_the_per_provider_default(self) -> None:
        """Skipping the inheritance must not also override an operator's pin."""
        service = _svc(
            judge_provider='anthropic',
            judge_model='claude-sonnet-4-5',
            llm=types.SimpleNamespace(provider='openai', model='gpt-4o-mini'),
        )
        assert resolve_judge_model(service) == 'claude-sonnet-4-5'


class TestResolveJudgeTimeout:
    """The timeout is new to this codebase and it is not optional.

    No LLM call anywhere in fused-memory sets one today, and the openai SDK
    default is 600 seconds. On the SYNCHRONOUS `add_memory` write path that is
    a wedge, not a degradation — the caller waits ten minutes for a write that
    contract C1 promises never to block.
    """

    def test_the_default_is_bounded_well_under_the_sdk_default(self) -> None:
        assert 0 < _DEFAULT_JUDGE_TIMEOUT_SECONDS <= 60

    def test_the_schema_default_is_the_fallback_and_what_config_yaml_ships(self) -> None:
        """The schema field is the default's one home; its description says why.

        The resolver's fallback derives from it, and the shipped config.yaml
        (read here through the conftest's CONFIG_PATH pin) restates it, so the
        yaml is the one copy that can drift.
        """
        schema_default = WriteTriageConfig.model_fields['judge_timeout_seconds'].default

        assert schema_default == 15.0
        assert resolve_judge_timeout(object()) == schema_default
        assert FusedMemoryConfig().write_triage.judge_timeout_seconds == schema_default

    @pytest.mark.parametrize('value', [1, 2.5, 30, 0.01])
    def test_a_configured_positive_number_is_used(self, value: float) -> None:
        assert resolve_judge_timeout(_svc(judge_timeout_seconds=value)) == value

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_falls_back_to_the_default(
        self, label: str, service: object,
    ) -> None:
        assert resolve_judge_timeout(service) == _DEFAULT_JUDGE_TIMEOUT_SECONDS, label

    @pytest.mark.parametrize('value', [0, 0.0, -1, -2.5, True, False, '10', [], None])
    def test_a_non_positive_or_non_numeric_timeout_falls_back(
        self, value: object,
    ) -> None:
        """A zero timeout fails EVERY call and reads as a total judge outage.

        Honouring it would turn a config typo into a permanent storm
        escalation whose stated cause (a broken judge) is not what is wrong.
        `bool` is excluded for the usual reason: `True` would resolve to a
        one-second budget with nothing to explain it.
        """
        service = _svc(judge_timeout_seconds=value)
        assert resolve_judge_timeout(service) == _DEFAULT_JUDGE_TIMEOUT_SECONDS


class TestResolveJudgeCandidateCount:
    """How many candidates reach the prompt — PRD C1's "top 3-5"."""

    def test_the_default_is_the_top_of_the_prd_range(self) -> None:
        assert _DEFAULT_JUDGE_CANDIDATE_COUNT == 5

    def test_a_configured_int_is_used(self) -> None:
        assert resolve_judge_candidate_count(_svc(judge_candidate_count=3)) == 3

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_falls_back_to_the_default(
        self, label: str, service: object,
    ) -> None:
        assert (
            resolve_judge_candidate_count(service) == _DEFAULT_JUDGE_CANDIDATE_COUNT
        ), label

    @pytest.mark.parametrize('value', [0, -1, 2.5, '5', True, False, [], None])
    def test_a_non_positive_or_non_int_count_falls_back(self, value: object) -> None:
        """A zero count would empty the slate and answer `stored` every time."""
        service = _svc(judge_candidate_count=value)
        assert (
            resolve_judge_candidate_count(service) == _DEFAULT_JUDGE_CANDIDATE_COUNT
        )


class TestResolveJudgeFieldChars:
    """The per-field character cap the judge reads each record through."""

    def test_a_configured_int_is_used(self) -> None:
        assert resolve_judge_field_chars(_svc(judge_field_chars=2_000)) == 2_000

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_falls_back_to_the_default(
        self, label: str, service: object,
    ) -> None:
        assert resolve_judge_field_chars(service) == _DEFAULT_JUDGE_FIELD_CHARS, label

    @pytest.mark.parametrize('value', [0, -1, 2.5, '4000', True, False, [], None])
    def test_a_non_positive_or_non_int_cap_falls_back(self, value: object) -> None:
        """A zero cap would elide every field to nothing — empty records, every write."""
        service = _svc(judge_field_chars=value)
        assert resolve_judge_field_chars(service) == _DEFAULT_JUDGE_FIELD_CHARS

    def test_the_shipped_config_resolves_to_the_fallback(self) -> None:
        """config.yaml, read through the conftest's CONFIG_PATH pin, ships the default."""
        shipped = types.SimpleNamespace(config=FusedMemoryConfig())

        assert resolve_judge_field_chars(shipped) == _DEFAULT_JUDGE_FIELD_CHARS


class TestResolveJudgeReasoningEffort:
    """`judge_reasoning_effort` — sent only when set; ``None`` omits the parameter."""

    @pytest.mark.parametrize('value', ['none', 'low', 'medium', 'high'])
    def test_a_configured_effort_is_used(self, value: str) -> None:
        assert resolve_judge_reasoning_effort(_svc(judge_reasoning_effort=value)) == value

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_omits_the_parameter(
        self, label: str, service: object,
    ) -> None:
        assert resolve_judge_reasoning_effort(service) is None, label

    @pytest.mark.parametrize(
        'value', ['minimal', 'LOW', 'xhigh', '', 1, True, None, []],
    )
    def test_an_out_of_set_effort_omits_the_parameter(self, value: object) -> None:
        """A value the API would reject on every call is not sent at all."""
        service = _svc(judge_reasoning_effort=value)
        assert resolve_judge_reasoning_effort(service) is None


class _EndpointOverride(NamedTuple):
    """One of the judge's endpoint override leaves and the SDK kwarg it replaces."""

    resolver: Callable[[object], str | None]
    leaf: str
    kwarg: str
    sample: str


@pytest.fixture(
    params=[
        _EndpointOverride(
            resolve_judge_api_url, 'judge_api_url', 'base_url', 'http://localhost:8080/v1',
        ),
        _EndpointOverride(resolve_judge_api_key, 'judge_api_key', 'api_key', 'sk-judge'),
    ],
    ids=['api_url', 'api_key'],
)
def endpoint_override(request: pytest.FixtureRequest) -> _EndpointOverride:
    return request.param


class TestResolveJudgeEndpointOverrides:
    """`judge_api_url` / `judge_api_key` — the judge's OWN endpoint and key, else None meaning INHERIT.

    None is not a default: it hands the choice back to
    `llm.providers.<provider>.api_url` / `.api_key` (and through the key to the
    SDK's environment fallback), the same inheritance `judge_provider` and
    `judge_model` use. Both leaves share one rule.
    """

    def test_a_configured_value_is_used_verbatim(
        self, endpoint_override: _EndpointOverride,
    ) -> None:
        service = _svc(**{endpoint_override.leaf: endpoint_override.sample})
        assert endpoint_override.resolver(service) == endpoint_override.sample

    @pytest.mark.parametrize(
        ('label', 'service'), _MISSING_HOPS,
        ids=[label for label, _ in _MISSING_HOPS],
    )
    def test_a_missing_hop_inherits(
        self, endpoint_override: _EndpointOverride, label: str, service: object,
    ) -> None:
        assert endpoint_override.resolver(service) is None, label

    @pytest.mark.parametrize('value', ['', '   ', None, 0, b'bytes', True, []])
    def test_a_blank_or_non_string_value_inherits(
        self, endpoint_override: _EndpointOverride, value: object,
    ) -> None:
        """A blank base_url fails every call and a blank api_key 401s every call.

        Either reads as a judge outage rather than as the cleared leaf it is,
        which is why `_provider_credentials` refuses to forward a blank
        credential too: the operator who cleared the leaf is asking for the
        provider's own value back.
        """
        service = _svc(**{endpoint_override.leaf: value})
        assert endpoint_override.resolver(service) is None

    def test_the_schema_default_inherits(self, endpoint_override: _EndpointOverride) -> None:
        assert getattr(WriteTriageConfig(), endpoint_override.leaf) is None

    @pytest.mark.parametrize('value', ['', '   '])
    def test_the_schema_stores_a_blank_value_as_inherit(
        self, endpoint_override: _EndpointOverride, value: str,
    ) -> None:
        config = WriteTriageConfig.model_validate({endpoint_override.leaf: value})
        assert getattr(config, endpoint_override.leaf) is None


class TestEveryResolverReadsLive:
    """Nothing is captured at import or construction.

    This is the precondition that makes the green-tier RELOADABLE_FIELDS
    registration REAL rather than restart-only in disguise: `apply_reload`
    mutates the shared config object IN PLACE, and a captured value cannot
    observe an in-place mutation. A kill switch sitting in the allowlist while
    silently requiring a restart is worse than no kill switch, because the
    operator believes they turned it off.

    Same property `test_write_triage.py::test_the_flag_is_read_live_not_captured`
    pins for leaf beta.
    """

    @pytest.mark.parametrize(
        ('resolver', 'attr', 'first', 'second'),
        [
            (resolve_judge_enabled, 'judge_enabled', True, False),
            (resolve_judge_provider, 'judge_provider', 'openai', 'anthropic'),
            (resolve_judge_model, 'judge_model', 'model-a', 'model-b'),
            (resolve_judge_timeout, 'judge_timeout_seconds', 5.0, 12.0),
            (resolve_judge_candidate_count, 'judge_candidate_count', 3, 4),
            (resolve_judge_reasoning_effort, 'judge_reasoning_effort', 'low', 'high'),
            (resolve_judge_field_chars, 'judge_field_chars', 1_200, 4_000),
            (
                resolve_judge_api_url, 'judge_api_url',
                'http://a.example/v1', 'http://b.example/v1',
            ),
            (resolve_judge_api_key, 'judge_api_key', 'sk-a', 'sk-b'),
        ],
        ids=[
            'enabled', 'provider', 'model', 'timeout', 'candidate_count',
            'reasoning_effort', 'field_chars', 'api_url', 'api_key',
        ],
    )
    def test_a_mutation_is_observed_on_the_very_next_call(
        self, resolver, attr: str, first: object, second: object,
    ) -> None:
        service = _svc(**{attr: first})
        assert resolver(service) == first
        setattr(service.config.write_triage, attr, second)
        assert resolver(service) == second


# ---------------------------------------------------------------------------
# the async entry point
# ---------------------------------------------------------------------------


def _incomplete_openai_client(content: str, reason: str) -> MagicMock:
    """A Responses answer the provider marked ``incomplete`` for *reason*."""
    client = _openai_client(content, status='incomplete')
    client.responses.create.return_value.incomplete_details = types.SimpleNamespace(
        reason=reason,
    )
    return client


def _openai_client(
    content: str | None, usage: object = None, status: str = 'completed',
) -> MagicMock:
    """A fake ``AsyncOpenAI`` whose Responses API answers *content*.

    The response is plain namespaces in the SDK ``Response``'s shape
    (``output_text``, ``usage``, ``status``, ``incomplete_details``), so an
    unset *usage* reports none rather than an auto-generated Mock. The chat
    endpoint is a bare ``AsyncMock``, so a call on the wrong arm is visible.
    """
    client = sdk_client_double()
    client.responses.create = AsyncMock(return_value=types.SimpleNamespace(
        output_text=content, usage=usage, status=status, incomplete_details=None,
    ))
    client.chat.completions.create = AsyncMock()
    return client


def _chat_client(content: str | None, usage: object = None) -> MagicMock:
    """A fake ``AsyncOpenAI`` for an ``openai_generic`` endpoint: chat.completions only.

    Same construction shape as ``_sdk_client_stubs.py::completion_client`` — the
    established openai double in this repo, plus the async-CM protocol the
    client is used through. Without *usage* the response's ``usage`` is the
    unspecced Mock's own auto-attribute, which reports no usable usage.
    """
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    if usage is not None:
        response.usage = usage
    client = sdk_client_double()
    client.chat.completions.create = AsyncMock(return_value=response)
    client.responses.create = AsyncMock()
    return client


@dataclass
class FakeAnthropicTextBlock:
    """Fake Anthropic TextBlock.

    A hand-rolled dataclass rather than a ``MagicMock``, copying
    ``test_judge.py``: ``MagicMock`` treats ``.name`` specially, which makes
    content blocks the one place a mock silently misbehaves.
    """

    type: str = 'text'
    text: str = ''


def _anthropic_client(blocks: list[FakeAnthropicTextBlock]) -> MagicMock:
    """A fake ``AsyncAnthropic`` whose ``messages.create`` yields *blocks*."""
    response = MagicMock()
    response.content = blocks
    client = sdk_client_double()
    client.messages.create = AsyncMock(return_value=response)
    return client


def _hanging_sdk(**_constructor_kwargs: Any) -> MagicMock:
    """An `openai.AsyncOpenAI` stand-in whose call outlasts a test-sized judge budget."""

    async def _hang(*_args, **_kwargs):
        await asyncio.sleep(5)

    client = sdk_client_double()
    client.responses.create = AsyncMock(side_effect=_hang)
    return client


def _judge_svc(provider: str = 'openai', **write_triage) -> types.SimpleNamespace:
    """A service double configured for the judge, with an llm section."""
    write_triage.setdefault('judge_provider', provider)
    write_triage.setdefault('judge_model', 'test-model')
    return _svc(
        llm=types.SimpleNamespace(
            provider=provider, model='inherited-model', providers=None,
        ),
        **write_triage,
    )


def _compat_svc(**write_triage) -> types.SimpleNamespace:
    """A judge service whose OpenAI endpoint serves chat.completions only."""
    service = _judge_svc(**write_triage)
    service.config.llm.client_class = 'openai_generic'
    return service


def _creds_svc(**providers: object) -> types.SimpleNamespace:
    """A service double carrying an `llm.providers.<name>` section per kwarg."""
    return types.SimpleNamespace(
        config=types.SimpleNamespace(
            write_triage=types.SimpleNamespace(),
            llm=types.SimpleNamespace(
                provider='openai',
                model='m',
                providers=types.SimpleNamespace(**providers),
            ),
        ),
    )


class TestProviderCredentials:
    """The config -> SDK-kwargs hop, which had no coverage at all.

    Replacing the whole body of `_provider_credentials` with `return {}` left
    the suite green, so neither the `api_url` -> `base_url` RENAME nor the
    `api_key` passthrough was pinned by anything. The rename is the part that
    matters: both SDKs take `base_url`, so forwarding `api_url` verbatim is a
    `TypeError` inside `_call_llm` — landing in `triage_write`'s fail-open arm
    as a counted failure on every middle-band write, for a deployment that
    pins a local OpenAI-compatible endpoint.
    """

    def test_a_configured_section_maps_onto_the_sdk_kwarg_names(self) -> None:
        """`api_url` becomes `base_url`; `api_key` keeps its name."""
        service = _creds_svc(
            openai=types.SimpleNamespace(
                api_key='sk-pinned', api_url='http://localhost:8000/v1',
            ),
        )
        assert _provider_credentials(service, 'openai').client_kwargs == {
            'api_key': 'sk-pinned',
            'base_url': 'http://localhost:8000/v1',
        }

    def test_either_leaf_alone_is_forwarded(self) -> None:
        """Pinning a key without an endpoint (and vice versa) is a real config."""
        key_only = _creds_svc(openai=types.SimpleNamespace(api_key='sk-only'))
        assert _provider_credentials(key_only, 'openai').client_kwargs == {
            'api_key': 'sk-only',
        }
        url_only = _creds_svc(anthropic=types.SimpleNamespace(api_url='http://h/v1'))
        assert _provider_credentials(url_only, 'anthropic').client_kwargs == {
            'base_url': 'http://h/v1',
        }

    @pytest.mark.parametrize(
        ('label', 'service'),
        [
            ('no providers section', _svc(llm=types.SimpleNamespace(
                provider='openai', model='m', providers=None,
            ))),
            ('no entry for this provider', _creds_svc(
                anthropic=types.SimpleNamespace(api_key='sk-other'),
            )),
            ('entry with neither leaf', _creds_svc(
                openai=types.SimpleNamespace(),
            )),
            ('no llm section', _svc()),
            ('unspecced mock', Mock()),
        ],
        ids=['no-providers', 'other-provider-only', 'empty-entry',
             'no-llm', 'unspecced-mock'],
    )
    def test_an_unconfigured_provider_yields_an_empty_dict(
        self, label: str, service: object,
    ) -> None:
        """Empty is a FIRST-CLASS result: both SDKs fall back to the env.

        That is how this deployment is actually configured (`OPENAI_API_KEY`
        in the shell, nothing in config.yaml), so raising here would break the
        shipped path rather than a misconfigured one. `other-provider-only`
        also pins that a sibling provider's key is not handed to the arm that
        was actually selected.
        """
        assert _provider_credentials(service, 'openai').client_kwargs == {}, label

    @pytest.mark.parametrize('value', ['', None, 0, b'sk-bytes', object()])
    def test_a_blank_or_non_string_leaf_is_not_forwarded(self, value: object) -> None:
        """An empty string must not be sent as a credential.

        `AsyncOpenAI(api_key='')` does NOT fall back to the environment — it
        authenticates with an empty key and 401s, which reads as an outage
        rather than as the empty-leaf config that caused it. Dropping it
        restores the env fallback, which is the behaviour an operator who
        cleared the leaf is asking for.
        """
        service = _creds_svc(
            openai=types.SimpleNamespace(api_key=value, api_url=value),
        )
        assert _provider_credentials(service, 'openai').client_kwargs == {}

    @pytest.mark.parametrize(
        ('provider', 'client_class', 'serves_responses_api'),
        [
            ('openai', None, True),
            ('openai', 'openai', True),
            ('openai', 'openai_generic', False),
            ('anthropic', None, False),
            ('anthropic', 'openai', False),
            ('anthropic', 'openai_generic', False),
        ],
        ids=[
            'openai-absent', 'openai-openai', 'openai-generic',
            'anthropic-absent', 'anthropic-openai', 'anthropic-generic',
        ],
    )
    def test_the_capability_flag_follows_llm_client_class(
        self, provider: str, client_class: str | None, serves_responses_api: bool,
    ) -> None:
        """`llm.client_class` is the deployment's declaration of what the endpoint speaks."""
        service = _creds_svc(openai=types.SimpleNamespace(api_url='http://h/v1'))
        if client_class is not None:
            service.config.llm.client_class = client_class

        creds = _provider_credentials(service, provider)

        assert creds.serves_responses_api is serves_responses_api

    def test_the_shipped_config_serves_the_responses_api_despite_its_base_url(
        self,
    ) -> None:
        """The shipped config.yaml ALWAYS sets a base_url for openai.

        `llm.providers.openai.api_url` is `${OPENAI_API_URL:https://api.openai.com/v1}`,
        so a "base_url present => compat endpoint" rule would have routed
        production to chat.completions and defeated the Responses arm.
        """
        service = types.SimpleNamespace(config=FusedMemoryConfig())

        creds = _provider_credentials(service, 'openai')

        assert creds.client_kwargs.get('base_url')
        assert creds.serves_responses_api is True

    @pytest.mark.asyncio
    async def test_the_credentials_reach_the_sdk_constructor(self) -> None:
        """The resolved kwargs are what the client is actually built with."""
        service = _creds_svc(
            openai=types.SimpleNamespace(api_key='sk-wire', api_url='http://h/v1'),
        )
        service.config.write_triage = types.SimpleNamespace(
            judge_provider='openai', judge_model='test-model',
        )
        client = _openai_client(_payload('distinct'))
        with patch('openai.AsyncOpenAI', return_value=client) as ctor:
            await judge_write(
                memory_service=service,
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert ctor.call_args.kwargs == {
            'api_key': 'sk-wire', 'base_url': 'http://h/v1', 'max_retries': 0,
        }


_MAIN_URL = 'https://main.example/v1'
_JUDGE_URL = 'http://localhost:8080/v1'


def _real_config(
    judge_api_url: str | None, judge_api_key: str | None = None,
) -> FusedMemoryConfig:
    """One REAL config shared by the judge and the main LLM arm.

    Built the way `conftest.py::mock_config` builds its llm section. The
    write_triage leaves are assigned after construction rather than merged
    through init kwargs, so the rest of that section stays the shipped one.
    Both endpoint leaves are ALWAYS assigned, even as None: the shipped values
    come from the environment, which server/main.py's import-time
    load_dotenv() can fill from the main checkout's .env.
    """
    cfg = FusedMemoryConfig(
        llm=LLMConfig(
            provider='openai',
            model='gpt-4o-mini',
            providers=LLMProvidersConfig(
                openai=OpenAIProviderConfig(api_key='sk-main', api_url=_MAIN_URL),
            ),
        ),
        routing=RoutingConfig(
            use_heuristics=False, llm_fallback=True, confidence_threshold=0.7,
        ),
    )
    object.__setattr__(cfg.write_triage, 'judge_provider', 'openai')
    object.__setattr__(cfg.write_triage, 'judge_api_url', judge_api_url)
    object.__setattr__(cfg.write_triage, 'judge_api_key', judge_api_key)
    return cfg


async def _judge_once(memory_service: object, provider: str = 'openai') -> MagicMock:
    """Run one judge_write on *provider*'s arm; return the patched SDK constructor."""
    if provider == 'anthropic':
        target = 'anthropic.AsyncAnthropic'
        client = _anthropic_client([FakeAnthropicTextBlock(text=_payload('distinct'))])
    else:
        target, client = 'openai.AsyncOpenAI', _openai_client(_payload('distinct'))
    with patch(target, return_value=client) as ctor:
        await judge_write(
            memory_service=memory_service,
            content='c', project_id='p',
            decision=_decision('m1'), candidates=[_result('m1', 0.80)],
        )
    return ctor


def _leaves_svc(
    provider: str, section: object | None = None, **judge_leaves: object,
) -> types.SimpleNamespace:
    """A judge on *provider* whose `llm.providers.<provider>` is *section*."""
    service = _creds_svc(**({} if section is None else {provider: section}))
    service.config.write_triage = types.SimpleNamespace(
        judge_provider=provider, judge_model='test-model', **judge_leaves,
    )
    return service


def _provider_pair() -> types.SimpleNamespace:
    return types.SimpleNamespace(api_key='sk-p', api_url=_MAIN_URL)


class TestTheJudgeEndpointLeavesReachTheClient:
    """Each override leaf replaces only its own half of the provider's pair, on both arms.

    Asserted on the SDK constructor `judge_write` builds, so the pin is on
    behaviour rather than on `_provider_credentials`'s signature.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize('provider', ['openai', 'anthropic'])
    async def test_a_judge_leaf_replaces_only_its_half_of_the_provider_pair(
        self, provider: str, endpoint_override: _EndpointOverride,
    ) -> None:
        service = _leaves_svc(
            provider, _provider_pair(),
            **{endpoint_override.leaf: endpoint_override.sample},
        )
        ctor = await _judge_once(service, provider)
        assert ctor.call_args.kwargs == {
            'api_key': 'sk-p', 'base_url': _MAIN_URL, 'max_retries': 0,
            endpoint_override.kwarg: endpoint_override.sample,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize('provider', ['openai', 'anthropic'])
    async def test_a_judge_leaf_applies_with_no_provider_section(
        self, provider: str, endpoint_override: _EndpointOverride,
    ) -> None:
        service = _leaves_svc(
            provider, **{endpoint_override.leaf: endpoint_override.sample},
        )
        ctor = await _judge_once(service, provider)
        assert ctor.call_args.kwargs == {
            endpoint_override.kwarg: endpoint_override.sample, 'max_retries': 0,
        }

    @pytest.mark.asyncio
    async def test_the_judge_url_and_key_together_replace_the_provider_pair(self) -> None:
        service = _leaves_svc(
            'openai', _provider_pair(), judge_api_url=_JUDGE_URL, judge_api_key='sk-judge',
        )
        ctor = await _judge_once(service)
        assert ctor.call_args.kwargs == {
            'api_key': 'sk-judge', 'base_url': _JUDGE_URL, 'max_retries': 0,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize('value', [None, '', '   ', 0, b'bytes'])
    async def test_an_unset_or_blank_judge_leaf_inherits_byte_for_byte(
        self, endpoint_override: _EndpointOverride, value: object,
    ) -> None:
        """Null reproduces today's credentials exactly."""
        service = _leaves_svc('openai', _provider_pair(), **{endpoint_override.leaf: value})
        ctor = await _judge_once(service)
        assert ctor.call_args.kwargs == {
            'api_key': 'sk-p', 'base_url': _MAIN_URL, 'max_retries': 0,
        }


def _unique_url() -> str:
    """A judge URL no earlier test used, so the route it gives is a change."""
    return f'http://judge-{uuid.uuid4().hex}.example:8317/v1'


class TestTheJudgeRouteIsLogged:
    """One INFO line names the judge's route and the leaf behind each credential, whenever it changes.

    The two endpoint leaves inherit independently, so a half-set plan-proxy
    pair or a fallen-back route would otherwise leave no trace.
    """

    @staticmethod
    async def _route_lines(service: object, caplog: pytest.LogCaptureFixture) -> list[str]:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=judge_module.logger.name):
            await _judge_once(service)
        return [
            record.getMessage() for record in caplog.records
            if 'judge route' in record.getMessage()
        ]

    @pytest.mark.asyncio
    async def test_the_line_names_the_host_and_both_judge_leaves_never_the_key(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        url = _unique_url()
        service = _leaves_svc(
            'openai', _provider_pair(), judge_api_url=url, judge_api_key='sk-judge-secret',
        )

        [line] = await self._route_lines(service, caplog)

        assert url.split('/')[2] in line, line
        assert 'base_url from write_triage.judge_api_url' in line, line
        assert 'api_key from write_triage.judge_api_key' in line, line
        assert 'sk-judge-secret' not in caplog.text

    @pytest.mark.asyncio
    async def test_a_half_set_pair_names_the_inherited_key(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        service = _leaves_svc('openai', _provider_pair(), judge_api_url=_unique_url())

        [line] = await self._route_lines(service, caplog)

        assert 'base_url from write_triage.judge_api_url' in line, line
        assert 'api_key from llm.providers.openai.api_key' in line, line
        assert 'sk-p' not in caplog.text

    @pytest.mark.asyncio
    async def test_no_configured_credential_names_the_sdk_environment(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        await self._route_lines(_leaves_svc('openai', judge_api_url=_unique_url()), caplog)

        [line] = await self._route_lines(_leaves_svc('openai'), caplog)

        assert 'the SDK default endpoint' in line, line
        assert 'api_key from the SDK environment' in line, line

    @pytest.mark.asyncio
    async def test_an_unchanged_route_is_not_logged_again_and_a_changed_one_is(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        service = _leaves_svc('openai', _provider_pair(), judge_api_url=_unique_url())
        assert len(await self._route_lines(service, caplog)) == 1

        assert await self._route_lines(service, caplog) == []

        service.config.write_triage.judge_api_url = _unique_url()
        assert len(await self._route_lines(service, caplog)) == 1


_PLAN_PROXY_VARS = ('OPENAI_PLAN_PROXY_URL', 'OPENAI_PLAN_PROXY_KEY')


class TestTheShippedJudgeRoute:
    """The tracked config.yaml routes the judge by the plan-proxy variables.

    Each test sets or deletes both variables itself: server/main.py's
    import-time load_dotenv() can inject the main checkout's .env into this process.
    """

    @pytest.mark.asyncio
    async def test_with_the_plan_proxy_variables_set_the_judge_is_routed_to_the_proxy(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv('OPENAI_PLAN_PROXY_URL', 'http://127.0.0.1:8317/v1')
        monkeypatch.setenv('OPENAI_PLAN_PROXY_KEY', 'sk-fm-plan-proxy')
        monkeypatch.setenv('OPENAI_API_KEY', 'sk-api')

        ctor = await _judge_once(types.SimpleNamespace(config=FusedMemoryConfig()))

        assert ctor.call_args.kwargs == {
            'api_key': 'sk-fm-plan-proxy', 'base_url': 'http://127.0.0.1:8317/v1',
            'max_retries': 0,
        }
        request = ctor.return_value.responses.create.call_args.kwargs
        assert request['model'] == 'gpt-6.1-sol'
        assert request['reasoning'] == {'effort': 'low'}

    @pytest.mark.asyncio
    async def test_with_the_plan_proxy_variables_unset_the_judge_inherits_the_provider_pair(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for name in (*_PLAN_PROXY_VARS, 'OPENAI_API_URL'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('OPENAI_API_KEY', 'sk-api')
        service = types.SimpleNamespace(config=FusedMemoryConfig())

        assert resolve_judge_api_url(service) is None
        assert resolve_judge_api_key(service) is None
        ctor = await _judge_once(service)
        assert ctor.call_args.kwargs == {
            'api_key': 'sk-api', 'base_url': 'https://api.openai.com/v1', 'max_retries': 0,
        }


class TestTheJudgeEndpointOnOneRealConfig:
    """`judge_api_url` and `judge_api_key` on one real FusedMemoryConfig shared with the classifier.

    The judge's client is built on the judge URL and key (each inheriting the
    provider's when unset), the add_memory classifier built from the same
    config is never handed either, and a reload reaches the judge's next client.
    """

    @pytest.mark.asyncio
    async def test_the_judge_client_gets_the_judge_url_and_the_classifier_never_does(
        self, monkeypatch,
    ) -> None:
        cfg = _real_config(judge_api_url=_JUDGE_URL)

        judge_ctor = await _judge_once(types.SimpleNamespace(config=cfg))
        assert judge_ctor.call_args.kwargs['base_url'] == _JUDGE_URL
        assert judge_ctor.call_args.kwargs['api_key'] == 'sk-main'

        with mock_openai_server() as server:
            monkeypatch.delenv('OPENAI_BASE_URL', raising=False)
            monkeypatch.delenv('OPENAI_API_BASE', raising=False)
            cfg.routing.openai_api_url = server.base_url
            server.chat_content = '{"primary": "procedural_knowledge", "confidence": 0.9}'
            classifier = WriteClassifier(cfg)
            try:
                result = await classifier.classify('some content')
            finally:
                await classifier.close()

            assert result.primary is MemoryCategory.procedural_knowledge
            assert len(server.requests_to('/chat/completions')) == 1

        assert cfg.llm.providers.openai is not None
        assert cfg.llm.providers.openai.api_url == _MAIN_URL

    @pytest.mark.asyncio
    async def test_a_hot_reloaded_judge_url_reaches_the_next_client(self) -> None:
        memory_service = types.SimpleNamespace(config=_real_config(judge_api_url=None))
        before = await _judge_once(memory_service)
        assert before.call_args.kwargs['base_url'] == _MAIN_URL

        report = apply_reload(
            memory_service.config, _real_config(judge_api_url=_JUDGE_URL),
        )
        assert 'write_triage.judge_api_url' in report['applied']

        # The SAME service object, no reconstruction and no restart.
        after = await _judge_once(memory_service)
        assert after.call_args.kwargs['base_url'] == _JUDGE_URL

    @pytest.mark.asyncio
    async def test_the_judge_key_reaches_the_wire_and_the_classifier_keeps_the_provider_key(
        self, monkeypatch,
    ) -> None:
        """Real SDK, real socket: each arm authenticates with its own key."""
        monkeypatch.delenv('OPENAI_BASE_URL', raising=False)
        monkeypatch.delenv('OPENAI_API_BASE', raising=False)
        with mock_openai_server() as server:
            server.set_response(
                '/responses', responses_body('{"verdict": "distinct", "candidate_id": null}'),
            )
            cfg = _real_config(judge_api_url=server.base_url, judge_api_key='sk-plan-proxy')

            await judge_write(
                memory_service=types.SimpleNamespace(config=cfg),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )

            judge_requests = server.requests_to('/responses')
            assert len(judge_requests) == 1
            judge_headers = {k.lower(): v for k, v in judge_requests[0]['headers'].items()}
            assert judge_headers['authorization'] == 'Bearer sk-plan-proxy'
            assert judge_requests[0]['json_body']['text']['format']['type'] == 'json_object'

            cfg.routing.openai_api_url = server.base_url
            server.chat_content = '{"primary": "procedural_knowledge", "confidence": 0.9}'
            classifier = WriteClassifier(cfg)
            try:
                await classifier.classify('some content')
            finally:
                await classifier.close()

            classifier_requests = server.requests_to('/chat/completions')
            assert len(classifier_requests) == 1
            classifier_headers = {
                k.lower(): v for k, v in classifier_requests[0]['headers'].items()
            }
            assert classifier_headers['authorization'] == 'Bearer sk-main'

        assert cfg.llm.providers.openai is not None
        assert cfg.llm.providers.openai.api_key == 'sk-main'

    @pytest.mark.asyncio
    async def test_a_hot_reloaded_judge_key_reaches_the_next_client(self) -> None:
        memory_service = types.SimpleNamespace(config=_real_config(judge_api_url=None))
        before = await _judge_once(memory_service)
        assert before.call_args.kwargs['api_key'] == 'sk-main'

        report = apply_reload(
            memory_service.config,
            _real_config(judge_api_url=None, judge_api_key='sk-plan-proxy'),
        )
        assert 'write_triage.judge_api_key' in report['applied']

        # The SAME service object, no reconstruction and no restart.
        after = await _judge_once(memory_service)
        assert after.call_args.kwargs['api_key'] == 'sk-plan-proxy'


class TestTheVerdictCarriesTheCallsUsage:
    """The provider's per-call usage rides on the verdict, so a write can be priced.

    Usage is metadata about a call that already succeeded: an unreadable usage
    must never turn a good verdict into a fail-open.
    """

    @pytest.mark.asyncio
    async def test_the_anthropic_arm_reports_its_usage(self) -> None:
        client = _anthropic_client(
            [FakeAnthropicTextBlock(text=_payload('contests', 'm1'))],
        )
        client.messages.create.return_value.usage = types.SimpleNamespace(
            input_tokens=700, output_tokens=30,
        )
        with patch('anthropic.AsyncAnthropic', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc('anthropic'),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert verdict.usage == JudgeUsage(700, 30, None)
        assert (verdict.outcome, verdict.candidate_id) == (OUTCOME_CONTESTED, 'm1')

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'response_usage',
        [
            pytest.param({}, id='absent'),
            pytest.param({'usage': None}, id='None'),
            pytest.param({'usage': MagicMock()}, id='unspecced mock'),
            pytest.param(
                {'usage': types.SimpleNamespace(input_tokens=True, output_tokens=40)},
                id='a bool count',
            ),
            pytest.param(
                {'usage': types.SimpleNamespace(input_tokens='850', output_tokens=40)},
                id='a str count',
            ),
        ],
    )
    async def test_an_unreadable_usage_leaves_the_verdict_unpriced(
        self, response_usage: dict,
    ) -> None:
        """`int(MagicMock())` is 1: the reader checks `isinstance(int)`, never coerces."""
        client = sdk_client_double()
        client.responses.create = AsyncMock(return_value=types.SimpleNamespace(
            output_text=_payload('amends', 'm1'), status='completed',
            incomplete_details=None, **response_usage,
        ))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_AMENDED, 'm1')
        assert verdict.usage is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('write_triage', 'decision', 'candidates'),
        [
            pytest.param(
                {'judge_enabled': False}, _decision('m1'), [_result('m1', 0.80)],
                id='disabled',
            ),
            pytest.param({}, _decision(None), [], id='empty slate'),
        ],
    )
    async def test_no_call_reports_no_usage(
        self, write_triage: dict, decision: BandDecision, candidates: list,
    ) -> None:
        verdict = await judge_write(
            memory_service=_judge_svc(**write_triage),
            content='c', project_id='p',
            decision=decision, candidates=candidates,
        )
        assert verdict.usage is None


class TestJudgeWriteDisclosesTheSlateTrim:
    """A verdict says how many comparable candidates the judge was NOT shown.

    Structured only: no prompt prose, so JUDGE_PROMPT_CHAR_BUDGET is untouched.
    """

    @staticmethod
    async def _verdict(candidates, **write_triage) -> TriageJudgeVerdict:
        client = _openai_client(_payload('distinct'))
        with patch('openai.AsyncOpenAI', return_value=client):
            return await judge_write(
                memory_service=_judge_svc(**write_triage),
                content='c', project_id='p',
                decision=_decision('m0'), candidates=candidates,
            )

    @pytest.mark.asyncio
    async def test_a_trimmed_slate_reports_the_comparable_candidates_left_out(self) -> None:
        candidates = [_result(f'm{i}', 0.90 - i / 100) for i in range(9)]

        verdict = await self._verdict(candidates, judge_candidate_count=3)

        assert verdict.truncation_facts == (TruncationFact(field='judge_candidates', cap=3, elided=6),)

    @pytest.mark.asyncio
    async def test_uncomparable_candidates_are_not_counted_as_left_out(self) -> None:
        candidates = [_result(f'm{i}', 0.90 - i / 100) for i in range(4)]
        candidates += [_result(f'pin{i}', None, omit_store_score=True) for i in range(5)]

        verdict = await self._verdict(candidates, judge_candidate_count=3)

        assert verdict.truncation_facts == (TruncationFact(field='judge_candidates', cap=3, elided=1),)

    @pytest.mark.asyncio
    @pytest.mark.parametrize('comparable', [1, 3])
    async def test_a_slate_within_the_count_reports_nothing(self, comparable: int) -> None:
        candidates = [_result(f'm{i}', 0.90 - i / 100) for i in range(comparable)]

        verdict = await self._verdict(candidates, judge_candidate_count=3)

        assert verdict.truncation_facts == ()


class TestJudgeWriteDecisionsThatAreNotFailures:
    """Two paths answer `stored` WITHOUT raising, and they must not be counted.

    Everything else in this module raises so `triage_write` can count exactly
    one fail-open. These two are DECISIONS, not outages, and the boundary is
    the same one `_stub_judge`'s docstring draws for leaf beta: counting them
    would guarantee a storm escalation describing a failure that is not
    happening, which trains an operator to ignore the alarm.
    """

    @pytest.mark.asyncio
    async def test_the_disabled_branch_says_so_in_the_log(self, caplog) -> None:
        """An unlogged kill switch is indistinguishable from a novel corpus.

        This branch returns `stored` with no log line, no counter and nothing
        on the ack to tell it apart — reproducing exactly the state
        `_DEFAULT_JUDGE_ENABLED = True` is justified against in its own
        comment: "the operator would flip `enabled`, get stub behaviour, and
        read the all-`stored` ack stream as evidence the corpus is novel".
        Defaulting the knob to True does not help the operator who sets it to
        False and then reads the logs.

        INFO, not a counter: the reviewer is right that counting this would be
        wrong. It is a decision, not a failure, and routing it through the
        fail-open counter would fire a storm escalation describing an outage
        that is not happening.
        """
        with caplog.at_level(logging.INFO):
            verdict = await judge_write(
                memory_service=_judge_svc(judge_enabled=False),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_STORED)
        disabled = [
            r for r in caplog.records
            if r.levelno == logging.INFO and 'judge_enabled' in r.getMessage()
        ]
        assert disabled, [r.getMessage() for r in caplog.records]
        message = disabled[0].getMessage()
        assert OUTCOME_STORED in message, message

    @pytest.mark.asyncio
    async def test_the_enabled_path_emits_no_such_record(self, caplog) -> None:
        """One line per write is affordable only while the switch is ENGAGED."""
        client = _openai_client(_payload('restates', 'm1'))
        with caplog.at_level(logging.INFO), \
                patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert not [
            r for r in caplog.records if 'judge_enabled' in r.getMessage()
        ], [r.getMessage() for r in caplog.records]

    @pytest.mark.asyncio
    async def test_the_empty_slate_branch_stays_quiet(self, caplog) -> None:
        """Deliberately NOT logged: it is per-write and would be noise.

        The kill switch is an operator ACTION and is worth a line per write
        while it is engaged; "this write matched nothing comparable" is the
        ordinary case and would drown it.
        """
        with caplog.at_level(logging.INFO):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision(None), candidates=[],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_STORED)
        assert not caplog.records, [r.getMessage() for r in caplog.records]

    @pytest.mark.asyncio
    async def test_a_disabled_judge_answers_stored_and_makes_no_call(self) -> None:
        """The kill switch must not cost a round-trip, and must not raise."""
        client = _openai_client(_payload('restates'))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(judge_enabled=False),
                content='c',
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_STORED)
        client.responses.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_empty_candidate_set_answers_stored_and_makes_no_call(self) -> None:
        """Nothing to compare against — a call that cannot produce an attach is waste."""
        client = _openai_client(_payload('restates'))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c',
                project_id='p',
                decision=_decision(None),
                candidates=[],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_STORED)
        client.responses.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_wholly_uncomparable_slate_answers_stored(self) -> None:
        """A slate of topic pins selects to empty, and takes the same path."""
        client = _openai_client(_payload('restates'))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c',
                project_id='p',
                decision=_decision('pin0'),
                candidates=[_result('pin0', None, omit_store_score=True)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_STORED)
        client.responses.create.assert_not_awaited()


class TestTheSlateIsShownWithoutAFavourite:
    """The model names its own candidate, so the prompt must not steer it to top-1."""

    @pytest.mark.asyncio
    async def test_the_prompt_does_not_favour_the_bands_winner(self) -> None:
        """Whichever record the band ranked first, the model is shown the same thing.

        All three candidates sit inside the default window, so the selector's
        winner rescue cannot change the slate between the two calls.
        """
        candidates = [_result('m0', 0.90), _result('m1', 0.89), _result('m2', 0.88)]
        sent = []
        for winner in ('m0', 'm2'):
            client = _openai_client(_payload('restates', winner))
            with patch('openai.AsyncOpenAI', return_value=client):
                await judge_write(
                    memory_service=_judge_svc(),
                    content='c',
                    project_id='p',
                    decision=_decision(winner),
                    candidates=candidates,
                )
            sent.append(client.responses.create.call_args.kwargs['input'])
        assert sent[0] == sent[1]


class TestJudgeWriteOpenAIArm:
    """The shipped arm: `llm.provider` is openai on this deployment."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('word', 'candidate_id', 'expected'),
        [
            ('distinct', None, TriageJudgeVerdict(OUTCOME_STORED)),
            ('restates', 'm1', TriageJudgeVerdict(OUTCOME_RESTATED, 'm1')),
            ('amends', 'm1', TriageJudgeVerdict(OUTCOME_AMENDED, 'm1')),
            ('contests', 'm1', TriageJudgeVerdict(OUTCOME_CONTESTED, 'm1')),
        ],
        ids=['distinct', 'restates', 'amends', 'contests'],
    )
    async def test_each_verdict_round_trips(
        self, word: str, candidate_id: str | None, expected: TriageJudgeVerdict,
    ) -> None:
        client = _openai_client(_payload(word, candidate_id))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c',
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80)],
            )
        assert verdict == expected

    @pytest.mark.asyncio
    async def test_the_verdict_names_the_candidate_the_model_chose(self) -> None:
        """The band's winner is m0; the model's own choice is what comes back."""
        client = _openai_client(_payload('amends', 'm2'))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c',
                project_id='p',
                decision=_decision('m0'),
                candidates=[_result('m0', 0.90), _result('m1', 0.89), _result('m2', 0.88)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_AMENDED, 'm2')

    @pytest.mark.asyncio
    async def test_an_id_trimmed_off_the_rendered_slate_is_refused(self) -> None:
        """Retrieved is not enough: the model must have been SHOWN what it names."""
        client = _openai_client(_payload('amends', 'm4'))
        with patch('openai.AsyncOpenAI', return_value=client), \
                pytest.raises(JudgeOutputError):
            await judge_write(
                memory_service=_judge_svc(judge_candidate_count=2),
                content='c',
                project_id='p',
                decision=_decision('m0'),
                candidates=[_result(f'm{i}', 0.90 - i / 100) for i in range(5)],
            )

    @pytest.mark.asyncio
    async def test_the_call_is_made_once_on_the_responses_api(self) -> None:
        """Bounded and JSON-forced, one call, no retry loop, pinned exactly.

        With ``judge_reasoning_effort`` null the model is a non-reasoning
        classifier, so it is pinned to ``temperature=0.0`` as on the other two
        arms and sent no ``reasoning``. An extra parameter fails here.
        """
        candidates = [_result('m1', 0.80)]
        client = _openai_client(_payload('amends', 'm1'))
        with patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(judge_model='pinned-model'),
                content='c',
                project_id='p',
                decision=_decision('m1'),
                candidates=candidates,
            )
        client.responses.create.assert_awaited_once()
        client.chat.completions.create.assert_not_awaited()
        assert client.responses.create.call_args.kwargs == {
            'model': 'pinned-model',
            'instructions': JUDGE_SYSTEM_PROMPT,
            'input': build_judge_prompt('c', candidates),
            'max_output_tokens': judge_module._JUDGE_MAX_OUTPUT_TOKENS,
            'text': {'format': {'type': 'json_object'}},
            'temperature': 0.0,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize('effort', ['none', 'low', 'medium', 'high'])
    async def test_a_configured_effort_reaches_the_wire(self, effort: str) -> None:
        """A reasoning model rejects a ``temperature``, so a set effort replaces it."""
        client = _openai_client(_payload('amends', 'm1'))
        with patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(judge_reasoning_effort=effort),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        kwargs = client.responses.create.call_args.kwargs
        assert kwargs['reasoning'] == {'effort': effort}
        assert 'temperature' not in kwargs

    @pytest.mark.asyncio
    async def test_the_responses_usage_rides_on_the_verdict(self) -> None:
        usage = types.SimpleNamespace(
            input_tokens=900, output_tokens=60,
            output_tokens_details=types.SimpleNamespace(reasoning_tokens=40),
        )
        client = _openai_client(_payload('restates', 'm1'), usage=usage)
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert verdict.usage == JudgeUsage(900, 60, 40)
        assert (verdict.outcome, verdict.candidate_id) == (OUTCOME_RESTATED, 'm1')

    @pytest.mark.asyncio
    async def test_at_most_the_configured_candidate_count_reaches_the_prompt(self) -> None:
        """The width knob is only worth configuring if it reaches the wire."""
        client = _openai_client(_payload('distinct'))
        candidates = [_result(f'm{i}', 0.90 - i / 100) for i in range(9)]
        with patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(judge_candidate_count=3),
                content='c',
                project_id='p',
                decision=_decision('m0'),
                candidates=candidates,
            )
        rendered = client.responses.create.call_args.kwargs['input']
        assert sum(1 for c in candidates if f'id: {c.id}\n' in rendered) == 3

    @pytest.mark.asyncio
    async def test_with_the_leaf_unset_fields_render_up_to_the_default_width(self) -> None:
        """The user-observable change: a 4,000-char field now reaches the model whole."""
        client = _openai_client(_payload('distinct'))
        candidate_text = 'a' * _DEFAULT_JUDGE_FIELD_CHARS
        with patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(),
                content='b' * (_DEFAULT_JUDGE_FIELD_CHARS + 1),
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80, content=candidate_text)],
            )
        rendered = client.responses.create.call_args.kwargs['input']
        assert candidate_text in rendered
        assert '  text: ' + candidate_text in rendered.splitlines()
        assert 'b' * _DEFAULT_JUDGE_FIELD_CHARS + elision_marker(1) in rendered
        assert 'b' * (_DEFAULT_JUDGE_FIELD_CHARS + 1) not in rendered

    @pytest.mark.asyncio
    async def test_fields_are_cut_at_the_configured_width(self) -> None:
        client = _openai_client(_payload('distinct'))
        with patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(judge_field_chars=50),
                content='x' * 60,
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80, content='x' * 60)],
            )
        rendered = client.responses.create.call_args.kwargs['input']
        assert 'x' * 50 + elision_marker(10) in rendered
        assert 'x' * 51 not in rendered

    @pytest.mark.asyncio
    async def test_a_reloaded_width_changes_the_next_call(self) -> None:
        """The in-place mutation apply_reload performs, observed with no rebuild."""
        service = _judge_svc(judge_field_chars=50)
        rendered = []
        for width in (50, 55):
            service.config.write_triage.judge_field_chars = width
            client = _openai_client(_payload('distinct'))
            with patch('openai.AsyncOpenAI', return_value=client):
                await judge_write(
                    memory_service=service,
                    content='x' * 60,
                    project_id='p',
                    decision=_decision('m1'),
                    candidates=[_result('m1', 0.80, content='x' * 60)],
                )
            rendered.append(client.responses.create.call_args.kwargs['input'])
        assert 'x' * 50 + elision_marker(10) in rendered[0]
        assert 'x' * 51 not in rendered[0]
        assert 'x' * 55 + elision_marker(5) in rendered[1]
        assert 'x' * 56 not in rendered[1]


class TestTheChatArmServesCompatEndpoints:
    """An ``openai_generic`` endpoint (llama.cpp, vLLM, ...) serves chat.completions only.

    It keeps main's chat request byte for byte; task 5277 C owns its compat
    400s. Which arm runs is decided by ``llm.client_class``, never the model.
    """

    @pytest.mark.asyncio
    async def test_the_call_is_mains_chat_request(self) -> None:
        candidates = [_result('m1', 0.80)]
        client = _chat_client(_payload('amends', 'm1'))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_compat_svc(judge_model='pinned-model'),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=candidates,
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_AMENDED, 'm1')
        client.chat.completions.create.assert_awaited_once()
        client.responses.create.assert_not_awaited()
        assert client.chat.completions.create.call_args.kwargs == {
            'model': 'pinned-model',
            'messages': [
                {'role': 'system', 'content': JUDGE_SYSTEM_PROMPT},
                {'role': 'user', 'content': build_judge_prompt('c', candidates)},
            ],
            'temperature': 0.0,
            'max_tokens': _JUDGE_MAX_TOKENS,
            'response_format': {'type': 'json_object'},
        }

    @pytest.mark.asyncio
    async def test_the_chat_arm_reports_its_usage(self) -> None:
        usage = types.SimpleNamespace(
            prompt_tokens=850, completion_tokens=40,
            completion_tokens_details=types.SimpleNamespace(reasoning_tokens=0),
        )
        client = _chat_client(_payload('restates', 'm1'), usage=usage)
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await judge_write(
                memory_service=_compat_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert verdict.usage == JudgeUsage(850, 40, 0)
        assert (verdict.outcome, verdict.candidate_id) == (OUTCOME_RESTATED, 'm1')


#: The two arms that cannot send a reasoning effort, each with a configured one.
_ARMS_WITHOUT_REASONING = [
    pytest.param(
        lambda: _judge_svc('anthropic', judge_reasoning_effort='low'),
        'anthropic.AsyncAnthropic',
        id='anthropic',
    ),
    pytest.param(
        lambda: _compat_svc(judge_reasoning_effort='low'),
        'openai.AsyncOpenAI',
        id='openai_generic',
    ),
]


class TestAReasoningEffortTheArmCannotSendRaises:
    """A set effort the arm cannot send is refused, never silently dropped (INV-11).

    Dropping it would let an operator believe the selected configuration runs
    when it does not. The refusal lands in ``triage_write``'s fail-open arm, as
    the unknown-provider raise does, so it is counted and logged naming the leaf.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('make_service', 'ctor'), _ARMS_WITHOUT_REASONING)
    async def test_the_call_is_refused_before_any_client_is_built(
        self, make_service, ctor: str,
    ) -> None:
        client = sdk_client_double()
        client.messages.create = AsyncMock()
        client.chat.completions.create = AsyncMock()
        client.responses.create = AsyncMock()
        with patch(ctor, return_value=client) as built, \
                pytest.raises(ValueError, match='judge_reasoning_effort'):
            await judge_write(
                memory_service=make_service(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert built.call_count == 0
        client.messages.create.assert_not_awaited()
        client.chat.completions.create.assert_not_awaited()
        client.responses.create.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('make_service', 'ctor'), _ARMS_WITHOUT_REASONING)
    async def test_through_triage_it_stores_and_counts_one_fail_open(
        self, make_service, ctor: str,
    ) -> None:
        counter = TriageFailOpenCounter()
        service = make_service()
        service.config.write_triage.t_high = 0.95
        service.config.write_triage.t_low = 0.50
        service.search = AsyncMock(return_value=SearchResults([_result('m1', 0.80)]))
        with patch(ctor, return_value=sdk_client_double()):
            decision = await triage_write(
                service, content='c', project_id='p',
                counter=counter, judge=judge_write,
            )
        assert decision.outcome == OUTCOME_STORED
        assert counter.live_count() == 1


class TestJudgeWriteAnthropicArm:
    """Implemented and selectable by config, for a deployment that has the key.

    Unused here — ANTHROPIC_API_KEY is unset on this deployment (CLAUDE.md:
    agents use OAuth) — so it is covered by construction rather than by the
    eval, and "haiku-class" in the PRD is a cost/size class, not a vendor pin.
    """

    @pytest.mark.asyncio
    async def test_a_verdict_round_trips_through_the_anthropic_arm(self) -> None:
        client = _anthropic_client(
            [FakeAnthropicTextBlock(text=_payload('contests', 'm1'))],
        )
        with patch('anthropic.AsyncAnthropic', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc('anthropic'),
                content='c',
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_CONTESTED, 'm1')

    @pytest.mark.asyncio
    async def test_the_system_prompt_goes_via_the_system_parameter(self) -> None:
        """Anthropic has no system ROLE — a system message would be a user turn."""
        client = _anthropic_client([FakeAnthropicTextBlock(text=_payload('amends', 'm1'))])
        with patch('anthropic.AsyncAnthropic', return_value=client):
            await judge_write(
                memory_service=_judge_svc('anthropic', judge_model='pinned-model'),
                content='c',
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80)],
            )
        kwargs = client.messages.create.call_args.kwargs
        assert kwargs['system'] == JUDGE_SYSTEM_PROMPT
        assert kwargs['model'] == 'pinned-model'
        assert kwargs['max_tokens'] == _JUDGE_MAX_TOKENS
        assert [m['role'] for m in kwargs['messages']] == ['user']

    @pytest.mark.asyncio
    async def test_this_arm_is_pinned_deterministic_like_the_other(self) -> None:
        """`temperature=0.0` on BOTH arms — the openai one already had it.

        Omitting it here does not mean "unset": Anthropic's default is 1.0,
        so this arm was sampling. `_call_llm`'s own docstring scopes only
        `response_format` to one provider, so the asymmetry contradicts the
        module's stated contract as well as the openai arm.

        It is not cosmetic. This is a classifier answering from a closed
        vocabulary under a tight token cap with no JSON mode on this arm,
        so sampling buys nothing and raises the odds of a preamble or a
        truncated payload — each of which is a `JudgeOutputError`, and
        therefore a COUNTED fail-open on the write path rather than a bad
        answer.
        """
        client = _anthropic_client([FakeAnthropicTextBlock(text=_payload('amends', 'm1'))])
        with patch('anthropic.AsyncAnthropic', return_value=client):
            await judge_write(
                memory_service=_judge_svc('anthropic'),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        assert client.messages.create.call_args.kwargs['temperature'] == 0.0

    @pytest.mark.asyncio
    async def test_a_non_text_first_block_does_not_crash_the_read(self) -> None:
        """A leading non-text block must not be read as the answer."""
        client = _anthropic_client([
            FakeAnthropicTextBlock(type='thinking', text=''),
            FakeAnthropicTextBlock(text=_payload('restates', 'm1')),
        ])
        with patch('anthropic.AsyncAnthropic', return_value=client):
            verdict = await judge_write(
                memory_service=_judge_svc('anthropic'),
                content='c',
                project_id='p',
                decision=_decision('m1'),
                candidates=[_result('m1', 0.80)],
            )
        assert verdict == TriageJudgeVerdict(OUTCOME_RESTATED, 'm1')


class TestTheClientIsReleased:
    """The SDK client is built per middle-band write and must not be leaked.

    `_call_llm` constructs `AsyncOpenAI`/`AsyncAnthropic` on every triaged
    write. Neither client class defines `__del__`, but the `httpx` wrapper
    each one holds does: `openai._base_client.AsyncHttpxClientWrapper` and its
    anthropic twin (see `tests/_fm_httpx_leaks.py::reap_leaked_async_httpx_clients`).
    That finaliser is no substitute for closing. It schedules `aclose()` only
    if an event loop happens to be running when the garbage collector reaches
    the client; otherwise the connection pool — sockets and TLS state — is
    abandoned, on a path that runs once per write in a single long-lived
    server process.

    The per-call CONSTRUCTION is deliberate and stays: a cached client keyed
    to a config that hot-reloads would pin a stale `model`/`api_url` past a
    reload the operator was told had applied, silently turning a green-tier
    knob into a restart-only one. That rationale is fully preserved by
    closing the client at the end of the call, which is what these tests pin.
    """

    @pytest.mark.asyncio
    async def test_the_openai_client_is_released_on_the_happy_path(self) -> None:
        client = _openai_client(_payload('restates', 'm1'))
        with patch('openai.AsyncOpenAI', return_value=client):
            await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        client.__aexit__.assert_awaited()

    @pytest.mark.asyncio
    async def test_the_anthropic_client_is_released_on_the_happy_path(self) -> None:
        client = _anthropic_client(
            [FakeAnthropicTextBlock(text=_payload('amends', 'm1'))],
        )
        with patch('anthropic.AsyncAnthropic', return_value=client):
            await judge_write(
                memory_service=_judge_svc('anthropic'),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        client.__aexit__.assert_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('provider', 'ctor', 'attr'),
        [
            ('openai', 'openai.AsyncOpenAI', 'responses'),
            ('anthropic', 'anthropic.AsyncAnthropic', 'messages'),
        ],
        ids=['openai', 'anthropic'],
    )
    async def test_the_client_is_released_on_the_timeout_path(
        self, provider: str, ctor: str, attr: str,
    ) -> None:
        """The WORST case, and the one an `await ...; close()` shape misses.

        `asyncio.wait_for` CANCELS the in-flight request, so a close written
        after the awaited call never runs — the pool is abandoned precisely
        when the provider is slow, i.e. exactly when writes are piling up.
        """
        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(5)

        client = sdk_client_double()
        if provider == 'openai':
            client.responses.create = AsyncMock(side_effect=_hang)
        else:
            client.messages.create = AsyncMock(side_effect=_hang)
        with patch(ctor, return_value=client), pytest.raises(TimeoutError):
            await judge_write(
                memory_service=_judge_svc(provider, judge_timeout_seconds=0.01),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        client.__aexit__.assert_awaited()

    @pytest.mark.asyncio
    async def test_the_client_is_released_when_the_transport_raises(self) -> None:
        """A release must not depend on the call having succeeded."""
        client = sdk_client_double()
        client.responses.create = AsyncMock(side_effect=RuntimeError('boom'))
        with patch('openai.AsyncOpenAI', return_value=client), \
                pytest.raises(RuntimeError):
            await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )
        client.__aexit__.assert_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('module_name', 'attr'),
        [('openai', 'AsyncOpenAI'), ('anthropic', 'AsyncAnthropic')],
        ids=['openai', 'anthropic'],
    )
    async def test_the_real_clients_exit_does_not_swallow_an_exception(
        self, module_name: str, attr: str,
    ) -> None:
        """A NEW dependency the `async with` introduces, pinned against the SDKs.

        `async with` delegates the suppression decision to the object: an
        `__aexit__` returning True swallows the in-flight exception. That
        would hand `triage_write` a silent success and destroy `_call_llm`'s
        "NO try/except ANYWHERE" property — no `exc_info` log, no counted
        fail-open, and a broken judge reading exactly like a healthy one
        answering "nothing matched" (INV-4).

        The doubles above cannot pin this, because a double asserts only what
        it was told to return. So this asks the REAL client classes, which is
        where the contract actually lives, and it is what would fail if an SDK
        upgrade ever started suppressing. No network: `__aexit__` closes the
        transport and returns.
        """
        module = pytest.importorskip(module_name)
        client = getattr(module, attr)(api_key='sk-not-used')
        suppressed = await client.__aexit__(
            RuntimeError, RuntimeError('boom'), None,
        )
        assert not suppressed, (
            f'{attr}.__aexit__ returned {suppressed!r}; a truthy value would '
            f'make `async with` swallow a judge failure into a silent `stored`'
        )


class TestJudgeWriteFailuresRaise:
    """Every failure PROPAGATES. `triage_write` owns the fail-open counting.

    A judge that caught its own errors and returned `stored` would produce
    the exact silent degradation INV-4 exists to prevent: every write during
    an outage would look identical to "nothing matched", the counter would
    never increment, and no storm escalation would ever fire.
    """

    @pytest.mark.asyncio
    async def test_a_transport_error_propagates(self) -> None:
        client = sdk_client_double()
        client.responses.create = AsyncMock(side_effect=RuntimeError('boom'))
        with patch('openai.AsyncOpenAI', return_value=client), \
                pytest.raises(RuntimeError):
            await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )

    @pytest.mark.asyncio
    async def test_a_hang_past_the_configured_timeout_raises(self) -> None:
        """The timeout is NEW here and non-negotiable: the SDK default is 600s.

        On the synchronous `add_memory` write path that is a wedge, not a
        degradation. A TimeoutError propagates into `triage_write`'s fail-open
        arm, which is exactly C1's "judge error/timeout => stored + storm
        counter".
        """
        with patch('openai.AsyncOpenAI', side_effect=_hanging_sdk), \
                pytest.raises(TimeoutError):
            await judge_write(
                memory_service=_judge_svc(judge_timeout_seconds=0.01),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )

    @pytest.mark.asyncio
    async def test_a_hang_past_the_timeout_raises_on_the_anthropic_arm_too(
        self,
    ) -> None:
        """The timeout is per-ARM, and only the openai arm was pinned.

        `_call_llm` wraps each arm in its own `asyncio.wait_for`, so a bound
        that was dropped from one of them would leave that deployment on the
        SDK's 600s default while this suite stayed green — the wedge described
        in the openai case above, reachable by flipping one config key.
        """
        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(5)

        client = sdk_client_double()
        client.messages.create = AsyncMock(side_effect=_hang)
        with patch('anthropic.AsyncAnthropic', return_value=client), \
                pytest.raises(TimeoutError):
            await judge_write(
                memory_service=_judge_svc('anthropic', judge_timeout_seconds=0.01),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('body', 'label'),
        [
            ('I cannot answer that.', 'prose'),
            (_payload('supersedes'), 'out-of-vocabulary'),
            ('', 'empty-body'),
            (None, 'null-body'),
        ],
        ids=['prose', 'out-of-vocabulary', 'empty-body', 'null-body'],
    )
    async def test_an_unusable_response_raises_judge_output_error(
        self, body: str | None, label: str,
    ) -> None:
        client = _openai_client(body)
        with patch('openai.AsyncOpenAI', return_value=client), \
                pytest.raises(JudgeOutputError):
            await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )

    @pytest.mark.asyncio
    async def test_an_incomplete_responses_answer_names_its_reason(self) -> None:
        """INV-2: the logged exception must say the budget was exhausted.

        An empty-body JudgeOutputError cannot be told apart from a model that
        answered nothing. And an incomplete answer is not a verdict even when
        its partial text happens to parse, as this one does.
        """
        client = _incomplete_openai_client(_payload('restates', 'm1'), 'max_output_tokens')
        with patch('openai.AsyncOpenAI', return_value=client), \
                pytest.raises(JudgeOutputError, match='max_output_tokens'):
            await judge_write(
                memory_service=_judge_svc(),
                content='c', project_id='p',
                decision=_decision('m1'), candidates=[_result('m1', 0.80)],
            )

    @pytest.mark.asyncio
    async def test_an_unresolvable_provider_raises_rather_than_guessing(self) -> None:
        """Silently picking an arm would bill an account the operator did not choose.

        Unreachable through `resolve_judge_provider`, which falls back — this
        guards the fan-out itself, so a future caller passing a provider
        directly cannot land on a silent default.
        """
        with pytest.raises(ValueError, match='provider'):
            await _call_llm(
                provider='gemini', model='m', prompt='p',
                memory_service=_judge_svc(), timeout=1.0, reasoning_effort=None,
            )


def _mid_band_service(**write_triage) -> types.SimpleNamespace:
    """A service whose retrieval lands squarely in the middle band."""
    service = _judge_svc(t_high=0.95, t_low=0.50, **write_triage)
    service.search = AsyncMock(
        return_value=SearchResults([_result('m1', 0.80)]),
    )
    return service


class TestJudgeWriteInheritsBetasFailOpenApparatus:
    """The INTEGRATION property, asserted directly rather than argued.

    Gamma adds no second fail-open apparatus; it inherits beta's. So the thing
    worth pinning is not "the judge raises" but what `triage_write` DOES with
    a raising judge: exactly one counted fail-open, and an ack of `stored`.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('body', 'side_effect', 'label'),
        [
            (None, RuntimeError('transport down'), 'transport-error'),
            ('I cannot answer that.', None, 'unparseable'),
            ('', None, 'empty-body'),
            (_payload('amends', 'not-on-the-slate'), None, 'off-slate-id'),
        ],
        ids=['transport-error', 'unparseable', 'empty-body', 'off-slate-id'],
    )
    async def test_a_broken_judge_stores_and_counts_exactly_once(
        self, body: str | None, side_effect: Exception | None, label: str,
    ) -> None:
        counter = TriageFailOpenCounter()
        service = _mid_band_service()
        client = _openai_client(body)
        if side_effect is not None:
            client.responses.create = AsyncMock(side_effect=side_effect)

        with patch('openai.AsyncOpenAI', return_value=client):
            decision = await triage_write(
                service, content='c', project_id='p',
                counter=counter, judge=judge_write,
            )

        assert decision.outcome == OUTCOME_STORED, label
        assert decision.canonical_id is None, label
        assert counter.live_count() == 1, label

    @pytest.mark.asyncio
    async def test_a_timeout_stores_and_counts_exactly_once(self) -> None:
        counter = TriageFailOpenCounter()
        service = _mid_band_service(judge_timeout_seconds=0.01)

        with patch('openai.AsyncOpenAI', side_effect=_hanging_sdk):
            decision = await triage_write(
                service, content='c', project_id='p',
                counter=counter, judge=judge_write,
            )

        assert decision.outcome == OUTCOME_STORED
        assert counter.live_count() == 1

    @pytest.mark.asyncio
    async def test_an_unreached_provider_stores_and_counts_exactly_once(self) -> None:
        counter = TriageFailOpenCounter()

        with patch('openai.AsyncOpenAI', side_effect=real_sdk_over(connect_timeout)):
            decision = await triage_write(
                _mid_band_service(), content='c', project_id='p',
                counter=counter, judge=judge_write,
            )

        assert decision.outcome == OUTCOME_STORED
        assert counter.live_count() == 1

    @pytest.mark.asyncio
    async def test_an_incomplete_answer_stores_and_counts_exactly_once(self) -> None:
        counter = TriageFailOpenCounter()
        service = _mid_band_service()
        client = _incomplete_openai_client(_payload('restates', 'm1'), 'max_output_tokens')

        with patch('openai.AsyncOpenAI', return_value=client):
            decision = await triage_write(
                service, content='c', project_id='p',
                counter=counter, judge=judge_write,
            )

        assert decision.outcome == OUTCOME_STORED
        assert decision.canonical_id is None
        assert counter.live_count() == 1

    @pytest.mark.asyncio
    async def test_a_deliberately_disabled_judge_counts_zero(self) -> None:
        """The boundary that keeps the alarm meaningful.

        A disabled judge is not an outage. Counting it would make the first
        ten middle-band writes after the 3169 flip fire a storm escalation
        describing a failure that is not happening.
        """
        counter = TriageFailOpenCounter()
        service = _mid_band_service(judge_enabled=False)

        decision = await triage_write(
            service, content='c', project_id='p',
            counter=counter, judge=judge_write,
        )

        assert decision.outcome == OUTCOME_STORED
        assert counter.live_count() == 0

    @pytest.mark.asyncio
    async def test_a_healthy_judge_routes_and_counts_zero(self) -> None:
        """The happy path end-to-end: a verdict becomes an ack, nothing counted."""
        counter = TriageFailOpenCounter()
        service = _mid_band_service()
        client = _openai_client(_payload('amends', 'm1'))

        with patch('openai.AsyncOpenAI', return_value=client):
            decision = await triage_write(
                service, content='c', project_id='p',
                counter=counter, judge=judge_write,
            )

        assert decision.outcome == OUTCOME_AMENDED
        assert decision.canonical_id == 'm1'
        assert counter.live_count() == 0


_UNREACHED_PROVIDER_CASES = [
    pytest.param(connect_timeout, 'ConnectTimeout', id='connect-timeout'),
    pytest.param(connect_error, 'ConnectError', id='connect-error'),
]


async def _frontier_arm_triage(
    service: Any, *, content: str, verdicts: list[TriageJudgeVerdict],
) -> BandDecision:
    """`triage_write` through `judge_write`, recording each verdict; a fail-open skips only when its cause was an unreached provider."""

    async def _judge(**kwargs: Any) -> TriageJudgeVerdict:
        verdict = await judge_write(**kwargs)
        verdicts.append(verdict)
        return verdict

    counter = TriageFailOpenCounter()
    causes = FailOpenCauses()
    decision = await triage_write(
        service, content=content, project_id='p',
        counter=counter, judge=causes.recording(_judge),
    )
    causes.assert_no_fail_open_unless_unreached(counter.live_count())
    return decision


def _pin_the_live_judge_route(write_triage: WriteTriageConfig) -> None:
    """Route a live judge call explicitly: the plan proxy when both its variables are set, else the API key.

    Assigned rather than read from the shipped config, whose leaves depend on
    whether server/main.py's import-time load_dotenv() has run, so a half-set
    pair never sends OPENAI_API_KEY to the proxy. Skips when the chosen route
    has no credential.
    """
    proxy_url, proxy_key = (os.environ.get(name) for name in _PLAN_PROXY_VARS)
    if proxy_url and proxy_key:
        write_triage.judge_api_url = proxy_url
        write_triage.judge_api_key = proxy_key
        return
    if not os.environ.get('OPENAI_API_KEY'):
        pytest.skip(
            'needs OPENAI_PLAN_PROXY_URL and OPENAI_PLAN_PROXY_KEY, or OPENAI_API_KEY, '
            'for a live Responses API call',
        )
    write_triage.judge_api_url = None
    write_triage.judge_api_key = None


@pytest.mark.integration
class TestTheFrontierArmLive:
    """The live edge: a frontier reasoning model judges a fixture write through triage."""

    @pytest.mark.asyncio
    async def test_a_middle_band_write_is_judged_by_a_reasoning_model(
        self, records: list[dict],
    ) -> None:
        duplicate = next(r for r in records if r['label'] == 'duplicate')
        canonical = next(r for r in records if r['memory_id'] == duplicate['cluster_id'])
        distractors = [r for r in records if r['cluster_id'] != duplicate['cluster_id']][:2]
        slate = [
            _result(canonical['memory_id'], 0.80, content=canonical['content']),
            *(
                _result(r['memory_id'], 0.75 - index * 0.05, content=r['content'])
                for index, r in enumerate(distractors)
            ),
        ]
        config = FusedMemoryConfig()
        write_triage = config.write_triage
        write_triage.judge_enabled = True
        write_triage.judge_provider = 'openai'
        write_triage.judge_model = 'gpt-6.1-sol'
        write_triage.judge_reasoning_effort = 'low'
        write_triage.t_high = 0.95
        write_triage.t_low = 0.50
        _pin_the_live_judge_route(write_triage)
        service = types.SimpleNamespace(
            config=config, search=AsyncMock(return_value=SearchResults(slate)),
        )
        verdicts: list[TriageJudgeVerdict] = []
        decision = await _frontier_arm_triage(
            service, content=duplicate['content'], verdicts=verdicts,
        )

        assert decision.outcome in TRIAGE_OUTCOMES
        if decision.judged_candidate_id is not None:
            assert decision.judged_candidate_id in {result.id for result in slate}
        [verdict] = verdicts
        usage = verdict.usage
        assert usage is not None
        assert isinstance(usage.input_tokens, int) and usage.input_tokens > 0
        assert isinstance(usage.reasoning_tokens, int)
        assert usage.reasoning_tokens <= usage.output_tokens


@contextlib.contextmanager
def _failing_on_skip(instead: str) -> Iterator[None]:
    """A skip escaping the block fails the test: a skipped guard would hide a widened skip."""
    try:
        yield
    except pytest.skip.Exception as skipped:
        pytest.fail(f'skipped instead of {instead}: {skipped}')


class TestTheFrontierArmSkipGuard:
    """`_frontier_arm_triage` skips only when the judge's fail-open was an unreached provider; any other fail-open fails the live test."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('handler', 'cause'), _UNREACHED_PROVIDER_CASES)
    async def test_an_unreached_provider_skips_naming_the_host_and_cause(
        self, handler: Callable[[httpx.Request], httpx.Response], cause: str,
    ) -> None:
        with patch('openai.AsyncOpenAI', side_effect=real_sdk_over(handler)), \
                pytest.raises(pytest.skip.Exception) as excinfo:
            await _frontier_arm_triage(_mid_band_service(), content='c', verdicts=[])

        reason = str(excinfo.value)
        assert 'api.openai.com' in reason
        assert cause in reason

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('construct', 'write_triage', 'recorded'),
        [
            pytest.param(
                _hanging_sdk, {'judge_timeout_seconds': 0.01}, 'TimeoutError',
                id='budget-expiry',
            ),
            pytest.param(real_sdk_over(read_timeout), {}, 'APITimeoutError', id='read-timeout'),
            pytest.param(
                real_sdk_over(lambda request: httpx.Response(500, request=request)), {},
                'InternalServerError', id='provider-5xx',
            ),
            pytest.param(
                real_sdk_over(lambda request: httpx.Response(429, request=request)), {},
                'RateLimitError', id='provider-429',
            ),
        ],
    )
    async def test_any_other_judge_failure_fails_open_and_keeps_the_live_test_red(
        self, construct: Callable[..., object], write_triage: dict[str, Any], recorded: str,
    ) -> None:
        verdicts: list[TriageJudgeVerdict] = []

        with patch('openai.AsyncOpenAI', side_effect=construct), \
                _failing_on_skip('failing'), pytest.raises(pytest.fail.Exception) as excinfo:
            await _frontier_arm_triage(
                _mid_band_service(**write_triage), content='c', verdicts=verdicts,
            )

        assert recorded in str(excinfo.value)
        assert verdicts == []


def _contests_exemplar() -> judge_module.JudgeExemplar:
    """The worked `contests` example, looked up through the public tuple."""
    return next(
        exemplar for exemplar in judge_module.JUDGE_EXEMPLARS
        if exemplar.verdict == 'contests'
    )


async def _live_judge_verdict(**judge_kwargs: Any) -> TriageJudgeVerdict:
    """`judge_write`'s verdict; no verdict for a provider-side reason skips, every other failure stays red.

    A budget expiry, a provider 5xx, a transient 429 and a connect-phase failure (the provider
    was never reached) each yield no verdict, so they say nothing about the wording. Connection
    failures after the connect phase, read or SDK timeouts with no connect-phase cause,
    other 4xx and unusable answers stay red, and so does a 429 whose code is
    `insufficient_quota`: an account out of credit is a lasting fault, and skipping it would
    silently retire every wording check on every run.
    TestTheFrontierArmLive applies the same unreached-provider rule to the judge's fail-open
    (`_frontier_arm_triage`) and keeps a judge-budget expiry red: it is the live edge for the
    fail-open/latency dimension.
    """
    try:
        return await skip_if_provider_unreached(judge_write(**judge_kwargs))
    except TimeoutError:
        service = judge_kwargs['memory_service']
        pytest.skip(
            f'{resolve_judge_model(service)} (effort {resolve_judge_reasoning_effort(service)}) '
            f'gave no verdict within write_triage.judge_timeout_seconds='
            f'{resolve_judge_timeout(service)}; production stores this write and counts a '
            f'fail-open (contract C1, write_triage.py::triage_write); no wording was observed',
        )
    except (openai.InternalServerError, openai.RateLimitError) as exc:
        if exc.code == 'insufficient_quota':
            raise
        service = judge_kwargs['memory_service']
        pytest.skip(
            f'{resolve_judge_model(service)} (effort {resolve_judge_reasoning_effort(service)}) '
            f'gave no verdict: the provider answered {type(exc).__name__} '
            f'(status {exc.status_code}); production stores this write and counts a '
            f'fail-open (contract C1, write_triage.py::triage_write); no wording was observed',
        )


_RESPONSES_REQUEST = httpx.Request('POST', 'https://api.openai.com/v1/responses')


@contextlib.contextmanager
def _raises_without_skipping(
    expected: type[BaseException],
) -> Iterator[pytest.ExceptionInfo[BaseException]]:
    """`pytest.raises`, except a skip fails: a skipped guard test would hide a widened `except`."""
    with _failing_on_skip(f'raising {expected.__name__}'), pytest.raises(expected) as excinfo:
        yield excinfo


class TestTheLiveWordingBudgetGuard:
    """`_live_judge_verdict` skips only a budget expiry, a provider 5xx, a transient 429 or an unreached provider; the rest stays red."""

    @staticmethod
    def _judge_kwargs(**write_triage: Any) -> dict[str, Any]:
        return {
            'memory_service': _judge_svc(**write_triage),
            'content': 'c', 'project_id': 'p',
            'decision': _decision('m1'), 'candidates': [_result('m1', 0.80)],
        }

    @pytest.mark.asyncio
    async def test_a_call_past_the_judge_budget_skips_naming_the_budget(self) -> None:
        with patch('openai.AsyncOpenAI', side_effect=_hanging_sdk), \
                pytest.raises(pytest.skip.Exception) as excinfo:
            await _live_judge_verdict(**self._judge_kwargs(judge_timeout_seconds=0.01))

        reason = str(excinfo.value)
        assert 'test-model' in reason
        assert '0.01' in reason

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('handler', 'cause'), _UNREACHED_PROVIDER_CASES)
    async def test_an_unreached_provider_skips_naming_the_host_and_cause(
        self, handler: Callable[[httpx.Request], httpx.Response], cause: str,
    ) -> None:
        with patch('openai.AsyncOpenAI', side_effect=real_sdk_over(handler)), \
                pytest.raises(pytest.skip.Exception) as excinfo:
            await _live_judge_verdict(**self._judge_kwargs())

        reason = str(excinfo.value)
        assert 'api.openai.com' in reason
        assert cause in reason

    @pytest.mark.asyncio
    async def test_a_verdict_is_returned_as_is(self) -> None:
        client = _openai_client(_payload('restates', 'm1'))
        with patch('openai.AsyncOpenAI', return_value=client):
            verdict = await _live_judge_verdict(**self._judge_kwargs())

        assert verdict.outcome == OUTCOME_RESTATED
        assert verdict.candidate_id == 'm1'

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'make_client',
        [
            lambda: _openai_client('I cannot answer that.'),
            lambda: _incomplete_openai_client(_payload('restates', 'm1'), 'max_output_tokens'),
        ],
        ids=['unparseable', 'incomplete'],
    )
    async def test_an_unusable_answer_stays_red(
        self, make_client: Callable[[], MagicMock],
    ) -> None:
        with patch('openai.AsyncOpenAI', return_value=make_client()), \
                _raises_without_skipping(JudgeOutputError):
            await _live_judge_verdict(**self._judge_kwargs())

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'error',
        [
            RuntimeError('boom'),
            openai.APITimeoutError(request=_RESPONSES_REQUEST),
            openai.APIConnectionError(request=_RESPONSES_REQUEST),
        ],
        ids=['runtime-error', 'sdk-timeout', 'sdk-connection-error'],
    )
    async def test_a_transport_error_stays_red(self, error: Exception) -> None:
        client = sdk_client_double()
        client.responses.create = AsyncMock(side_effect=error)
        with patch('openai.AsyncOpenAI', return_value=client), \
                _raises_without_skipping(type(error)) as excinfo:
            await _live_judge_verdict(**self._judge_kwargs())

        assert excinfo.value is error

    @pytest.mark.asyncio
    async def test_a_read_timeout_after_connect_stays_red(self) -> None:
        with patch('openai.AsyncOpenAI', side_effect=real_sdk_over(read_timeout)), \
                _raises_without_skipping(openai.APIConnectionError):
            await _live_judge_verdict(**self._judge_kwargs())

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'error',
        [
            openai.InternalServerError(
                'boom', response=httpx.Response(500, request=_RESPONSES_REQUEST), body=None,
            ),
            openai.RateLimitError(
                'slow down', response=httpx.Response(429, request=_RESPONSES_REQUEST), body=None,
            ),
        ],
        ids=['provider-5xx', 'provider-429'],
    )
    async def test_a_retryable_provider_status_skips_naming_it(
        self, error: openai.APIStatusError,
    ) -> None:
        client = sdk_client_double()
        client.responses.create = AsyncMock(side_effect=error)
        with patch('openai.AsyncOpenAI', return_value=client), \
                pytest.raises(pytest.skip.Exception) as excinfo:
            await _live_judge_verdict(**self._judge_kwargs())

        reason = str(excinfo.value)
        assert type(error).__name__ in reason
        assert str(error.status_code) in reason

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'error',
        [
            openai.BadRequestError(
                'bad', response=httpx.Response(400, request=_RESPONSES_REQUEST), body=None,
            ),
            openai.RateLimitError(
                'out of credit', response=httpx.Response(429, request=_RESPONSES_REQUEST),
                body={'code': 'insufficient_quota', 'type': 'insufficient_quota'},
            ),
        ],
        ids=['provider-400', 'provider-429-insufficient-quota'],
    )
    async def test_a_non_retryable_provider_status_stays_red(
        self, error: openai.APIStatusError,
    ) -> None:
        client = sdk_client_double()
        client.responses.create = AsyncMock(side_effect=error)
        with patch('openai.AsyncOpenAI', return_value=client), \
                _raises_without_skipping(type(error)) as excinfo:
            await _live_judge_verdict(**self._judge_kwargs())

        assert excinfo.value is error


@pytest.mark.integration
class TestTheShippedWordingLive:
    """Boundary row 3 (flip-readiness PRD §11.4): `contests` covers an outdated candidate.

    Pinned to Sol: gpt-4o-mini labels both outdated entries `contested` under
    the old wording too, so only Sol tells the two wordings apart. A call past
    the judge budget, one the provider answers with a 5xx or a transient 429,
    or one that never reaches the provider, skips through `_live_judge_verdict`.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('entry', 'expected'),
        [
            (_contests_exemplar().entry, OUTCOME_CONTESTED),
            (
                'The greenhouse thermostat was recalibrated to Celsius last '
                'week, so it no longer reads in Fahrenheit.',
                OUTCOME_CONTESTED,
            ),
            (
                'Since the March firmware update, the greenhouse thermostat '
                'is calibrated in Celsius.',
                OUTCOME_CONTESTED,
            ),
            (
                "The glasshouse thermostat's calibration uses the Fahrenheit scale.",
                OUTCOME_RESTATED,
            ),
            (
                'The greenhouse thermostat is calibrated in Fahrenheit and is '
                'accurate to within half a degree.',
                OUTCOME_AMENDED,
            ),
        ],
        ids=[
            'contests-exemplar',
            'explicitly-outdated',
            'implicitly-outdated',
            'paraphrase-restates',
            'agreeing-addition-amends',
        ],
    )
    async def test_the_judge_reads_the_entry_against_the_thermostat_record(
        self, entry: str, expected: str,
    ) -> None:
        candidate_id = str(uuid.uuid4())
        slate = [
            _result(candidate_id, 0.80, content=_contests_exemplar().candidate),
            _result(
                str(uuid.uuid4()), 0.60,
                content='The irrigation pump in the greenhouse runs for ten '
                        'minutes every morning at six.',
            ),
        ]
        config = FusedMemoryConfig()
        write_triage = config.write_triage
        write_triage.judge_enabled = True
        write_triage.judge_provider = 'openai'
        write_triage.judge_model = 'gpt-6.1-sol'
        write_triage.judge_reasoning_effort = 'low'
        _pin_the_live_judge_route(write_triage)
        service = types.SimpleNamespace(config=config)

        verdict = await _live_judge_verdict(
            memory_service=service, content=entry, project_id='p',
            decision=_decision(candidate_id), candidates=slate,
        )

        assert verdict.outcome == expected
        assert verdict.candidate_id == candidate_id
