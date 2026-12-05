"""Tests for scripts/legibility/coder.py — the Haiku trickle coder (digest
-> strict-JSON §7.3 coding record).

See plans/confusion-reduction-prd.md §7.3 (coding record contract), §8.1
(consumer-side boundary test), §8.6 (coder failure storm). Task delta of
the confusion-reduction PRD decomposition.

Import the target module as `from legibility import coder as mod`, the one
spelling every legibility module is reached by (scripts/ is on sys.path via
scripts/tests/conftest.py; no package __init__ needed) — mirrors
test_legibility_digest.py's import style.

No real `claude` is ever reached from this file: every code_digest/code_digests
call injects a fake `invoke` callable, and main() runs over conftest's fake
JSON-mode CLI (`fake_claude_cli`, first on PATH) and a hermetic roster.
"""
from __future__ import annotations

import functools
import inspect
import json
import logging
import subprocess
import sys
from enum import StrEnum
from pathlib import Path

import legibility_sighting_fit_fixtures as reify_fit
import pytest
from cli_subprocess_timeout import cli_timeout_from_env
from legibility import codebook as codebook_mod
from legibility import coder as mod
from legibility import digest as digest_mod
from legibility import invariants, session_runner, sighting_fit
from quality_doc_texts import code_quality, definition_body, heuristic_headlines

# Imported AFTER `coder`, deliberately: it is coder.py's own module-level
# sys.path bootstrap that puts this checkout's shared/src on the path, so this
# line doubles as proof the bootstrap works under the scripts test harness.
# The corpus is imported, never restated -- a second hand-maintained copy of a
# verbatim transcript is the drift trap that let a weekly cap through the
# census preflight (task 3645), and deriving from the one home means a CLI
# rewording the markers stop covering turns THIS suite red too.
from shared.cap_markers import REAL_CLI_CAP_HIT_MESSAGES, REAL_CLI_CAP_MESSAGES
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LIVE_CODEBOOK_PATH = _REPO_ROOT / "docs" / "legibility" / "confusion-codebook.yaml"

# The vocabulary of a project declaring no invariant slugs, for every test
# that is not about the slug list.
_NO_SLUGS: tuple[str, ...] = ()

# ---------------------------------------------------------------------------
# Shared fixture helpers — synthetic transcript -> real digest text, mirrors
# test_legibility_digest.py's helper shapes (own copies, per this repo's
# convention of each test file owning its scaffolding, e.g. test_codebook.py's
# _minimal_v2()).
# ---------------------------------------------------------------------------

_SESSION_ID = "cafe1234-0000-4000-8000-000000000000"
_CWD = "/home/leo/src/dark-factory"
_TIMESTAMP = "2026-07-14T06:02:29.796Z"


def _user_text(s, *, cwd=_CWD, session_id=_SESSION_ID, timestamp=_TIMESTAMP):
    """Build a synthetic genuine (non-meta, non-sidechain) human user turn
    carrying real-transcript-shaped top-level cwd/sessionId/timestamp
    fields (observed on every non-queue-operation record in a real Claude
    Code transcript)."""
    return {
        "type": "user",
        "message": {"role": "user", "content": s},
        "isSidechain": False,
        "isMeta": False,
        "cwd": cwd,
        "sessionId": session_id,
        "timestamp": timestamp,
    }


def _write_jsonl(tmp_path, records, name="transcript.jsonl"):
    path = tmp_path / name
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r))
            f.write("\n")
    return path


def _build_digest_text(tmp_path, *, session_id=_SESSION_ID, agent_class="interactive", name="transcript.jsonl"):
    """Build a real digest string via digest.build_digest on a minimal
    synthetic single-user-turn transcript — session/date/agent_class in
    the resulting frontmatter are deterministic from the inputs given
    here."""
    records = [_user_text("Please fix this, it is wrong.", session_id=session_id)]
    path = _write_jsonl(tmp_path, records, name=name)
    return digest_mod.build_digest(path, agent_class_override=agent_class)


def _hand_digest(session_id, body_marker, *, date="2026-07-14", agent_class="interactive"):
    """Hand-written minimal digest text: a leading frontmatter block with
    exactly the fields code_digest reads (session/date/agent_class) plus a
    one-line body. Used where a test's focus is code_digest's own logic
    (never-fabricate handling, batch tallying), not digest.py's rendering
    fidelity — that round trip is separately covered by
    _build_digest_text (steps 3/9/17, per plan.json reuse item 2)."""
    return (
        "---\n"
        f'session: "{session_id}"\n'
        f'date: "{date}"\n'
        f'agent_class: "{agent_class}"\n'
        "---\n\n"
        f"## User Corrections\n- {body_marker}\n"
    )


def _tiny_codebook():
    """A minimal but real v2 codebook fixture, distinct from the live
    docs/legibility/confusion-codebook.yaml used by the step-9 happy-path
    test — used where a test's focus doesn't require grounding against
    the live entry set (never-fabricate, batch tallying, CLI plumbing)."""
    return {
        "version": 2,
        "entries": [
            {
                "id": "one-shot-subagent-contract",
                "title": "Silent no-op one-shot subagent contracts",
                "cause": "Sub-agents are given contracts their runtime cannot honor.",
                "severity": "high",
                "status": "open",
                "origin_phase": "unknown",
                "manifested_phase": "unknown",
                "sightings": [],
            },
        ],
        "candidates": [],
    }


# ---------------------------------------------------------------------------
# step-1: RED — build_codebook_index() compact rendering
# ---------------------------------------------------------------------------

def test_build_codebook_index_compact_one_line_per_entry():
    codebook = {
        "version": 2,
        "entries": [
            {
                "id": "entry-a",
                "title": "Short title A",
                "cause": (
                    "Paragraph one explaining the root cause in some "
                    "detail.\n\nParagraph two continues on and on with "
                    "even more detail than anyone could possibly need "
                    "here, well past the one-line summary cap so "
                    "truncation must kick in eventually for sure yes "
                    "indeed this needs to be quite a bit longer still "
                    "to actually cross the two hundred character cap."
                ),
                "fix": "apply patch XYZ",
                "fix_where": ["some/file.py:12"],
                "status": "open",
                "severity": "high",
                "origin_phase": "implement",
                "manifested_phase": "merge",
                "sightings": [
                    {
                        "date": "2026-01-01", "project": "p", "session": "s",
                        "origin_phase": "implement", "manifested_phase": "merge",
                    }
                ],
            },
            {
                "id": "entry-b",
                "title": "Title B",
                "cause": "one line cause for B",
                "status": "retired",
                "severity": "low",
                "origin_phase": "unknown",
                "manifested_phase": "unknown",
                "sightings": [],
            },
        ],
        "candidates": [
            {
                "id": "cand-20260101-1",
                "title": "SECRET_CANDIDATE_TITLE_MARKER",
                "cause": "a novel candidate cause, never in the entry index",
                "first_seen": "2026-01-01",
                "disposition": "pending",
                "sightings": [],
            }
        ],
    }

    index = mod.build_codebook_index(codebook)
    lines = [line for line in index.splitlines() if line.strip()]

    assert len(lines) == 2, f"expected exactly one line per entry, got: {lines!r}"
    assert "entry-a" in lines[0] and "Short title A" in lines[0]
    assert "entry-b" in lines[1] and "Title B" in lines[1]

    # cause collapsed to a single line -- no embedded newlines anywhere.
    assert "\n" not in lines[0]
    assert "\n" not in lines[1]

    # retired entries are still included (a census re-observes pre-fix
    # traces, so a live sighting can still match a retired cause).
    assert "entry-b" in index

    # heavy fields (and candidates) never leak into the compact index.
    for banned in (
        "fix_where", "apply patch XYZ", "some/file.py", "sightings",
        "2026-01-01", "SECRET_CANDIDATE_TITLE_MARKER",
    ):
        assert banned not in index, f"heavy/candidate field leaked into index: {banned!r}"


def test_build_codebook_index_empty_entries_yields_empty_or_header_only():
    codebook = {"version": 2, "entries": [], "candidates": []}
    index = mod.build_codebook_index(codebook)
    assert index.strip() == ""


# ---------------------------------------------------------------------------
# step-3: RED — parse_frontmatter() digest frontmatter -> meta dict
# ---------------------------------------------------------------------------

def test_parse_frontmatter_returns_session_date_agent_class(tmp_path):
    digest_text = _build_digest_text(tmp_path, agent_class="orchestrated-task")

    meta = mod.parse_frontmatter(digest_text)

    assert meta["session"] == _SESSION_ID
    assert meta["date"] == "2026-07-14"
    assert meta["agent_class"] == "orchestrated-task"


def test_parse_frontmatter_raises_on_missing_delimiters():
    with pytest.raises(mod.CoderParseError):
        mod.parse_frontmatter("no frontmatter here, just prose")


def test_parse_frontmatter_raises_on_non_mapping_block():
    malformed = "---\n- just\n- a\n- list\n---\nbody\n"
    with pytest.raises(mod.CoderParseError):
        mod.parse_frontmatter(malformed)


# ---------------------------------------------------------------------------
# step-5: RED — build_prompt() embeds digest + codebook index + phase enum
# ---------------------------------------------------------------------------

def test_build_prompt_embeds_digest_and_index_verbatim():
    digest_text = '---\nsession: "s1"\n---\n\n## User Corrections\n- unique marker UC123'
    index = "- entry-a: Title A — cause a\n- entry-b: Title B — cause b"

    prompt = mod.build_prompt(digest_text, index, invariant_slugs=_NO_SLUGS)

    assert digest_text in prompt
    assert index in prompt


def test_build_prompt_embeds_phase_enum_including_unknown():
    prompt = mod.build_prompt("digest text", "codebook index", invariant_slugs=_NO_SLUGS)

    for phase in codebook_mod.PHASES:
        assert phase in prompt
    assert "unknown" in prompt


# ---------------------------------------------------------------------------
# step-7: RED — parse_coder_output() raw LLM stdout -> judgment dict
# ---------------------------------------------------------------------------

def test_parse_coder_output_clean_json_object():
    raw = '{"matches": [], "candidates": []}'
    assert mod.parse_coder_output(raw) == {"matches": [], "candidates": []}


def test_parse_coder_output_json_fenced_block():
    raw = '```json\n{"matches": [], "candidates": []}\n```'
    assert mod.parse_coder_output(raw) == {"matches": [], "candidates": []}


def test_parse_coder_output_json_embedded_in_prose():
    raw = (
        "Sure, here is my judgment:\n"
        '{"matches": [], "candidates": []}\n'
        "Let me know if you need anything else."
    )
    assert mod.parse_coder_output(raw) == {"matches": [], "candidates": []}


def test_parse_coder_output_pure_garbage_raises():
    with pytest.raises(mod.CoderParseError):
        mod.parse_coder_output("I cannot help with that request, sorry.")


def test_parse_coder_output_top_level_array_raises():
    with pytest.raises(mod.CoderParseError):
        mod.parse_coder_output('[{"entry_id": "x"}]')


def test_parse_coder_output_top_level_scalar_raises():
    with pytest.raises(mod.CoderParseError):
        mod.parse_coder_output('"just a string"')


# ---------------------------------------------------------------------------
# step-9: RED — code_digest() happy path, against the real live codebook
# ---------------------------------------------------------------------------

def test_code_digest_happy_path_success(tmp_path):
    digest_text = _build_digest_text(tmp_path, agent_class="orchestrated-task")
    live_codebook = codebook_mod.load(_LIVE_CODEBOOK_PATH)
    meta = mod.parse_frontmatter(digest_text)

    captured = {}
    judgment = {
        "matches": [
            {
                "entry_id": "one-shot-subagent-contract",
                "origin_phase": "implement",
                "manifested_phase": "verify",
                "invariant_violated": None,
                "note": "matched on silent no-op subagent contract",
            }
        ],
        "candidates": [
            {
                "title": "novel confusion shape",
                "cause": "something new observed in this session",
                "area": "orchestrator",
                "origin_phase": "unknown",
                "manifested_phase": "unknown",
                "evidence_quote": "quote from the digest",
            }
        ],
    }

    def fake_invoke(prompt, model):
        captured["prompt"] = prompt
        captured["model"] = model
        return json.dumps(judgment)

    result = mod.code_digest(
        digest_text, live_codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.ok is True
    # result.record is Optional on the CodingResult — an unparseable or
    # schema-invalid coding record is SKIPPED and leaves it None. ok is True
    # here, so it is populated; narrowed rather than subscripted blind.
    assert result.record is not None
    assert result.record["session"] == meta["session"]
    assert result.record["date"] == meta["date"]
    assert result.record["agent_class"] == meta["agent_class"]
    assert result.record["project"] == "dark_factory"
    assert result.record["matches"] == judgment["matches"]
    assert result.record["candidates"] == judgment["candidates"]
    assert codebook_mod.validate_coding_record(result.record) == []

    assert captured["model"] == "haiku"
    assert digest_text in captured["prompt"]
    index = mod.build_codebook_index(live_codebook)
    assert index in captured["prompt"]


# ---------------------------------------------------------------------------
# step-11: RED — code_digest() never-fabricate + empty-vs-failure
# ---------------------------------------------------------------------------

def test_code_digest_unparseable_output_is_failure_not_fabricated():
    digest_text = _hand_digest(_SESSION_ID, "a confusing correction happened here")
    codebook = _tiny_codebook()

    def fake_invoke(prompt, model):
        return "I'm sorry, I cannot help with that request."

    result = mod.code_digest(
        digest_text, codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.ok is False
    assert result.record is None
    assert result.reason, "a failure reason must be recorded"
    assert result.session == _SESSION_ID


def test_code_digest_schema_invalid_record_is_failure_not_fabricated():
    digest_text = _hand_digest(_SESSION_ID, "a confusing correction happened here")
    codebook = _tiny_codebook()

    # A match with an out-of-enum origin_phase, and separately a candidate
    # missing its required `title` -- two independent schema violations in
    # one judgment.
    judgment = {
        "matches": [
            {
                "entry_id": "one-shot-subagent-contract",
                "origin_phase": "not_a_real_phase",
            }
        ],
        "candidates": [
            {"cause": "a candidate missing its required title field"}
        ],
    }

    def fake_invoke(prompt, model):
        return json.dumps(judgment)

    result = mod.code_digest(
        digest_text, codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.ok is False
    assert result.record is None
    assert result.reason is not None
    assert "origin_phase" in result.reason, result.reason
    assert "title" in result.reason, result.reason
    assert result.session == _SESSION_ID


def test_code_digest_invocation_error_is_failure_not_fabricated():
    digest_text = _hand_digest(_SESSION_ID, "a confusing correction happened here")
    codebook = _tiny_codebook()

    def fake_invoke(prompt, model):
        raise session_runner.InvocationFailed(
            "claude CLI exited 1 (model='haiku'): simulated backend outage"
        )

    result = mod.code_digest(
        digest_text, codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.ok is False
    assert result.record is None
    assert result.reason, "a failure reason must be recorded"
    assert result.session == _SESSION_ID


def test_code_digest_malformed_frontmatter_is_failure_not_raised():
    # code_digest itself must never let a CoderParseError from
    # parse_frontmatter propagate uncaught -- a direct caller (not just
    # code_digests' batch-level try/except) must get a clean per-digest
    # failure result, per the function's own never-fabricate docstring.
    digest_text = "no frontmatter here, just prose"
    codebook = _tiny_codebook()

    def fake_invoke(prompt, model):
        raise AssertionError("invoke must never be reached when frontmatter is unparseable")

    result = mod.code_digest(
        digest_text, codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.ok is False
    assert result.record is None
    assert result.reason, "a failure reason must be recorded"
    assert result.session is None


def test_code_digest_empty_judgment_is_success_not_failure():
    digest_text = _hand_digest(_SESSION_ID, "nothing confusing happened this session")
    codebook = _tiny_codebook()

    def fake_invoke(prompt, model):
        return json.dumps({"matches": [], "candidates": []})

    result = mod.code_digest(
        digest_text, codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.ok is True
    assert result.reason is None
    assert result.record is not None
    assert result.record["matches"] == []
    assert result.record["candidates"] == []
    assert codebook_mod.validate_coding_record(result.record) == []


# ---------------------------------------------------------------------------
# step-13: RED — code_digests() batch + storm threshold
# ---------------------------------------------------------------------------

def _make_batch_invoke(fail_sessions):
    """Fake invoke: returns unparseable garbage for any digest whose
    prompt embeds a session id in `fail_sessions`, else a valid empty
    judgment. Session ids are looked up as substrings of the prompt,
    which embeds the digest text (and therefore its frontmatter
    `session: "..."` line) verbatim."""
    def fake_invoke(prompt, model):
        for session_id in fail_sessions:
            if session_id in prompt:
                return "not parseable as json, sorry"
        return json.dumps({"matches": [], "candidates": []})
    return fake_invoke


# ---------------------------------------------------------------------------
# task 4736 / GAP 1: a capped digest is a DISTINGUISHABLE per-digest outcome
#
# It is a strict refinement of ok=False, never a third success state: the
# never-fabricate contract is untouched and `record` stays None.  What the
# label buys is that the night's storm arithmetic can tell "the account had no
# headroom" from "the coder is broken" -- the distinction whose absence made
# 2026-08-24 read as 17 of 20 hard failures and page an operator for expected
# weather.
# ---------------------------------------------------------------------------

def test_code_digest_cap_exhausted_is_a_labelled_failure_not_fabricated():
    digest_text = _hand_digest(_SESSION_ID, "a confusing correction happened here")
    codebook = _tiny_codebook()

    def fake_invoke(prompt, model):
        raise session_runner.NoHeadroom(
            "claude CLI exited 1 (model='haiku', ...): "
            "stdout=\"You've hit your weekly limit - resets 2pm\" stderr=''",
        )

    result = mod.code_digest(
        digest_text, codebook, project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.capped is True, (
        "a cap must be DISTINGUISHABLE from a coder failure; without the "
        "label the night's storm arithmetic cannot tell an account with no "
        "headroom from a broken coder"
    )
    # Still a failure, and still never fabricated -- capped REFINES ok=False,
    # it does not soften it into a success.
    assert result.ok is False
    assert result.record is None
    assert result.reason, "a capped digest must still record WHY"
    assert "weekly limit" in result.reason, (
        f"the reason must carry the banner the CLI actually printed, or the "
        f"morning journal says 'deferred' and nothing else; got "
        f"{result.reason!r}"
    )
    # The digest is still attributable: session comes from the frontmatter,
    # which was parsed long before the invocation was attempted.
    assert result.session == _SESSION_ID


def _capped_flag_for(invoke):
    digest_text = _hand_digest(_SESSION_ID, "a confusing correction happened here")
    return mod.code_digest(
        digest_text, _tiny_codebook(), project="dark_factory", model="haiku",
        invoke=invoke, invariant_slugs=_NO_SLUGS,
    )


def _raise_ordinary_invocation_error(prompt, model):
    raise session_runner.InvocationFailed(
        "claude CLI exited 1 (model='haiku'): simulated backend outage"
    )


def _return_unparseable(prompt, model):
    return "I'm sorry, I cannot help with that request."


def _return_schema_invalid(prompt, model):
    return json.dumps({
        "matches": [{"entry_id": "x", "confidence": "high", "origin_phase": "NOT_A_PHASE"}],
        "candidates": [],
    })


def _return_empty_judgment(prompt, model):
    return json.dumps({"matches": [], "candidates": []})


@pytest.mark.parametrize(
    "invoke, label",
    [
        (_raise_ordinary_invocation_error, "an ordinary backend outage"),
        (_return_unparseable, "unparseable model output"),
        (_return_schema_invalid, "a schema-invalid record"),
        (_return_empty_judgment, "a legitimately empty SUCCESS"),
    ],
)
def test_code_digest_non_cap_outcomes_are_never_labelled_capped(invoke, label):
    """The label must not spread.  Every other outcome -- three failure modes
    and a success -- reports capped=False.

    This is the guard on the deferral branch downstream: a capped label is
    what buys exit_code=0 and a WARNING instead of a red night, so a label
    that leaked onto ordinary failures would silently convert a real coder
    regression into "we were capped, nothing to see here" -- fail-quiet, which
    is exactly what this module's never-fabricate contract forbids.
    """
    result = _capped_flag_for(invoke)
    assert result.capped is False, (
        f"{label} was labelled as a usage cap; that silently converts a real "
        f"regression into a deferred night"
    )


def test_code_digest_malformed_frontmatter_is_never_labelled_capped():
    """The pre-invocation failure path too -- it returns before `invoke` is
    ever called, so it has its own construction site to keep honest."""
    def fake_invoke(prompt, model):
        raise AssertionError("invoke must never be reached")

    result = mod.code_digest(
        "no frontmatter here, just prose", _tiny_codebook(),
        project="dark_factory", model="haiku", invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )
    assert result.ok is False
    assert result.capped is False
    assert result.session is None


# ---------------------------------------------------------------------------
# task 4736: the EXIT-0 banner, and the guard that bounds where it is scanned
#
# A banner that reaches code_digest as a reply is prose that parse_coder_output
# cannot turn into a verdict.  A real usage cap never arrives that way (task
# 6213: the runner's gate sees it as a failed result), so this scan only LABELS
# a digest that is already failing.  It is reached ONLY after the parse has
# already failed.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("message", REAL_CLI_CAP_MESSAGES)
def test_code_digest_exit_zero_cap_banner_is_labelled_capped(message):
    """A banner that arrives as a successful-looking reply is labelled a cap.

    Every corpus message is plain prose, so parse_coder_output cannot parse
    it -- the same premise the census side already pins in
    test_every_real_cli_cap_message_fails_to_parse_as_a_verdict.  Without
    this, an exit-0 capped night looks like twenty digests of garbled model
    output: a coder defect, investigated as one.
    """
    def fake_invoke(prompt, model):
        return message

    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "a confusing correction happened here"),
        _tiny_codebook(), project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.capped is True, (
        f"an exit-0 reply that is nothing but a cap banner must be labelled "
        f"a cap, not filed as garbled model output; got {result.reason!r}"
    )
    assert result.ok is False
    assert result.record is None
    assert result.reason, "a capped digest must still record WHY"


def test_code_digest_exit_zero_cap_reason_names_the_marker():
    def fake_invoke(prompt, model):
        return "You've hit your weekly limit - resets 2pm (Europe/London)"

    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "a confusing correction happened here"),
        _tiny_codebook(), project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )
    assert result.capped is True
    assert result.reason is not None, "a capped digest must still record WHY"
    assert "weekly limit" in result.reason.lower(), (
        f"the reason must quote WHICH signal fired -- 'deferred: weekly "
        f"limit' and 'deferred' are different messages to the operator "
        f"reading the morning journal; got {result.reason!r}"
    )


def test_code_digest_a_verdict_QUOTING_cap_text_is_never_read_as_a_banner():
    """THE load-bearing guard.  A reply that parses into a verdict IS a
    verdict.

    This is census.py's own recorded defect, adopted as a rule rather than
    rediscovered: scanning arbitrary model output with the loose marker list
    aborted the census on cap-THEMED clusters, because this repo's codebook is
    dominated by clusters ABOUT usage and weekly limits, so the markers match
    ordinary HEALTHY content.  The coder is exposed to exactly the same
    hazard -- its judgments carry model-authored title/cause/evidence_quote
    fields that legitimately quote capped sessions, since "an agent stalled on
    a usage limit" is a real confusion worth coding.

    A pre-parse scan here would silently discard genuine findings about
    capped-agent confusions -- the one cluster class this codebook most needs
    -- and would do it quietly, labelled as a cap.
    """
    judgment = {
        "matches": [],
        "candidates": [{
            "title": "agent stalled on a usage limit",
            "cause": "You've hit your weekly limit - resets 2pm (Europe/London)",
            "area": "orchestrator",
            "origin_phase": "unknown",
            "manifested_phase": "unknown",
            "evidence_quote": "You've hit your usage limit for Claude Pro.",
        }],
    }

    def fake_invoke(prompt, model):
        return json.dumps(judgment)

    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "a confusing correction happened here"),
        _tiny_codebook(), project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )

    assert result.capped is False, (
        "a WELL-FORMED judgment that merely QUOTES cap text was read as a cap "
        "banner -- that discards a genuine finding about a capped-agent "
        "confusion and labels the loss a deferral.  Split on parse success: a "
        "reply that parses into a verdict is a verdict."
    )
    # Whether it codes cleanly or trips schema validation is not this test's
    # business -- either is an honest disposition.  What must not happen is
    # the cap label, and the record must not silently vanish into a deferral.
    assert result.ok is True or result.reason, (
        "a parsed verdict must end up either coded or explicitly rejected, "
        "never quietly dropped"
    )


def test_code_digest_ordinary_garbage_stays_an_unlabelled_parse_failure():
    """NEGATIVE.  Unparseable output carrying no marker keeps its existing
    disposition: a plain parse failure, capped=False."""
    def fake_invoke(prompt, model):
        return "I'm sorry, I cannot help with that request."

    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "a confusing correction happened here"),
        _tiny_codebook(), project="dark_factory", model="haiku",
        invoke=fake_invoke, invariant_slugs=_NO_SLUGS,
    )
    assert result.ok is False
    assert result.capped is False
    assert result.reason


def _batch_digests(n):
    return [_hand_digest(f"batch-sess-{i}", f"body marker {i}") for i in range(n)]


# ---------------------------------------------------------------------------
# task 4736: the batch tally and the deferral predicate
#
# `status` is the two-member CodingStatus, and the cap arrives as a COUNT plus
# one predicate: census treats anything but CodingStatus.FAILURE as a
# non-storm batch, so a third member would make a capped mining batch count
# as saturated.
# ---------------------------------------------------------------------------

def test_coding_status_is_a_two_member_str_enum():
    assert issubclass(mod.CodingStatus, StrEnum)
    assert {member.value for member in mod.CodingStatus} == {"ok", "failure"}
    assert mod.CodingStatus.OK == "ok"
    assert mod.CodingStatus.FAILURE == "failure"


def _mixed_batch_invoke(*, capped, failed):
    """Return an *invoke* for a batch whose first *capped* digests hit a cap,
    the next *failed* return unparseable garbage, and the rest code cleanly.

    Dispatch matches the QUOTED session as it appears in the frontmatter
    (`session: "batch-sess-7"`), not the bare id.  A bare-substring match is
    ambiguous the moment a batch reaches ten digests -- "batch-sess-1" is a
    prefix of "batch-sess-19" -- and these batches deliberately run to twenty
    to exercise the storm threshold.
    """
    def fake_invoke(prompt, model):
        for i in range(capped):
            if f'"batch-sess-{i}"' in prompt:
                raise session_runner.NoHeadroom(
                    "claude CLI exited 1 (model='haiku', ...): "
                    "stdout=\"You've hit your weekly limit - resets 2pm\" stderr=''",
                )
        for i in range(capped, capped + failed):
            if f'"batch-sess-{i}"' in prompt:
                return "not parseable as json, sorry"
        return json.dumps({"matches": [], "candidates": []})
    return fake_invoke


def _run_mixed(*, capped, failed, ok):
    digests = _batch_digests(capped + failed + ok)
    return mod.code_digests(
        digests, _tiny_codebook(), project="dark_factory", model="haiku",
        invoke=_mixed_batch_invoke(capped=capped, failed=failed), invariant_slugs=_NO_SLUGS,
    )


def test_code_digests_tallies_capped_alongside_the_existing_counts():
    result = _run_mixed(capped=3, failed=2, ok=5)
    assert result.total == 10
    assert result.succeeded == 5
    # A cap is still a FAILURE of coding this digest -- capped refines the
    # failure count, it does not carve digests out of it.
    assert result.failed == 5
    assert result.capped == 3


def test_code_digests_with_no_caps_reports_zero_capped():
    result = _run_mixed(capped=0, failed=1, ok=3)
    assert result.capped == 0
    assert result.status == mod.CodingStatus.OK


@pytest.mark.parametrize(
    "capped, failed, ok, expected, why",
    [
        # The 2026-08-24 shape: every digest capped.
        (20, 0, 0, True, "an all-accounts-capped night is a deferral"),
        # A storm whose failures are MAJORITY capped, with genuine failures
        # mixed in -- still a deferral: 8 of 11 failures were never coded at
        # all.
        (8, 3, 0, True, "a majority-capped storm is still a deferral"),
        # A storm that is majority GENUINE failure.  A coder regression that
        # merely coincides with a cap must still read as a storm and still
        # exit non-zero, or the deferral branch becomes a place for real bugs
        # to hide.
        (3, 8, 0, False, "a majority-genuine storm is a storm"),
        # Non-storm: failed/total == 0.1.  Not a deferral, because the night
        # was overwhelmingly productive.
        (2, 0, 18, False, "a minority of caps in a healthy run is not a deferral"),
        (0, 0, 5, False, "an all-ok run is not a deferral"),
        (0, 5, 0, False, "an all-genuine-failure storm is not a deferral"),
        # Empty batch: total == 0, and must not ZeroDivisionError anywhere.
        (0, 0, 0, False, "an empty batch is not a deferral"),
    ],
)
def test_is_cap_deferral_truth_table(capped, failed, ok, expected, why):
    result = _run_mixed(capped=capped, failed=failed, ok=ok)
    assert mod.is_cap_deferral(result) is expected, (
        f"{why} (capped={capped} failed={failed} ok={ok} -> "
        f"status={result.status!r} capped={result.capped} "
        f"failed={result.failed})"
    )


@pytest.mark.parametrize(
    "capped, failed, ok, status, deferral",
    [
        (8, 3, 0, "FAILURE", True),
        (3, 8, 0, "FAILURE", False),
        (2, 1, 17, "OK", False),
    ],
)
def test_is_cap_deferral_reads_the_typed_status(capped, failed, ok, status, deferral):
    """Only a FAILURE run whose failures are a majority of caps defers; a
    sub-storm OK run with caps among its failures does not."""
    result = _run_mixed(capped=capped, failed=failed, ok=ok)
    assert isinstance(result.status, mod.CodingStatus)
    assert result.status == mod.CodingStatus[status]
    assert mod.is_cap_deferral(result) is deferral


def test_code_digests_sub_storm_cap_taints_and_excludes_but_still_merges():
    """TAINT-AND-EXCLUDE, the shape evals/runner.py already uses for a capped
    cell: label it and drop it from the reported result, never score it zero
    and never discard its healthy siblings.

    2 capped of 20 leaves 18 genuine records that cost real tokens to produce.
    Throwing them away because two digests found no headroom would be its own
    kind of fabrication -- reporting less than was actually learned.
    """
    result = _run_mixed(capped=2, failed=0, ok=18)

    assert result.status == mod.CodingStatus.OK, "2 of 20 is not a storm"
    assert mod.is_cap_deferral(result) is False
    assert result.capped == 2
    assert len(result.records) == 18, (
        "the 18 genuinely coded records must still merge -- a capped digest is "
        "excluded from the output, not a reason to discard the batch"
    )
    # And the excluded two are not silently gone: they are in `failures`.
    assert len(result.failures) == 2


def test_code_digests_announces_each_cap_through_the_existing_funnel(caplog):
    """Every capped digest is still announced at WARNING through the ONE
    append+log funnel, and the line NAMES the cap.

    Naming it is the point: 20 identical cap lines must stay distinguishable
    from 20 distinct model errors, which is the same property task 4511 added
    per-digest lines to preserve.  The 2026-08-24 journal had 17 lines that
    named nothing at all.
    """
    with caplog.at_level(logging.WARNING, logger="legibility.coder"):
        result = _run_mixed(capped=3, failed=0, ok=1)

    assert result.capped == 3
    lines = [r.getMessage() for r in caplog.records
             if r.name == "legibility.coder"]
    assert len(lines) == 3, (
        f"one WARNING per failed digest, through the single funnel; got "
        f"{lines!r}"
    )
    for line in lines:
        assert "weekly limit" in line.lower(), (
            f"the announcement must NAME the cap, or the journal reads like "
            f"three anonymous failures; got {line!r}"
        )


def test_run_result_failures_stay_two_tuples():
    """`failures` keeps its (session, reason) shape.

    nightly and epsilon both unpack these pairs; widening the tuple to carry
    the cap flag would break every consumer for a fact the batch-level
    `capped` count already reports.
    """
    result = _run_mixed(capped=2, failed=1, ok=1)
    for failure in result.failures:
        assert len(failure) == 2, failure
        session, reason = failure
        assert reason


def test_code_digests_all_succeed_batch_status_ok():
    digests = _batch_digests(3)
    codebook = _tiny_codebook()

    result = mod.code_digests(
        digests, codebook, project="dark_factory", model="haiku",
        invoke=_make_batch_invoke(fail_sessions=set()), invariant_slugs=_NO_SLUGS,
    )

    assert isinstance(result.status, mod.CodingStatus)
    assert result.status == mod.CodingStatus.OK
    assert result.total == 3
    assert result.succeeded == 3
    assert result.failed == 0
    assert len(result.records) == 3
    assert result.failures == []
    for record in result.records:
        assert codebook_mod.validate_coding_record(record) == []


def test_code_digests_majority_failure_batch_status_failure():
    digests = _batch_digests(4)
    codebook = _tiny_codebook()
    fail_sessions = {"batch-sess-0", "batch-sess-1", "batch-sess-2"}

    result = mod.code_digests(
        digests, codebook, project="dark_factory", model="haiku",
        invoke=_make_batch_invoke(fail_sessions), invariant_slugs=_NO_SLUGS,
    )

    assert isinstance(result.status, mod.CodingStatus)
    assert result.status == mod.CodingStatus.FAILURE
    assert result.total == 4
    assert result.succeeded == 1
    assert result.failed == 3
    assert len(result.records) == 1
    assert len(result.failures) == 3
    failure_sessions = {session for session, _reason in result.failures}
    assert failure_sessions == fail_sessions
    for _session, reason in result.failures:
        assert reason


def test_code_digests_exactly_half_failure_is_not_a_storm():
    digests = _batch_digests(4)
    codebook = _tiny_codebook()
    fail_sessions = {"batch-sess-0", "batch-sess-1"}

    result = mod.code_digests(
        digests, codebook, project="dark_factory", model="haiku",
        invoke=_make_batch_invoke(fail_sessions), invariant_slugs=_NO_SLUGS,
    )

    assert result.status == mod.CodingStatus.OK, "exactly half failed is not a storm"
    assert result.total == 4
    assert result.succeeded == 2
    assert result.failed == 2
    assert len(result.records) == 2
    assert len(result.failures) == 2
    failure_sessions = {session for session, _reason in result.failures}
    assert failure_sessions == fail_sessions


# ---------------------------------------------------------------------------
# task 4511: code_digests announces EVERY per-digest failure as it happens.
#
# Not merely a nicer rendering of the aggregate nightly.py already escalates.
# A SUB-STORM batch -- failed/total <= 0.5, e.g. 2 of 4 -- returns
# status="ok", so run_nightly escalates nothing and those failures reach NO
# sink at all today: not the journal, not an escalation, nowhere. Per-digest
# lines also separate a storm of 38 identical ENOENTs from 38 distinct model
# errors, a distinction the single joined aggregate detail flattens.
# ---------------------------------------------------------------------------

def _coder_warnings(caplog):
    """Records at >= WARNING on coder.py's OWN logger, filtered by name so a
    sibling module's records can never be mistaken for these."""
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and r.name == "legibility.coder"
    ]


def _make_crashing_invoke(crash_sessions):
    """Fake invoke that raises a BARE RuntimeError (not InvocationFailed)
    for the named sessions -- the exception class code_digest does NOT catch,
    so it escapes to code_digests' own isolating `except Exception` and lands
    as a `(None, reason)` failure."""
    def fake_invoke(prompt, model):
        for session_id in crash_sessions:
            if session_id in prompt:
                raise RuntimeError(f"unexpected explosion coding {session_id}")
        return json.dumps({"matches": [], "candidates": []})
    return fake_invoke


def test_code_digests_logs_every_failure_in_a_sub_storm_batch(caplog):
    """THE MOTIVATING CASE: 2 of 4 fail, which does not STRICTLY exceed the
    0.5 storm threshold, so status stays "ok" and nightly.py escalates
    nothing. These WARNINGs are the only sink those two failures ever
    reach."""
    digests = _batch_digests(4)
    fail_sessions = {"batch-sess-0", "batch-sess-1"}

    with caplog.at_level(logging.DEBUG, logger="legibility.coder"):
        result = mod.code_digests(
            digests, _tiny_codebook(), project="dark_factory", model="haiku",
            invoke=_make_batch_invoke(fail_sessions), invariant_slugs=_NO_SLUGS,
        )

    assert result.status == mod.CodingStatus.OK, (
        "if this ever became a storm the test would be pinning the wrong "
        "case -- the whole point is that nightly.py stays silent here"
    )

    warned = _coder_warnings(caplog)
    assert len(warned) == 2, (
        f"expected one WARNING per failed digest; got "
        f"{[r.getMessage() for r in warned]}"
    )
    messages = [r.getMessage() for r in warned]
    for session_id in sorted(fail_sessions):
        assert any(session_id in m for m in messages), (
            f"{session_id!r} never reached the journal; got {messages}"
        )
    for session_id in ("batch-sess-2", "batch-sess-3"):
        assert not any(session_id in m for m in messages), (
            f"a SUCCEEDING digest was reported as a failure: {messages}"
        )
    for message in messages:
        assert "could not parse a JSON object" in message, (
            f"the REASON is the diagnosis, not just the session id; got "
            f"{message!r}"
        )


def test_code_digests_logs_one_record_per_failure_in_a_storm(caplog):
    """3 of 4 -- a genuine storm. One line per failure, so an operator can
    tell three identical ENOENTs from three distinct model errors; the
    aggregate nightly.py escalates joins them into one string and loses
    that."""
    digests = _batch_digests(4)
    fail_sessions = {"batch-sess-0", "batch-sess-1", "batch-sess-2"}

    with caplog.at_level(logging.DEBUG, logger="legibility.coder"):
        result = mod.code_digests(
            digests, _tiny_codebook(), project="dark_factory", model="haiku",
            invoke=_make_batch_invoke(fail_sessions), invariant_slugs=_NO_SLUGS,
        )

    assert result.status == mod.CodingStatus.FAILURE

    warned = _coder_warnings(caplog)
    assert len(warned) == 3, (
        f"expected one WARNING per failed digest; got "
        f"{[r.getMessage() for r in warned]}"
    )
    messages = [r.getMessage() for r in warned]
    for session_id in sorted(fail_sessions):
        assert any(session_id in m for m in messages), (
            f"{session_id!r} never reached the journal; got {messages}"
        )


def test_code_digests_logs_the_isolated_crash_path_too(caplog):
    """The OTHER failure path -- code_digests' own isolating `except
    Exception`, which yields `(None, reason)` because the crash happened
    before a session could be attributed. Both paths must reach the journal,
    and the batch must keep going."""
    digests = _batch_digests(3)

    with caplog.at_level(logging.DEBUG, logger="legibility.coder"):
        result = mod.code_digests(
            digests, _tiny_codebook(), project="dark_factory", model="haiku",
            invoke=_make_crashing_invoke({"batch-sess-1"}), invariant_slugs=_NO_SLUGS,
        )

    # The batch kept going: the other two digests still coded.
    assert result.status == mod.CodingStatus.OK
    assert result.total == 3
    assert result.succeeded == 2
    assert len(result.failures) == 1
    session, reason = result.failures[0]
    assert session is None
    assert "unexpected explosion coding batch-sess-1" in reason

    warned = _coder_warnings(caplog)
    assert len(warned) == 1, (
        f"expected exactly one WARNING; got {[r.getMessage() for r in warned]}"
    )
    message = warned[0].getMessage()
    assert "unexpected explosion coding batch-sess-1" in message
    assert "None" in message, (
        f"an unattributable crash must SAY the session is unknown rather "
        f"than omitting it; got {message!r}"
    )


# ---------------------------------------------------------------------------
# The invocation seam, as code_digest relies on it
# ---------------------------------------------------------------------------

def test_no_headroom_is_a_subclass_of_invocation_failed():
    """Every ``except InvocationFailed`` site keeps catching a missing headroom.

    code_digest catches NoHeadroom FIRST and labels the digest capped, while
    census's verify and headroom-probe seams catch only InvocationFailed. A
    sibling type would escape those as an uncaught crash that takes down a
    whole batch: strictly worse than the storm it exists to prevent.
    """
    assert issubclass(session_runner.NoHeadroom, session_runner.InvocationFailed)


@pytest.mark.parametrize("entry", [mod.code_digest, mod.code_digests])
def test_the_invoke_seam_is_required_never_defaulted(entry):
    """No fallback invoke: a caller that forgets one fails at the call rather
    than spawning a CLI under whatever login the process happens to hold.

    Read off the signature, deliberately: calling without one would, on a
    regression, spawn exactly that real CLI from inside a unit test.
    """
    invoke = inspect.signature(entry).parameters["invoke"]

    assert invoke.kind is inspect.Parameter.KEYWORD_ONLY
    assert invoke.default is inspect.Parameter.empty


# ---------------------------------------------------------------------------
# main(argv) end to end over the fake JSON-mode CLI (conftest's
# `fake_claude_cli`) and a hermetic two-account roster. main() opens its own
# pooled SessionRunner; the only seam replaced is that factory, bound to the
# tmp roster and an empty env file so the repo's .env is never read, while the
# operator's login is a sentinel no call may use.
# ---------------------------------------------------------------------------

_P, _Q = "max-p", "max-q"
_EMPTY_VERDICT = json.dumps({"matches": [], "candidates": []})
_UNPARSEABLE = "not parseable as json, sorry"
_CAPPED = {"is_error": True, "rc": 1, "result": REAL_CLI_CAP_HIT_MESSAGES[2]}
"""A verbatim cap whose "resets in 3 hours" parses to a FUTURE reset, so the
gate's reset sweep cannot reopen an account mid-test."""
_AUTH_401 = {
    "is_error": True, "rc": 1, "api_error_status": 401,
    "result": "Failed to authenticate. API Error: 401 OAuth access token is invalid.",
}


@pytest.fixture
def pooled_main(fake_claude_cli, pool_roster, sentinel_login, monkeypatch):
    """The fake CLI, with every runner main() opens drawing on a two-account
    tmp roster. Returns the fake, for ``.plan(...)`` and ``.calls()``."""
    accounts_file, env_file = pool_roster(_P, _Q)
    monkeypatch.setattr(session_runner, "open_pooled_runner", functools.partial(
        session_runner.open_pooled_runner,
        accounts_file=accounts_file, env_file=env_file,
    ))
    monkeypatch.setenv("USAGE_ACCOUNTS_FILE", str(accounts_file))
    return fake_claude_cli


def _write_main_digest(tmp_path, session_id, marker, name):
    """Build a real digest file (via digest.build_digest, mirroring
    _build_digest_text) and write it to tmp_path/name. Returns the Path."""
    records = [_user_text(marker, session_id=session_id)]
    transcript_path = _write_jsonl(tmp_path, records, name=f"{name}.transcript.jsonl")
    text = digest_mod.build_digest(transcript_path, agent_class_override="interactive")
    digest_path = tmp_path / f"{name}.md"
    digest_path.write_text(text, encoding="utf-8")
    return digest_path


def _main_digests(tmp_path, prefix, count):
    return [
        _write_main_digest(tmp_path, f"{prefix}-{i}", f"session {i} confusion", f"{prefix}{i}")
        for i in range(count)
    ]


def _run_main(tmp_path, *args):
    """Run main() with *tmp_path* as the observed project's root."""
    codebook_path = tmp_path / "codebook.yaml"
    codebook_mod.dump(_tiny_codebook(), codebook_path)
    return mod.main([
        *map(str, args), "--codebook", str(codebook_path), "--project", "dark_factory",
        "--project-root", str(tmp_path),
    ])


def test_main_happy_path_writes_valid_jsonl_and_returns_0(
    tmp_path, pooled_main, pool_roster, sentinel_login, capsys,
):
    pooled_main.plan(default={"result": _EMPTY_VERDICT})
    digests = [
        _write_main_digest(tmp_path, "main-sess-1", "first session confusion", "d1"),
        _write_main_digest(tmp_path, "main-sess-2", "second session confusion", "d2"),
    ]
    out_path = tmp_path / "out.jsonl"

    rc = _run_main(tmp_path, *digests, "--out", out_path)

    assert rc == 0
    lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [json.loads(line) for line in lines]
    assert [codebook_mod.validate_coding_record(record) for record in records] == [[], []]
    assert {record["session"] for record in records} == {"main-sess-1", "main-sess-2"}
    captured = capsys.readouterr()
    assert "status=ok " in captured.err, "a StrEnum status renders as its value"
    assert "total=2" in captured.err
    assert "failed=0" in captured.err
    calls = pooled_main.calls()
    assert len(calls) == 2
    for call in calls:
        assert call["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == pool_roster.token(_P)
        assert not call["env"]["CLAUDE_CONFIG_DIR"].startswith(str(sentinel_login)), (
            "a coded digest must run under the runner's own config dir, never "
            "the operator's login"
        )


def test_main_every_account_capped_defers_with_exit_zero_and_an_honest_tally(
    tmp_path, pooled_main, capsys,
):
    """A capped night is not a failed night (task 4736; Leo's directive,
    sibling task 4503): exit 0 and ``coder: DEFERRED``. The tally stays
    honest — status=failure, nothing coded, every digest counted capped —
    because "deferred, nothing coded" must never read as "coded fine, found
    nothing"."""
    pooled_main.plan(default=_CAPPED)
    out_path = tmp_path / "out.jsonl"

    rc = _run_main(tmp_path, *_main_digests(tmp_path, "main-capped", 3), "--out", out_path)

    assert rc == 0, (
        "a capped night must not exit non-zero -- that is what turned "
        "2026-08-24 into an infra incident for a condition ruled normal"
    )
    assert out_path.read_text(encoding="utf-8") == "", (
        "a deferred night writes ZERO records -- nothing was ever coded"
    )
    err = capsys.readouterr().err
    assert "coder: DEFERRED" in err, err
    assert "FAILURE" not in err, err
    assert "all 2 pool accounts capped" in err, (
        f"the exhaustion reason must reach the operator; got {err!r}"
    )
    for field in ("status=failure ", "total=3", "succeeded=0", "failed=3", "capped=3"):
        assert field in err, (field, err)


def test_main_every_account_rejecting_its_credentials_fails_loudly(
    tmp_path, pooled_main, capsys,
):
    """Rejected credentials never clear at the weekly reset, so they are not
    weather: exit 1 and ``coder: FAILURE``, never a deferral (task 5947)."""
    pooled_main.plan(default=_AUTH_401)

    rc = _run_main(tmp_path, *_main_digests(tmp_path, "main-auth", 3))

    assert rc == 1
    err = capsys.readouterr().err
    assert "coder: FAILURE" in err, err
    assert "DEFERRED" not in err, err
    assert "credentials rejected" in err, err
    assert "capped=0" in err, err


def test_main_storm_writes_zero_records_truncates_a_stale_out_and_fails_loudly(
    tmp_path, pooled_main, capsys,
):
    """A genuine storm carrying no caps exits 1 with ``coder: FAILURE`` -- the
    boundary the deferral rests on -- and never leaves a PRIOR run's --out
    looking like this run's output."""
    pooled_main.plan(default={"result": _UNPARSEABLE})
    out_path = tmp_path / "out.jsonl"
    out_path.write_text(
        json.dumps({
            "session": "prior-run-session", "date": "2026-07-01",
            "project": "dark_factory", "agent_class": "interactive",
            "matches": [], "candidates": [],
        }) + "\n",
        encoding="utf-8",
    )

    rc = _run_main(tmp_path, *_main_digests(tmp_path, "main-storm", 3), "--out", out_path)

    assert rc == 1
    assert out_path.read_text(encoding="utf-8") == "", (
        "a stale --out from a prior run must be truncated on a storm, "
        "never left holding a previous run's records"
    )
    err = capsys.readouterr().err
    assert "coder: FAILURE" in err, err
    assert "DEFERRED" not in err, err
    assert "failed=3" in err, err
    assert "capped=0" in err, err


def test_main_digests_dir_skips_subdirectories(tmp_path, pooled_main, capsys):
    """iterdir() also yields subdirectories, and read_text() on one raises
    IsADirectoryError -- they must be filtered out, not crash the run."""
    pooled_main.plan(default={"result": _EMPTY_VERDICT})
    digests_dir = tmp_path / "digests"
    digests_dir.mkdir()
    records = [_user_text("a confusing correction", session_id="dir-sess-1")]
    transcript_path = _write_jsonl(tmp_path, records, name="dir.transcript.jsonl")
    text = digest_mod.build_digest(transcript_path, agent_class_override="interactive")
    (digests_dir / "d1.md").write_text(text, encoding="utf-8")
    (digests_dir / "a_subdir").mkdir()
    out_path = tmp_path / "out.jsonl"

    rc = _run_main(tmp_path, "--digests", digests_dir, "--out", out_path)

    assert rc == 0
    lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["session"] == "dir-sess-1"


# ---------------------------------------------------------------------------
# task 6400: the quality Definition is the minting test, and the coder is told
# the observed project's invariant slugs (plans/census-incremental-prd.md R9,
# §4.8 rows 15 and 17). Expected texts are computed from the normative doc at
# test time (quality_doc_texts), never restated.
# ---------------------------------------------------------------------------


def _block(prompt, name):
    lines = prompt.splitlines()
    start = lines.index(f"=== {name} ===")
    body = []
    for line in lines[start + 1:]:
        if line.startswith("=== "):
            break
        body.append(line)
    return body


def _bullets(block):
    return [line for line in block if line.startswith("- ")]


def _slugged_prompt(invariant_slugs):
    return mod.build_prompt("digest text", "codebook index", invariant_slugs=invariant_slugs)


def _never_invoked(*args, **kwargs):
    pytest.fail("invoke reached: invariant_slugs acquired a default")


@pytest.mark.parametrize(
    "call",
    [
        lambda: mod.build_prompt("digest text", "codebook index"),  # pyright: ignore[reportCallIssue]
        lambda: mod.code_digest("digest text", {}, project="p", invoke=_never_invoked),  # pyright: ignore[reportCallIssue]
        lambda: mod.code_digests([], {}, project="p", invoke=_never_invoked),  # pyright: ignore[reportCallIssue]
    ],
    ids=["build_prompt", "code_digest", "code_digests"],
)
def test_the_invariant_slugs_are_required_never_defaulted(call):
    """A default would tell the miner a project declares no slugs, silently."""
    with pytest.raises(TypeError):
        call()


def test_the_prompt_carries_the_quality_definition_and_no_heuristic():
    prompt = _slugged_prompt(("a-slug", "b-slug"))

    assert definition_body() in prompt
    for headline in heuristic_headlines():
        assert headline not in prompt


def test_the_prompt_lists_the_invariant_slugs_in_order():
    block = _block(_slugged_prompt(("a-slug", "b-slug")), "INVARIANT SLUGS")

    assert _bullets(block) == ["- a-slug", "- b-slug"]


def test_a_project_without_slugs_is_stated_not_omitted():
    block = _block(_slugged_prompt(()), "INVARIANT SLUGS")

    assert _bullets(block) == []
    assert any(str(invariants.DOC_RELPATH) in line for line in block)


@pytest.mark.parametrize("invariant_slugs", [("a-slug",), ()])
def test_the_prompt_prescribes_exactly_one_json_reply_line(invariant_slugs):
    lines = _slugged_prompt(invariant_slugs).splitlines()

    assert len([line for line in lines if line.startswith("{")]) == 1


def _recording_invoke(prompts):
    def fake_invoke(prompt, model):
        prompts.append(prompt)
        return json.dumps({"matches": [], "candidates": []})

    return fake_invoke


def test_code_digest_passes_the_slugs_to_the_prompt():
    prompts = []

    result = mod.code_digest(
        _hand_digest("slug-sess", "marker"), _tiny_codebook(), project="dark_factory",
        invariant_slugs=("a-slug",), invoke=_recording_invoke(prompts),
    )

    assert result.ok
    assert _bullets(_block(prompts[0], "INVARIANT SLUGS")) == ["- a-slug"]


def test_code_digests_passes_the_slugs_to_every_prompt():
    prompts = []

    mod.code_digests(
        [_hand_digest("slug-a", "one"), _hand_digest("slug-b", "two")], _tiny_codebook(),
        project="dark_factory", invariant_slugs=("a-slug",), invoke=_recording_invoke(prompts),
    )

    assert len(prompts) == 2
    assert all(_bullets(_block(p, "INVARIANT SLUGS")) == ["- a-slug"] for p in prompts)


@pytest.mark.parametrize(
    "definition_section",
    [
        "## Definition\n\n",
        "## Renamed definition\n\nSome text.\n\n",
        "## Definition\n\nA literal { brace in the definition.\n\n",
    ],
    ids=["emptied", "renamed", "braced"],
)
def test_a_broken_quality_definition_fails_every_digest(
    tmp_path, monkeypatch, definition_section
):
    """Minting against no Definition would be silent; a failed batch is not."""
    doc = tmp_path / "code_quality.md"
    doc.write_text(
        "# Code quality\n\n" + definition_section + "## The fourteen heuristics\n\n1. **One**\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(code_quality, "NORMATIVE_DOC", doc)
    prompts = []

    run = mod.code_digests(
        _batch_digests(2), _tiny_codebook(), project="dark_factory",
        invariant_slugs=("a-slug",), invoke=_recording_invoke(prompts),
    )

    assert prompts == []
    assert run.records == []
    assert run.status == mod.CodingStatus.FAILURE
    assert len(run.failures) == 2
    assert all("## Definition" in reason for _session, reason in run.failures)


def test_main_reads_the_slugs_from_the_project_root(tmp_path, pooled_main):
    pooled_main.plan(default={"result": _EMPTY_VERDICT})
    doc = tmp_path / invariants.DOC_RELPATH
    doc.parent.mkdir(parents=True)
    doc.write_text("## INV-1 `cli-visible-slug`\n", encoding="utf-8")

    rc = _run_main(tmp_path, *_main_digests(tmp_path, "main-slug", 1))

    assert rc == 0
    assert any(
        "cli-visible-slug" in call["stdin"] or "cli-visible-slug" in " ".join(call["argv"])
        for call in pooled_main.calls()
    )


def test_coder_runs_standalone_and_takes_a_project_root():
    """Outside pytest nothing else puts orchestrator/src on sys.path, so this
    proves coder.py's own bootstrap resolves the code-quality Definition accessor."""
    completed = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "legibility" / "coder.py"), "--help"],
        cwd=_REPO_ROOT, capture_output=True, text=True,
        timeout=cli_timeout_from_env("LEGIBILITY_CODER_CLI_TEST_TIMEOUT"),
    )

    assert completed.returncode == 0, completed.stderr
    assert "--project-root" in completed.stdout


# ---------------------------------------------------------------------------
# task 5791: the reply build_prompt prescribes is the reply code_digest reads.
# ---------------------------------------------------------------------------


def _prescribed_reply():
    prompt = mod.build_prompt("digest text", "codebook index", invariant_slugs=_NO_SLUGS)
    [line] = [line for line in prompt.splitlines() if line.startswith("{")]
    return json.loads(line)


def _filled(key, field, value):
    if value != "...":
        return value
    if field == "entry_id":
        return "one-shot-subagent-contract"
    if field.endswith("_phase"):
        return "unknown"
    return f"populated {key} {field}"


def test_a_reply_shaped_as_the_prompt_prescribes_reaches_the_merger():
    reply = {
        key: [{field: _filled(key, field, value) for field, value in item.items()} for item in items]
        for key, items in _prescribed_reply().items()
    }
    populated = [
        value
        for items in reply.values()
        for item in items
        for value in item.values()
        if isinstance(value, str) and value.startswith("populated ")
    ]

    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "marker"), _tiny_codebook(), project="dark_factory",
        invariant_slugs=_NO_SLUGS, invoke=lambda prompt, model: json.dumps(reply),
    )

    assert result.ok, result.reason
    assert result.record is not None
    merge = codebook_mod.apply_coding_records(
        _tiny_codebook(), [result.record], invariant_slugs=(),
    )
    assert merge.invalid_records == ()
    assert merge.skipped_deletions == ()
    assert merge.counts.matched == 1
    assert merge.counts.candidates_applied == 1
    merged_text = json.dumps(merge.codebook)
    assert populated
    assert [value for value in populated if value not in merged_text] == []


_RULE_STAMP = {"method": "title", "run_id": "census-reify-20261116"}


def _code_reify(reply) -> dict:
    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "marker"), reify_fit.reify_codebook_at_rest(), project="reify",
        invariant_slugs=_NO_SLUGS, invoke=lambda prompt, model: json.dumps(reply),
    )
    assert result.ok, result.reason
    assert result.record is not None
    return result.record


def test_a_reply_never_carries_a_rule_stamp():
    record = _code_reify({
        "matches": [{"entry_id": reify_fit.ENTRY_ID, "note": "same", "attached_by": _RULE_STAMP}],
        "candidates": [{"title": "A novel shape", "attached_by": _RULE_STAMP}],
    })

    assert record["matches"] == [{"entry_id": reify_fit.ENTRY_ID, "note": "same"}]
    assert record["candidates"] == [{"title": "A novel shape"}]


def test_a_match_claiming_a_rule_attach_never_counts_toward_the_filing_gate():
    record = _code_reify({
        "matches": [{"entry_id": reify_fit.ENTRY_ID, "note": "same", "attached_by": _RULE_STAMP}],
        "candidates": [],
    })

    merge = codebook_mod.apply_coding_records(reify_fit.reify_codebook_at_rest(), [record], invariant_slugs=())

    assert merge.invalid_records == ()
    entry = codebook_mod.record_by_id(merge.codebook["entries"], reify_fit.ENTRY_ID, kind="entry")
    assert sighting_fit.standings(merge.codebook, entry)[_SESSION_ID] is sighting_fit.Standing.UNEVIDENCED
    assert sighting_fit.counted_sessions(merge.codebook, entry) == frozenset({reify_fit.FOUNDING_SESSION})


@pytest.mark.parametrize(
    ("reply", "named_keys"),
    [
        ({"verified": False, "reason": "cannot verify the cluster"}, ("matches", "candidates")),
        ({}, ("matches", "candidates")),
        ({"matches": []}, ("candidates",)),
        ({"hits": [{"entry_id": "one-shot-subagent-contract"}], "candidates": []}, ("matches",)),
        ({"matches": None, "candidates": []}, ("matches",)),
        ({"verified": False, "reason": REAL_CLI_CAP_MESSAGES[0]}, ("matches", "candidates")),
    ],
    ids=[
        "foreign_verdict_shape",
        "empty_object",
        "candidates_missing",
        "renamed_key",
        "null_where_a_list_is_prescribed",
        "foreign_verdict_quoting_a_banner",
    ],
)
def test_code_digest_a_reply_off_the_prescribed_schema_is_a_failure_not_an_empty_verdict(
    reply, named_keys
):
    """A parsed reply missing a key build_prompt prescribes is not "coded fine,
    found nothing" (never-fabricate)."""
    result = mod.code_digest(
        _hand_digest(_SESSION_ID, "marker"), _tiny_codebook(), project="dark_factory",
        invariant_slugs=_NO_SLUGS, invoke=lambda prompt, model: json.dumps(reply),
    )

    assert result.ok is False
    assert result.record is None
    assert result.capped is False
    assert result.session == _SESSION_ID
    assert [key for key in named_keys if key not in result.reason] == []
