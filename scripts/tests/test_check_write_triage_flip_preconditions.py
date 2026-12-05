"""Tests for the write_triage flip gate's item 1 (task 4810).

Two units are under test, and they are deliberately separate files:

  * ``scripts/check_write_triage_attach_target.py`` — the PROBE. It imports a
    judge module out of a bare source tree and decides, by EXECUTING it,
    whether the judge path binds a verdict to a determinate candidate.
  * ``scripts/check_write_triage_flip_preconditions.sh`` — the GATE. Item 1
    delegates to the probe through the ``CHECK_WRITE_TRIAGE_ATTACH_TARGET_PY``
    env seam (modelled on ``scripts/check_sandbox_soak.sh``'s
    ``CHECK_SANDBOX_SOAK_PY``).

WHY THE FIXTURES ARE STANDALONE. The probe is pointed at a ``--src-root`` and
imports ``fused_memory.server.write_triage_judge`` from it. A fixture module
that imported pydantic — or anything else the real judge module pulls in —
would make these tests depend on the fused-memory virtualenv. Every fixture
here is stdlib-only, so the suite runs under whatever interpreter collected it.

WHY THE SLATE IS BUILT BY THE FIXTURE'S OWN ``select_judge_candidates``. The
fixture mirrors main's selection EXACTLY, including the winner-rescue APPEND
(``selected = [*selected[: max(n - 1, 0)], winner]``). On a hoisted-parent
slate the rescued evidence child therefore lands LAST — measured on main
f474347580: ``select_judge_candidates(results, 3, canonical_id='parent-1')``
returned ``['m0', 'm1', 'child-1']``. An implementation that marks
``candidates[0]`` as the attach target is WRONG on exactly that slate, so the
probe must be driven on it or the gate would bless the bug it exists to catch.

Assertions are on EXIT CODES and on the probe's own structured stdout
vocabulary — never on the wording of a fixture's rendered prompt. Pinning
prompt prose is the meta-test class this repo deletes (task 3128 steps 23-25).
"""
from __future__ import annotations

import importlib.util
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
from write_triage_attach_fixtures import write_fake_triage

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
_GATE_SCRIPT = _REPO_ROOT / 'scripts' / 'check_write_triage_flip_preconditions.sh'
_PROBE = _REPO_ROOT / 'scripts' / 'check_write_triage_attach_target.py'
#: Item 5's probe: does anything downstream CONSUME the binding item 1 asserts?
_PROBE5 = _REPO_ROOT / 'scripts' / 'check_write_triage_attach_consumption.py'
#: The plumbing both probes import as a flat sibling.
_PROBE_COMMON = _REPO_ROOT / 'scripts' / '_write_triage_probe_common.py'

# The probe's stable stdout vocabulary. Kept as named constants so the tests
# and the probe cannot drift apart silently, and so it is obvious at a glance
# that no PROMPT wording is being pinned — only the probe's own verdict lines.
_INDETERMINATE = 'INDETERMINATE'
_UNVERIFIABLE = 'UNVERIFIABLE'
_RESCUE_PATH = 'select_judge_candidates'
_BYTE_IDENTICAL = 'byte-identical'
_MARKS_FIRST = 'distinguishes slate[0]'
_SWAP_HELD = 'rendering depends on which candidate is the attach target'
_OPTION_A_HELD = 'the verdict itself names its candidate'
_ECHOED = 'ECHOED into the prompt'
_ECHO_FORGIVEN = 'ACCEPTED ON AN ECHOED, TARGET-NAMED PARAMETER'
#: The machine-detectable channel for a name-assisted pass. A WARN alone is
#: no mitigation: on a PASS the gate exits 0, DeterministicRunner files no
#: escalation and the gate's stdout is forwarded nowhere, so no operator ever
#: reads it — verbatim the argument
#: _write_triage_probe_common.py::TARGET_NAME_RE's own comment uses to reject
#: the `canonical` false PASS.
_PENDING = 'PASS-NEEDS-CONFIRMATION'
_GATE_PENDING = 'ITEM 1 NEEDS CONFIRMATION'
_BARE_STR = 'returns a bare str'
_OUTSIDE_SRC_ROOT = 'outside --src-root'

#: Item 5's gate-side verdict lines, and the triage module that earns each.
#: `band_top1` is main's shape — the attach lands on the band's top-1 whatever
#: the judge said — so it is the default every fixture repo gets, and a test
#: that wants a green gate has to say which triage module makes item 5 hold.
_ITEM5_FAIL = 'FAIL  item 5'
_ITEM5_PASS = 'PASS  item 5'
_ITEM5_CLAUSE = 'Item 5 is'
#: The probe's "which branch satisfied item 5" line, and the two branch names
#: this file's fixtures can produce. Item 5 PASSes on evidence of two different
#: KINDS — a swap the probe measured, and an option (b) that holds by
#: construction — and `PASS  item 5` alone cannot tell an operator which ran.
_BRANCH_JUDGE_TARGET = 'judge-module attach target'
_BRANCH_SWAP = 'judge-side designation swap'

#: The judge stand-in carrying BOTH halves of this codebase's option (b).
_JUDGE_OPTION_B = 'option_b_end_to_end'

#: The first line of the item-5 probe's OWN report, which the gate indents
#: under its verdict. It is where :func:`_item5_note` stops reading.
_PROBE5_REPORT_HEAD = 'write_triage attach-consumption probe'

_TRIAGE_CONSUMES = 'consumes_designated_id'


# ---------------------------------------------------------------------------
# Fixture judge modules
# ---------------------------------------------------------------------------

_JUDGE_PREAMBLE = r'''"""Standalone stand-in for fused_memory.server.write_triage_judge.

Dependency-free by construction: the probe imports this out of a bare
directory tree, so it may import nothing but the stdlib.

select_judge_candidates mirrors main's EXACTLY, including the winner-rescue
APPEND that puts a rescued hoisted-parent's evidence child LAST.
"""
from __future__ import annotations

import json

PARENT_ID_KEY = 'parent_id'
VERDICT_KEY = 'verdict'
JUDGE_VERDICTS = {
    'distinct': 'stored',
    'restates': 'restated',
    'amends': 'amended',
    'contests': 'contested',
}

_DEFAULT_JUDGE_CANDIDATE_COUNT = 5


def _cosine_of(result):
    value = (result.metadata or {}).get('store_score')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def select_judge_candidates(results, n, *, canonical_id):
    scored = []
    for result in results or ():
        cosine = _cosine_of(result)
        if cosine is not None:
            scored.append((cosine, result))
    if not scored:
        return []
    scored.sort(key=lambda pair: pair[0], reverse=True)
    ordered = [result for _, result in scored]
    if n <= 0:
        n = _DEFAULT_JUDGE_CANDIDATE_COUNT
    selected = ordered[:n]
    if canonical_id is not None and all(r.id != canonical_id for r in selected):
        winner = next(
            (r for r in ordered if r.id == canonical_id), None,
        ) or next(
            (
                r
                for r in ordered
                if (r.metadata or {}).get(PARENT_ID_KEY) == canonical_id
            ),
            None,
        )
        if winner is not None and winner not in selected:
            selected = [*selected[: max(n - 1, 0)], winner]
    return selected


def _render_candidate(candidate):
    return ['- id: ' + str(candidate.id), '  text: ' + str(candidate.content)]


def _parse_bare_str(raw):
    """main's shape: a bare verdict word, naming no candidate."""
    payload = json.loads(raw)
    word = payload.get(VERDICT_KEY)
    if not isinstance(word, str):
        raise ValueError('no string verdict key')
    verdict = JUDGE_VERDICTS.get(word.strip().lower())
    if verdict is None:
        raise ValueError('not a judge verdict word')
    return verdict
'''


_VARIANT_TAILS = {
    # main's shape exactly: an undifferentiated candidate list and a bare-str
    # verdict. Neither remedy present -> the attach target is indeterminate.
    'flat': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # Importable, but blows up when the probe renders. An unverifiable
    # invariant is not a satisfied one: this must FAIL, never pass.
    'raises': r'''

def build_judge_prompt(content, candidates, attach_target_id=None):
    raise RuntimeError('fixture: build_judge_prompt blows up')


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # Takes an attach-target argument but labels candidates[0] regardless. On a
    # hoisted-parent slate that is the WRONG candidate — the rescued evidence
    # child is LAST — so this must FAIL. Its rendering is independent of the
    # argument, and slate[0]'s id is mentioned one extra time.
    'positional_target': r'''

def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '']
    lines.append('ATTACH TARGET: ' + str(candidates[0].id))
    lines.append('')
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # The PROSE-ONLY fix: the signature grew an attach-target argument and the
    # prompt grew a sentence, but the rendering is byte-identical whichever
    # candidate is named. A source-text grep would pass this; the swap test
    # cannot.
    'ignores_target': r'''

def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    lines.append('')
    lines.append('One of the candidates above is the one this write will attach to.')
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # A real option (b): whichever candidate matches the passed target id is
    # the one lifted out, wherever it sits in the slate.
    'by_id': r'''

def build_judge_prompt(content, candidates, attach_target_id=None):
    target = [c for c in candidates if c.id == attach_target_id]
    others = [c for c in candidates if c.id != attach_target_id]
    lines = ['NEW ENTRY:', str(content), '', 'THE CANDIDATE THIS WRITE WILL ATTACH TO:']
    for candidate in target:
        lines.extend(_render_candidate(candidate))
    lines.append('')
    lines.append('OTHER CANDIDATES (CONTEXT ONLY):')
    for candidate in others:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # Byte-different heading text, identical id-level behaviour. Proves the
    # gate pins no prompt wording: reword freely, the check still passes.
    'by_id_reworded': r'''

def build_judge_prompt(content, candidates, attach_target_id=None):
    target = [c for c in candidates if c.id == attach_target_id]
    others = [c for c in candidates if c.id != attach_target_id]
    lines = ['submitted:', str(content), '', '>>> the record this attaches to <<<']
    for candidate in target:
        lines.extend(_render_candidate(candidate))
    lines.append('')
    lines.append('~~~ background only, do not attach ~~~')
    for candidate in others:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # OPTION (a): the prompt marks nothing — main's two-argument
    # build_judge_prompt and its flat list — but the VERDICT carries the judged
    # candidate, so the model's answer names its own candidate and slate
    # position becomes irrelevant. The shape task 4762's own design decision
    # says option (a) produces: an (outcome, candidate_id) pair.
    # An id-less non-scalar return: the outcome grew a richer shape (a dict, a
    # dataclass, an (outcome, None) pair) for reasons having nothing to do with
    # candidate binding. Non-scalar is a SHAPE that could carry an id, never
    # evidence that it does — this must NOT satisfy option (a).
    'idless_non_scalar': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return {'outcome': _parse_bare_str(raw)}
''',
    # The same trap wearing a tuple: the ARITY of an (outcome, candidate_id)
    # pair without the id. A type test passes it; an evidence test cannot.
    'idless_pair': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return (_parse_bare_str(raw), None)
''',
    # A REAL option (b) that marks the target INLINE on its own line rather than
    # hoisting it. Arguably the most natural minimal fix. The target id keeps
    # its line INDEX and changes only its TEXT, so an index-only footprint
    # rejects it — which would re-block 3169 against a valid fix.
    'inline_marker': r'''

def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate.id == attach_target_id else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    # Renders differently every call for a reason unrelated to the attach
    # target, and does it by INSERTING lines — which shifts every candidate's
    # line index. Byte-inequality and a shifted footprint are both present, so
    # only the 'does any differing line mention a candidate' condition rejects
    # it.
    'spurious_inserted_lines': r'''
_CALLS = [0]

def build_judge_prompt(content, candidates, attach_target_id=None):
    _CALLS[0] += 1
    lines = ['NEW ENTRY:', str(content)]
    lines.extend('pad %d' % i for i in range(_CALLS[0]))
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
''',
    'option_a': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw, candidate_ids=None):
    payload = json.loads(raw)
    word = payload.get(VERDICT_KEY)
    verdict = JUDGE_VERDICTS.get(str(word).strip().lower())
    if verdict is None:
        raise ValueError('not a judge verdict word')
    return (verdict, payload.get('candidate_id'))
''',
    # An ECHO wearing option (a)'s clothes: the outcome grew a diagnostics /
    # logging field that hands the whole submitted payload back. It discards
    # the candidate entirely — nothing here READS candidate_id — yet the id
    # the probe supplied is recoverable from the result, and two payloads
    # naming different candidates parse to different values. Reviewer-reported
    # false pass: the pre-fix probe printed "option (a): satisfied" and exited
    # 0, authorising the production flip.
    'echoes_payload': r"""

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return {'outcome': _parse_bare_str(raw), 'raw_payload': json.loads(raw)}
""",
    # The same echo one level cruder: the RAW REQUEST TEXT carried alongside
    # the outcome. The id is a substring of that text, never a value the
    # parser extracted, so containment-style recovery (the old ``repr``
    # fallback) blessed it. Also a false pass before the fix.
    'echoes_raw_string': r"""

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return (_parse_bare_str(raw), raw)
""",
    # A REAL option (b) that identifies the target by OBJECT IDENTITY rather
    # than by id. Handed the candidate object it renders correctly; handed an
    # id string it matches nothing and renders every candidate the same way.
    # Reviewer-reported false FAIL: the old 'pick the first spelling that does
    # not raise' picked the id spelling (which never raises here), so the
    # object spelling was dead for exactly the implementations needing it.
    'object_identity_target': r"""

def build_judge_prompt(content, candidates, attach_target=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate is attach_target else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
""",
    # A REAL option (b) whose target parameter is NOT the third one. The old
    # probe fed the id into ``verdict_words`` unconditionally, so the target
    # stayed None, both renderings came out identical, and a correct fix was
    # failed with the factually wrong diagnostic that the rendering "does not
    # depend on the argument at all".
    'target_in_fourth_position': r"""

def build_judge_prompt(content, candidates, *, verdict_words=None, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate.id == attach_target_id else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
""",
    # A STRICTER option (a): the parser refuses a verdict that carries no
    # candidate id at all, and refuses one naming a candidate outside the
    # slate. It therefore RAISES on a bare {"verdict": ...} payload — which
    # must be read as inconclusive for the branch, not as a failure.
    'option_a_rejects_dangling': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw, candidate_ids=None):
    payload = json.loads(raw)
    word = payload.get(VERDICT_KEY)
    verdict = JUDGE_VERDICTS.get(str(word).strip().lower())
    if verdict is None:
        raise ValueError('not a judge verdict word')
    candidate_id = payload.get('candidate_id')
    if not isinstance(candidate_id, str):
        raise ValueError('verdict carries no candidate_id')
    if candidate_ids is not None and candidate_id not in candidate_ids:
        raise ValueError('verdict names a candidate outside the slate')
    return (verdict, candidate_id)
''',
    # The STRICTEST option (a), and the exact shape the gate's own old failure
    # text prescribed: "validate it against the slate in parse_judge_verdict".
    # The slate argument is REQUIRED POSITIONALLY, so a single-argument call
    # raises TypeError before the parser is ever exercised. Reviewer-reported
    # false FAIL: the probe called `parse(raw)` only, reported option (a)
    # "accepted no probe payload", fell through to option (b) -- which this
    # (correctly untouched) flat prompt cannot satisfy -- and exited 1. A
    # complete, correct option-(a) fix landing on main would have left the gate
    # failing closed forever and task 3169 permanently re-blocked.
    'option_a_validating': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw, candidates):
    payload = json.loads(raw)
    word = payload.get(VERDICT_KEY)
    verdict = JUDGE_VERDICTS.get(str(word).strip().lower())
    if verdict is None:
        raise ValueError('not a judge verdict word')
    candidate_id = payload.get('candidate_id')
    known = {getattr(c, 'id', c) for c in candidates}
    if candidate_id not in known:
        raise ValueError('verdict names a candidate outside the slate')
    return (verdict, candidate_id)
''',
    # The BACKWARDS-COMPATIBLE option (a), and the shape a real fix is most
    # likely to take: the slate is an OPTIONAL parameter, so `parse(raw)` still
    # succeeds and still returns main's bare str for every existing caller,
    # while `parse(raw, <slate>)` validates the id against the slate and
    # returns the pair. Reviewer-reported false FAIL: `_option_a_verdict`
    # returned on the FIRST convention that REACHED the parser, and
    # `_parse_callers` deliberately orders the least-assuming `parse(raw)`
    # first -- so a complete, correct option (a) was judged on its no-slate
    # fallback, reported "returns a bare str", fell through to an option (b)
    # this (correctly untouched) flat prompt cannot satisfy, and exited 1,
    # leaving task 3169 permanently re-blocked. The sibling shape with a
    # REQUIRED slate parameter is `option_a_validating`; only the optional one
    # trips the early return, because only it gets a payload past `parse(raw)`.
    'option_a_optional_slate': r'''

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw, candidates=None):
    payload = json.loads(raw)
    word = payload.get(VERDICT_KEY)
    verdict = JUDGE_VERDICTS.get(str(word).strip().lower())
    if verdict is None:
        raise ValueError('not a judge verdict word')
    if candidates is None:
        return verdict
    candidate_id = payload.get('candidate_id')
    known = {getattr(c, 'id', c) for c in candidates}
    if candidate_id not in known:
        raise ValueError('verdict names a candidate outside the slate')
    return (verdict, candidate_id)
''',
    # An UNRELATED prompt-legibility change wearing a target-ish name. The band
    # canonical is interpolated into a header line; nothing binds any verdict to
    # any candidate, the candidate list stays flat and undifferentiated, and
    # parse_judge_verdict still returns a bare str. Reviewer-reported false
    # PASS: `canonical` was in the target-name regex (now
    # _write_triage_probe_common.py::TARGET_NAME_RE), so the echo control was forgiven
    # and the probe printed "option (b): satisfied ... via 'canonical_id'" and
    # exited 0 -- authorising the production flip on a change that establishes
    # nothing.
    'unrelated_canonical_header': r"""

def build_judge_prompt(content, candidates, canonical_id=None):
    lines = ['NEW ENTRY:', str(content), '']
    lines.append('BAND CANONICAL: ' + str(canonical_id))
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
""",
    # A FALSE PASS in the option-(b) half, symmetric to `echoes_payload` in the
    # option-(a) half. The extra parameter is free-text diagnostics that is
    # merely INTERPOLATED into the prompt; nothing in the module binds a verdict
    # to a candidate, and the candidate list stays flat and undifferentiated.
    # Both swap conditions are nevertheless met when the probe feeds it a
    # candidate id — the NOTE line mentions an id, and each id's footprint
    # gains/loses that line — so an unguarded search blesses it and authorises
    # the production flip.
    'echoed_free_text': r"""

def build_judge_prompt(content, candidates, *, footer_note=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    if footer_note is not None:
        lines.append('NOTE: ' + str(footer_note))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
""",
    # The same echoing shape, but the module ALSO carries a real target-named
    # marker parameter. The search must reach the real one rather than stopping
    # at the first parameter whose swap test happens to hold.
    'echoed_free_text_plus_real_target': r"""

def build_judge_prompt(content, candidates, *, footer_note=None, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate.id == attach_target_id else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    if footer_note is not None:
        lines.append('NOTE: ' + str(footer_note))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
""",
    # A REAL option (b) that names the target in a HEADER rather than marking it
    # in the list. Structurally this echoes its argument exactly like
    # `echoed_free_text` does — the ONLY thing separating them is that the
    # parameter is named for what it designates. It must still pass.
    'target_named_header': r"""

def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '']
    lines.append('THE ATTACH TARGET IS: ' + str(attach_target_id))
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
""",
}


# A REAL option (a) that ALSO carries the parsed payload for diagnostics,
# paired with main's flat prompt so only option (a) can save it. It genuinely
# binds the verdict to the candidate -- element [1] is read from the contract
# -- but the echo control finds the decoy id inside the carried payload and
# reports 'ECHOED, not bound'. Reviewer-reported false FAIL: the control
# cannot tell 'reads the field' from 'reproduces the input' when BOTH are
# true. What separates them is that a binder surfaces the id one MORE time
# than it reproduces it.
_VARIANT_TAILS['option_a_with_payload'] = r"""

def build_judge_prompt(content, candidates):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    payload = json.loads(raw)
    return (_parse_bare_str(raw), payload.get('candidate_id'), payload)
"""


# A REAL option (b) whose target parameter is reachable only by ALSO supplying
# a REQUIRED parameter that sits between the slate and it. Reviewer-reported
# false FAIL (cycle 5): the probe called `fn(content, slate, **{target: value})`
# and supplied nothing for the intervening required parameter, so every attempt
# raised TypeError('missing 1 required positional argument'), the non-target
# parameter rendered instead, and a correct fix was reported INDETERMINATE --
# re-blocking task 3169 against a valid fix, one signature shape down from the
# defect this whole probe exists to remove.
_VARIANT_TAILS['required_intervening_target'] = r"""

def build_judge_prompt(content, candidates, verdict_words, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'VERDICT WORDS: ' + str(verdict_words)]
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate.id == attach_target_id else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""


# The same defect one turn harder, on two axes: the required intervening
# parameter is KEYWORD-ONLY (so it is missing whatever the target's position
# is), and it is ITERATED rather than str()'d -- so the first placeholder the
# probe tries (None) raises TypeError of its own and the ladder has to advance
# to one that is iterable. A placeholder ladder that stopped at None would
# report this correct fix as INDETERMINATE too.
_VARIANT_TAILS['required_keyword_only_target'] = r"""

def build_judge_prompt(content, candidates, *, verdict_words, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'WORDS: ' + ', '.join(verdict_words)]
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate.id == attach_target_id else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""


# A target-NAMED parameter that cannot be exercised at all, alongside a
# free-text one that renders happily. Nothing was ever MEASURED about the
# invariant here -- the only parameter that could have decided it never ran --
# so the honest verdict is UNVERIFIABLE (which still fails closed), not the
# factual assertion that the attach target is INDETERMINATE.
_VARIANT_TAILS['target_parameter_always_raises'] = r"""

def build_judge_prompt(content, candidates, footer_note=None, attach_target_id=None):
    if attach_target_id is not None:
        raise RuntimeError('fixture: the target parameter cannot be rendered')
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    if footer_note is not None:
        lines.append('NOTE: ' + str(footer_note))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""

# THIS CODEBASE'S OPTION (b), END TO END — the only variant here that carries
# BOTH halves of it. `by_id` above is the renderer: it lifts out whichever
# candidate the caller named, which is all item 1 asks for. What no existing
# variant carries is the CALLER — `judge_write`, which reads
# `decision.canonical_id` and hands it over. That gap between "the renderer CAN
# be told" and "something TELLS it" is exactly what item 5 exists to close, so
# the fixture is built by ADDING the missing half to `by_id` rather than by
# restating its rendering.
_VARIANT_TAILS['option_b_end_to_end'] = _VARIANT_TAILS['by_id'] + r"""

async def judge_write(*, memory_service, content, project_id, decision,
                      candidates=()):
    attach_target_id = getattr(decision, 'canonical_id', None)
    build_judge_prompt(content, candidates, attach_target_id=attach_target_id)
    return 'restated'
"""


# A valid option (b) whose module writes to stderr at IMPORT time. Measured on
# the real checkout: importing the ref's tree emits a multi-line
# PydanticDeprecatedSince20 warning from graphiti_core above the probe's own
# first line. Folded into the report (the gate used to run the probe with
# `2>&1`) that is unbounded chatter from a tree the gate does not control,
# competing for the 2000 characters of escalation detail an operator sees.
_VARIANT_TAILS['by_id_noisy_import'] = _VARIANT_TAILS['by_id'] + r"""

import sys as _sys

for _i in range(1, 21):
    _sys.stderr.write('fixture-import-noise-line-%02d\n' % _i)
"""


# The winner-rescue APPEND is a MECHANISM, not the invariant. These two
# variants redefine select_judge_candidates to plain top-n, shadowing the
# preamble's, so the hoisted parent's evidence child never enters the slate.
# Nothing about "which candidate will the attach touch" has changed.
_NO_RESCUE_SELECTOR = r"""

def select_judge_candidates(results, n, *, canonical_id):
    # Plain top-n by cosine: a later refactor that reaches the hoisted parent
    # some other way, so no winner-rescue APPEND happens here.
    scored = [
        (_cosine_of(r), r)
        for r in results or ()
        if _cosine_of(r) is not None
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    limit = n if n > 0 else _DEFAULT_JUDGE_CANDIDATE_COUNT
    return [r for _, r in scored[:limit]]
"""

# A correct option (b) -- an inline id marker -- on a selector that does not
# rescue. The invariant HOLDS, so the gate must open.
_VARIANT_TAILS['no_rescue'] = _NO_RESCUE_SELECTOR + r"""

def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if str(candidate.id) == str(attach_target_id) else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""

# The control for the above: the SAME non-rescuing selector, but the judge
# marks candidates[0] regardless. Tolerating a non-rescued slate must not cost
# the probe its ability to catch that.
_VARIANT_TAILS['no_rescue_positional'] = _NO_RESCUE_SELECTOR + r"""

def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '']
    lines.append('ATTACH TARGET: ' + str(candidates[0].id))
    lines.append('')
    lines.append('EXISTING CANDIDATES:')
    for candidate in candidates:
        lines.extend(_render_candidate(candidate))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""


# A judge whose code calls sys.exit() -- realistically a lazily-imported
# dependency's import guard, or an argparse-style bail. SystemExit is a
# BaseException and NOT an Exception, so it escapes _build_slate's
# `except Exception`, escapes _probe, escapes main()'s last-resort arm, and
# terminates the process with ITS OWN code. `raise SystemExit(0)` therefore
# exits 0 having printed NOTHING at all, and any caller trusting rc==0 alone
# reads that as PASS. Total fail-open on a gate whose EXIT-CODE CONTRACT says
# an invariant that could not be verified is not a satisfied one.
_VARIANT_TAILS['exits_during_select'] = r"""


def select_judge_candidates(results, n, *, canonical_id):
    raise SystemExit(0)


def build_judge_prompt(content, candidates, attach_target_id=None):
    return 'unreachable'


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""

# A CORRECT option (b) whose selector rescues the hoisted parent's evidence
# child by HOISTING IT TO THE FRONT rather than appending it. The append is a
# MECHANISM -- TestRescueAppendIsAMechanism already says so in as many words --
# but _build_slate took ids.index(_CHILD_ID) unconditionally, so the target
# became slate[0], _probe's `other is target` guard fired, and a valid fix was
# failed UNVERIFIABLE for a reason having nothing to do with the invariant.
# That is the mechanism-pin false FAIL task 4810 exists to remove, one level
# down from where it was removed.
_VARIANT_TAILS['front_hoisting_rescue'] = r"""


def select_judge_candidates(results, n, *, canonical_id):
    ordered = [r for r in (results or ()) if _cosine_of(r) is not None]
    ordered.sort(key=_cosine_of, reverse=True)
    if not ordered:
        return []
    if n <= 0:
        n = _DEFAULT_JUDGE_CANDIDATE_COUNT
    selected = ordered[:n]
    if canonical_id is not None and all(r.id != canonical_id for r in selected):
        winner = next(
            (
                r
                for r in ordered
                if (r.metadata or {}).get(PARENT_ID_KEY) == canonical_id
            ),
            None,
        )
        if winner is not None and winner not in selected:
            # PREPEND, where main appends. Same rescue, other end.
            selected = [winner, *selected[: max(n - 1, 0)]]
    return selected


def build_judge_prompt(content, candidates, attach_target_id=None):
    lines = ['NEW ENTRY:', str(content), '', 'EXISTING CANDIDATES:']
    for candidate in candidates:
        mark = '  <-- ATTACH TARGET' if candidate.id == attach_target_id else ''
        lines.append('- id: ' + str(candidate.id) + mark)
        lines.append('  text: ' + str(candidate.content))
    return '\n'.join(lines)


def parse_judge_verdict(raw):
    return _parse_bare_str(raw)
"""


def _write_fake_judge(src_root: Path, *, variant: str) -> Path:
    """Lay down a standalone judge module at *src_root* and return *src_root*.

    *src_root* is what ``--src-root`` takes: the directory that CONTAINS the
    ``fused_memory`` package (i.e. the analogue of ``fused-memory/src``).

    ``variant='missing'`` writes no module at all — the fail-closed case where
    the ref carries nothing importable.
    """
    src_root.mkdir(parents=True, exist_ok=True)
    if variant == 'missing':
        return src_root
    server = src_root / 'fused_memory' / 'server'
    server.mkdir(parents=True, exist_ok=True)
    (src_root / 'fused_memory' / '__init__.py').write_text('')
    (server / '__init__.py').write_text('')
    (server / 'write_triage_judge.py').write_text(
        _JUDGE_PREAMBLE + _VARIANT_TAILS[variant],
    )
    return src_root


def _load_judge_fixture(tmp_path: Path, variant: str) -> ModuleType:
    """The judge stand-in *variant*, laid down and IMPORTED as a module."""
    src_root = _write_fake_judge(tmp_path / variant, variant=variant)
    path = src_root / 'fused_memory' / 'server' / 'write_triage_judge.py'
    spec = importlib.util.spec_from_file_location(f'judge_fixture_{variant}', path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_probe(src_root: Path, *, env: dict[str, str] | None = None):
    """Drive the probe directly under this interpreter."""
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, str(_PROBE), '--src-root', str(src_root)],
        capture_output=True,
        text=True,
        timeout=120,
        env=full_env,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAttachTargetProbe:
    """The probe decides the attach-target invariant by EXECUTING the judge
    module it is pointed at, never by inspecting its source text."""

    def test_gate_script_exists_and_is_executable(self):
        # DeterministicRunner's _default_run_script executes the predicate
        # directly, not via `bash`, so the +x bit and the shebang are
        # load-bearing.
        assert _GATE_SCRIPT.exists(), f'gate script missing at {_GATE_SCRIPT}'
        assert os.access(_GATE_SCRIPT, os.X_OK), f'gate script not executable: {_GATE_SCRIPT}'

    def test_probe_exists_and_is_executable(self):
        assert _PROBE.exists(), f'probe missing at {_PROBE}'
        assert os.access(_PROBE, os.X_OK), f'probe not executable: {_PROBE}'

    def test_flat_judge_fails_with_indeterminate_target(self, tmp_path):
        """main's shape: no attach-target parameter and a bare-str verdict."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='flat')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe passed on main\'s shape:\n{proc.stdout}\n{proc.stderr}'
        assert _INDETERMINATE in proc.stdout, proc.stdout

    def test_missing_module_fails_closed(self, tmp_path):
        """Nothing importable at --src-root is UNVERIFIABLE, so it FAILS."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='missing')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe passed on an empty tree:\n{proc.stdout}'
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_raising_module_fails_closed(self, tmp_path):
        """A judge module that raises when rendered is UNVERIFIABLE, not OK."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='raises')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe passed on a raising module:\n{proc.stdout}'
        assert _UNVERIFIABLE in proc.stdout, proc.stdout


class TestSwapAndRescuePath:
    """The two properties that stop item 1 being satisfiable by prose, or by
    the measured ``candidates[0]`` bug.

    SWAP TEST — render the SAME slate twice against two different attach
    targets and require the two renderings to DIFFER. A sentence added to the
    prompt renders identically whichever candidate is the target, so a
    prose-only change cannot pass by construction. Nothing here matches
    heading text, so any rewording survives.

    RESCUE PATH — the fixture's ``select_judge_candidates`` appends a rescued
    hoisted-parent winner LAST (mirroring main). An implementation that labels
    ``candidates[0]`` therefore names the WRONG candidate on this slate, which
    is the same harm item 1 exists to prevent, merely relocated.
    """

    def test_marking_candidates_zero_fails_and_names_the_rescue_path(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='positional_target')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe blessed candidates[0]:\n{proc.stdout}'
        assert _MARKS_FIRST in proc.stdout, proc.stdout
        # The operator has to be told WHY slate[0] is not the attach target.
        assert _RESCUE_PATH in proc.stdout, proc.stdout

    def test_prose_only_change_fails_the_swap_test(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='ignores_target')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe passed a prose-only change:\n{proc.stdout}'
        assert _BYTE_IDENTICAL in proc.stdout, proc.stdout

    def test_marking_by_id_passes(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='by_id')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe failed a real fix:\n{proc.stdout}\n{proc.stderr}'
        assert _SWAP_HELD in proc.stdout, proc.stdout

    def test_rewording_the_headings_still_passes(self, tmp_path):
        """No prompt wording is pinned — only id-level behaviour."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='by_id_reworded')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe pinned prompt wording:\n{proc.stdout}\n{proc.stderr}'
        assert _SWAP_HELD in proc.stdout, proc.stdout


class TestEchoedArgumentIsNotATarget:
    """A parameter whose value is merely INTERPOLATED into the prompt is not an
    attach target, however well it satisfies the swap test.

    Reviewer-reported false pass (esc-4810-6), symmetric to the
    ``echoes_payload`` control in the option-(a) half: feed a candidate id into
    ANY free-text parameter that reaches the rendering and both swap conditions
    hold — a differing line mentions a candidate id, and each id's footprint
    gains or loses that line — while nothing in the module binds a verdict to a
    candidate. Exit 0 there would authorise the production ``write_triage``
    flip the whole gate exists to hold shut.

    The discriminator is a NONCE CONTROL: render against an id that is in no
    candidate's slate. A genuine marker matches it against the slate, marks
    nothing, and renders exactly as it would for any other unknown id; an
    echoing parameter emits the nonce verbatim. Because a target named in a
    HEADER echoes its argument too, an echo is forgiven only when the parameter
    is NAMED for what it designates — and the report says so out loud.
    """

    def test_echoed_free_text_parameter_does_not_satisfy_option_b(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='echoed_free_text')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe blessed an echoed free-text parameter:\n{proc.stdout}'
        assert _INDETERMINATE in proc.stdout, proc.stdout
        assert _ECHOED in proc.stdout, proc.stdout

    def test_search_reaches_the_real_target_past_the_echoing_parameter(self, tmp_path):
        src_root = _write_fake_judge(
            tmp_path / 'src', variant='echoed_free_text_plus_real_target',
        )
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe failed a real fix:\n{proc.stdout}\n{proc.stderr}'
        assert _SWAP_HELD in proc.stdout, proc.stdout
        assert "'attach_target_id'" in proc.stdout, proc.stdout

    def test_target_named_header_still_passes_but_is_flagged(self, tmp_path):
        """Echoing is forgiven for a target-NAMED parameter, and reported."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='target_named_header')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe failed a header-marking fix:\n{proc.stdout}\n{proc.stderr}'
        assert _SWAP_HELD in proc.stdout, proc.stdout
        assert _ECHO_FORGIVEN in proc.stdout, proc.stdout
        # ... on a channel a machine can read. Prose alone reaches nobody: the
        # gate exits 0 on a PASS and its stdout is forwarded nowhere.
        assert _PENDING in proc.stdout, proc.stdout

    def test_a_behavioural_pass_is_not_flagged_pending(self, tmp_path):
        """The control. A marker on every PASS would be no signal at all."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='by_id')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert _PENDING not in proc.stdout, proc.stdout


class TestPayloadCarryingBinderIsNotAnEcho:
    """The echo control must not disqualify a parser that BOTH reads the
    candidate field and carries the payload it read it from.

    Reported as a review-cycle-4 suggestion. The control submits a decoy id
    under a field no contract reads and asks whether it comes back out; a
    parser carrying the payload for diagnostics answers yes even though it
    also, separately, binds the verdict to the candidate. Failing it is a
    false FAIL of the same class task 4810 exists to remove.
    """

    def test_binder_that_also_carries_the_payload_passes(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='option_a_with_payload')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            'a genuine option (a) was failed for carrying its own payload:\n'
            f'{proc.stdout}\n{proc.stderr}'
        )
        assert _OPTION_A_HELD in proc.stdout, proc.stdout

    def test_pure_echo_is_still_caught(self, tmp_path):
        """The CONTROL for the above: the discriminator must keep its teeth.

        echoes_payload discards the candidate entirely and surfaces the id
        only by reproducing the input -- exactly ONCE, where the binder above
        surfaces it twice.
        """
        src_root = _write_fake_judge(tmp_path / 'src', variant='echoes_payload')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'a pure echo passed:\n{proc.stdout}'
        assert _OPTION_A_HELD not in proc.stdout, proc.stdout


class TestRescueAppendIsAMechanism:
    """The probe must not pin HOW the attach target comes to sit somewhere
    other than slate[0] — only THAT it can, and that the judge tracks it.

    Reported as a review-cycle-4 suggestion: requiring the winner-rescue
    APPEND is a mechanism pin in the same false-FAIL direction task 4810
    exists to remove. A selector that reaches the hoisted parent another way
    would fail the gate closed forever, re-blocking task 3169 against a
    correct fix for a reason unrelated to the invariant.
    """

    def test_valid_fix_passes_without_the_rescue_append(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='no_rescue')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            'a correct option (b) was failed for its SELECTOR\'s shape:\n'
            f'{proc.stdout}\n{proc.stderr}'
        )
        assert _SWAP_HELD in proc.stdout, proc.stdout

    def test_candidates_zero_still_caught_without_the_rescue_append(self, tmp_path):
        """Tolerating a non-rescued slate must not cost the probe its teeth."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='no_rescue_positional')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, (
            f'a candidates[0]-marking judge passed:\n{proc.stdout}'
        )
        assert _MARKS_FIRST in proc.stdout, proc.stdout

    def test_valid_fix_passes_when_the_rescue_PREPENDS(self, tmp_path):
        """A selector that hoists the winner to the FRONT is still a mechanism.

        _build_slate took ids.index(_CHILD_ID) unconditionally, so a rescue
        that prepends made the attach target slate[0], tripped _probe's
        `other is target` guard, and failed a CORRECT option (b) as
        UNVERIFIABLE. That contradicts this class's own contract in the one
        direction no fixture covered: every existing variant moves the target
        AWAY from index 0, so nothing exercised a selector that reorders
        rather than appends.
        """
        src_root = _write_fake_judge(tmp_path / 'src', variant='front_hoisting_rescue')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            'a correct option (b) was failed because its selector PREPENDED '
            f'the rescued winner:\n{proc.stdout}\n{proc.stderr}'
        )
        assert _SWAP_HELD in proc.stdout, proc.stdout


class TestProbeCannotPassByExiting:
    """The probe must never exit 0 without having asserted the invariant.

    main()'s last-resort arm caught `Exception`, but the probe drives
    arbitrary code out of the ref's own tree, and SystemExit is a
    BaseException — the realistic carrier being a lazily-imported dependency's
    import guard calling sys.exit(). It escaped _build_slate's `except
    Exception`, escaped _probe, escaped main, and terminated the process with
    ITS code.

    Measured before the fix: a judge whose select_judge_candidates raises
    SystemExit(0) made the probe exit 0 having printed ZERO bytes, and the
    gate — which tested `probe_rc -eq 0` alone — printed `PASS item 1` and
    then `RESULT: all preconditions satisfied — the flip may proceed`. A total
    fail-open authorising the production write_triage.enabled flip, on a gate
    whose stated EXIT-CODE CONTRACT is that an invariant which could not be
    verified is not a satisfied one.

    The judge import already caught BaseException for precisely this reason, so
    the convention existed and was simply not applied at the outer arm. Both
    halves are pinned here: the probe must fail closed, AND the gate must not
    take rc==0 on faith from a report that never claimed a PASS.
    """

    def test_system_exit_in_the_judge_fails_closed(self, tmp_path):
        src_root = _write_fake_judge(tmp_path / 'src', variant='exits_during_select')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, (
            'the probe exited 0 on a judge that called sys.exit():\n'
            f'stdout={proc.stdout!r} stderr={proc.stderr!r}'
        )
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_the_gate_refuses_a_silent_exit_zero_probe(self, tmp_path):
        """End to end: a judge that calls sys.exit() must not reach PASS."""
        repo = _make_gate_repo(tmp_path, judge='exits_during_select', eval_src='fixed')
        proc = _run_gate(
            repo / 'scripts' / 'check_write_triage_flip_preconditions.sh',
            ref=_FIXTURE_REF,
            probe_py=sys.executable,
        )
        assert proc.returncode != 0, (
            f'the gate authorised the flip on a mute probe:\n{proc.stdout}'
        )
        assert 'PASS  item 1' not in proc.stdout, proc.stdout
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_the_gate_alone_refuses_a_mute_exit_zero_probe(self, tmp_path):
        """The gate's SECOND lock, exercised without the probe's help.

        Once the probe fails closed, the end-to-end test above no longer
        reaches the shell's rc==0-without-a-PASS-marker arm — the probe exits 1
        first, and that arm becomes untested. So stub the probe out entirely
        with an interpreter that prints nothing and exits 0, which is exactly
        the observable behaviour the SystemExit fail-open produced. The gate
        must refuse it on its own, because the whole point of belt and braces
        is that neither lock depends on the other being right.
        """
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        mute = tmp_path / 'mute-probe-interpreter'
        mute.write_text('#!/bin/sh\nexit 0\n')
        mute.chmod(0o755)
        proc = _run_gate(
            repo / 'scripts' / 'check_write_triage_flip_preconditions.sh',
            ref=_FIXTURE_REF,
            probe_py=str(mute),
        )
        assert proc.returncode != 0, (
            f'the gate trusted rc==0 from a mute probe:\n{proc.stdout}'
        )
        assert 'PASS  item 1' not in proc.stdout, proc.stdout
        assert 'exited 0 without reporting a PASS' in proc.stdout, proc.stdout

    def test_the_gates_pass_marker_matches_the_probes_own_wording(self, tmp_path):
        """The two must not drift apart silently.

        The gate greps the probe's stdout for a literal PASS marker. If the
        probe reworded its PASS line, every real PASS would start being
        reported as 'exited 0 without reporting a PASS' — the gate would fail
        CLOSED forever, re-blocking task 3169 against a correct fix. Pin the
        shared string from both ends.
        """
        marker = None
        for line in _GATE_SCRIPT.read_text().splitlines():
            if line.startswith('PROBE_PASS_MARKER='):
                marker = line.split('=', 1)[1].strip().strip("'\"")
                break
        assert marker, 'the gate no longer defines PROBE_PASS_MARKER'

        src_root = _write_fake_judge(tmp_path / 'src', variant='by_id')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, proc.stdout
        assert marker in proc.stdout, (
            f'the gate greps for {marker!r}, which the probe no longer '
            f'emits on a PASS:\n{proc.stdout}'
        )

    def test_the_gates_pending_marker_matches_the_probes_own_wording(self, tmp_path):
        """The same drift guard for the name-assisted pass channel.

        If the probe reworded it, every name-assisted pass would be reported
        as an ordinary one and the eyeball confirmation it exists to demand
        would be silently dropped — the failure is INVISIBLE, since the gate
        still exits 0 either way.
        """
        marker = None
        for line in _GATE_SCRIPT.read_text().splitlines():
            if line.startswith('PROBE_PENDING_MARKER='):
                marker = line.split('=', 1)[1].strip().strip("'\"")
                break
        assert marker, 'the gate no longer defines PROBE_PENDING_MARKER'

        src_root = _write_fake_judge(tmp_path / 'src', variant='target_named_header')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, proc.stdout
        assert marker in proc.stdout, (
            f'the gate greps for {marker!r}, which the probe no longer emits on a '
            f'name-assisted pass:\n{proc.stdout}'
        )


class TestDiagnosticsAndProvenance:
    """Two properties that do not change any verdict but decide whether the
    verdict can be TRUSTED and ACTED ON: the report has to name the real
    reason, and the module measured has to be the one the ref shipped.

    Both were reported as suggestions on review cycle 4.
    """

    def test_bare_str_gets_its_own_diagnostic(self, tmp_path):
        """main's actual shape must be reported as such, not as 'inconclusive'.

        A bare-str ``parse_judge_verdict`` sets the bare-str flag AND fails
        ``_binds_candidate``, so it also lands in the inconclusive bucket. If
        the inconclusive bucket is consulted first, the specific, actionable
        message ('the verdict names no candidate') is dead code and the single
        most common real-world case gets the least legible diagnostic --
        against a gate whose whole job is to tell an operator what to fix.
        """
        src_root = _write_fake_judge(tmp_path / 'src', variant='flat')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, proc.stdout
        assert _OPTION_A_HELD not in proc.stdout, proc.stdout
        assert _BARE_STR in proc.stdout, (
            'the bare-str case must name itself, not hide behind the generic '
            f'inconclusive bucket:\n{proc.stdout}'
        )

    def test_sibling_directory_extending_the_root_is_not_inside_it(self, tmp_path):
        """``--src-root <r>`` must measure a module UNDER <r>, not one whose
        path merely starts with <r>'s characters.

        A raw string-prefix guard accepts ``<r>-installed/...`` for
        ``--src-root <r>``, so the probe can report on a module the ref never
        shipped -- precisely the substitution the guard exists to catch. Here
        the ref's own tree carries NO judge at all while a path-extending
        sibling carries a passing one, so a prefix-matching guard exits 0 on
        evidence from the wrong tree.
        """
        root = tmp_path / 'src'
        root.mkdir()
        sibling = tmp_path / 'src-installed'
        _write_fake_judge(sibling, variant='by_id')
        proc = _run_probe(root, env={'PYTHONPATH': str(sibling)})
        assert proc.returncode != 0, (
            'the probe measured a module outside the ref it was pointed at:\n'
            f'{proc.stdout}'
        )
        assert _UNVERIFIABLE in proc.stdout, proc.stdout
        assert _OUTSIDE_SRC_ROOT in proc.stdout, proc.stdout


class TestOptionAAcceptance:
    """The gate is MECHANISM-AGNOSTIC: it asserts the invariant, not which fix
    landed.

    Task 4810's root defect is that item 1 hard-required option (a) while its
    only dependency (4762) implements option (b). Pinning option (b) instead
    would reproduce that defect mirrored — task 4798 item 7 still carries
    option (a) as the better long-term design, and an option-(b)-shaped gate
    would fail it and re-block 3169 all over again. So EITHER remedy closes
    the gate, and a later option-(a) landing needs no further gate edit.
    """

    def test_verdict_carrying_its_candidate_passes_with_an_unmarked_prompt(self, tmp_path):
        """Position is irrelevant once the answer names its own candidate."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='option_a')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe failed option (a):\n{proc.stdout}\n{proc.stderr}'
        assert _OPTION_A_HELD in proc.stdout, proc.stdout

    def test_stricter_parser_demanding_a_candidate_id_also_passes(self, tmp_path):
        """A parser that REJECTS a verdict carrying no candidate id — and one
        naming a candidate outside the slate — is a stronger option (a), not a
        failure. Raising on the probe's plainest payload must not be misread."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='option_a_rejects_dangling')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe failed a strict option (a):\n{proc.stdout}\n{proc.stderr}'
        assert _OPTION_A_HELD in proc.stdout, proc.stdout

    def test_the_probes_own_warnings_reach_its_stdout_report(self, tmp_path):
        """A warning on stderr alone reaches nobody, so it must not live there.

        The gate no longer folds the probe's stderr into its report (the ref's
        tree writes unbounded import-time chatter there, competing for the
        2000 characters of escalation detail an operator sees), and it drops it
        entirely on a PASS. This fixture's parser REFUSES the echo control's
        decoy payload, so the control never ran and the resulting PASS rests on
        weaker evidence — exactly the note that must survive, since a PASS
        authorises a production flag flip.
        """
        src_root = _write_fake_judge(
            tmp_path / 'src', variant='option_a_rejects_dangling',
        )
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'echo control not exercised' in proc.stdout, (
            f'the probe kept its warning off the report:\n{proc.stdout}\n{proc.stderr}'
        )

    def test_slate_validating_parser_passes_option_a(self, tmp_path):
        """The gate must not fail the very remedy its own text prescribed.

        The old failure text said "validate it against the slate in
        parse_judge_verdict", which is the signature ``parse_judge_verdict(raw,
        candidates)`` — the slate REQUIRED, not defaulted. Calling it with one
        argument raises ``TypeError`` before the parser runs, so every probe
        payload was rejected, option (a) reported 'accepted no probe payload',
        and control fell through to an option (b) this (correctly untouched)
        flat prompt cannot satisfy. Measured before the fix: exit 1 with
        'the attach target is INDETERMINATE'. A complete option-(a) fix landing
        on main would have left the gate failing closed forever and task 3169
        permanently re-blocked."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='option_a_validating')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            f'probe failed a slate-validating option (a):\n{proc.stdout}\n{proc.stderr}'
        )
        assert _OPTION_A_HELD in proc.stdout, proc.stdout

    def test_optional_slate_parser_passes_option_a(self, tmp_path):
        """A backwards-compatible option (a) must not be judged on its fallback.

        The likeliest real fix keeps every existing caller working: the slate
        is an OPTIONAL parameter, so ``parse(raw)`` still returns main's bare
        str and ``parse(raw, <slate>)`` returns the validated pair. Because
        ``_parse_callers`` orders the least-assuming ``parse(raw)`` first and
        the driver used to return on the FIRST convention that reached the
        parser, the probe rendered its verdict on the no-slate fallback,
        printed 'parse_judge_verdict returns a bare str', and exited 1 —
        re-blocking task 3169 against a complete and correct option-(a) fix.
        A negative verdict must not short-circuit the remaining conventions."""
        src_root = _write_fake_judge(
            tmp_path / 'src', variant='option_a_optional_slate',
        )
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            f'probe failed an optional-slate option (a):\n{proc.stdout}\n{proc.stderr}'
        )
        assert _OPTION_A_HELD in proc.stdout, proc.stdout

    def test_unrelated_canonical_header_does_not_satisfy_option_b(self, tmp_path):
        """A target-ISH name is not a target. ``canonical_id`` interpolated into
        a header is an ordinary prompt-legibility change: it binds no verdict to
        any candidate, and ``parse_judge_verdict`` still returns a bare str.
        Reviewer-reported false PASS — ``canonical`` was in the forgiven-name
        set, so the echo control waved it through and the probe exited 0,
        authorising the production ``write_triage.enabled`` flip on a change
        that establishes nothing."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='unrelated_canonical_header')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, (
            f'an unrelated canonical header passed the gate:\n{proc.stdout}'
        )
        assert _INDETERMINATE in proc.stdout, proc.stdout

    def test_idless_non_scalar_return_does_not_satisfy_option_a(self, tmp_path):
        """A non-scalar return is a SHAPE that COULD carry a candidate id, never
        evidence that it does. Reviewer-reported false pass: a parser returning
        a plain ``{'outcome': ...}`` dict — no candidate anywhere in the
        contract — made the probe report option (a) satisfied and exit 0, in a
        gate whose exit 0 authorises a production write_triage.enabled flip."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='idless_non_scalar')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'id-less dict passed option (a):\n{proc.stdout}'
        assert _OPTION_A_HELD not in proc.stdout, proc.stdout
        assert _INDETERMINATE in proc.stdout, proc.stdout

    def test_idless_pair_does_not_satisfy_option_a(self, tmp_path):
        """The arity of an (outcome, candidate_id) pair without the id."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='idless_pair')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'(outcome, None) passed option (a):\n{proc.stdout}'
        assert _OPTION_A_HELD not in proc.stdout, proc.stdout

    def test_inline_marker_is_a_valid_option_b(self, tmp_path):
        """Marking the target inline on its own line is a correct option (b).

        The invariant is that the rendering DEPENDS on which candidate is
        named — not that the named candidate is RELOCATED. Rejecting the inline
        shape would assert a mechanism, the very defect task 4810 removes, and
        would re-block task 3169 against a valid fix."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='inline_marker')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, f'probe rejected inline option (b):\n{proc.stdout}\n{proc.stderr}'

    def test_difference_unrelated_to_the_candidates_still_fails(self, tmp_path):
        """Byte-inequality alone is not attribution. A prompt that inserts an
        unrelated line each call renders differently AND shifts every
        candidate's line index, yet names no attach target."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='spurious_inserted_lines')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'unrelated variance passed:\n{proc.stdout}'
        assert _INDETERMINATE in proc.stdout, proc.stdout

    def test_echoed_payload_does_not_satisfy_option_a(self, tmp_path):
        """Recoverability from an ECHO of the probe's own input is not a binding.

        Reviewer-reported false pass: a parser that carries the submitted
        payload alongside its outcome — a plainly plausible diagnostics
        refactor that discards the candidate entirely — round-tripped the id
        the probe handed in, so the probe reported option (a) satisfied and
        exited 0. Exit 0 here authorises the production write_triage.enabled
        flip, so this is the same class as the ``{'outcome': ...}`` false pass
        the id-less guard already covers; the fix was incomplete."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='echoes_payload')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'an echoing parser passed option (a):\n{proc.stdout}'
        assert _OPTION_A_HELD not in proc.stdout, proc.stdout
        assert _INDETERMINATE in proc.stdout, proc.stdout

    def test_echoed_raw_request_text_does_not_satisfy_option_a(self, tmp_path):
        """The id being a SUBSTRING of a returned blob is not the id being read."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='echoes_raw_string')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'a raw-text echo passed option (a):\n{proc.stdout}'
        assert _OPTION_A_HELD not in proc.stdout, proc.stdout
        assert _INDETERMINATE in proc.stdout, proc.stdout

    def test_object_identity_target_is_a_valid_option_b(self, tmp_path):
        """Naming the target by OBJECT rather than by id is a correct fix.

        Reviewer-reported false FAIL: the probe chose a spelling on 'did not
        raise', and the id spelling never raises for an identity-style
        implementation, so the object spelling was unreachable for exactly the
        implementations that need it. Failing this would re-block task 3169
        against a valid fix — the very defect task 4810 removes."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='object_identity_target')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            f'probe rejected an object-identity option (b):\n{proc.stdout}\n{proc.stderr}'
        )
        assert _SWAP_HELD in proc.stdout, proc.stdout

    def test_target_parameter_need_not_be_the_third(self, tmp_path):
        """Parameter POSITION is a mechanism; the invariant does not depend on it.

        Reviewer-reported false FAIL: the probe fed the id into whatever sat
        third, so ``(content, candidates, *, verdict_words=None,
        attach_target_id=None)`` never had its target set and was failed with
        a diagnostic that was factually wrong about why."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='target_in_fourth_position')
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            f'probe pinned the target parameter to position 3:\n{proc.stdout}\n{proc.stderr}'
        )
        assert _SWAP_HELD in proc.stdout, proc.stdout

    def test_todays_main_shape_still_fails(self, tmp_path):
        """Regression guard: the option-(a) branch must not accidentally pass
        a bare-str verdict paired with an unmarked prompt, i.e. main today."""
        src_root = _write_fake_judge(tmp_path / 'src', variant='flat')
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'option (a) branch passed main:\n{proc.stdout}'
        assert _INDETERMINATE in proc.stdout, proc.stdout


class TestRequiredInterveningParameters:
    """Reaching the target parameter must not depend on every OTHER parameter
    being optional.

    Reviewer-reported false FAIL (cycle 5). ``_target_parameters``' own
    docstring says the target's POSITION is a mechanism the invariant does not
    depend on, but the call site only delivered that for defaulted or
    keyword-only intervening parameters: it passed the first two arguments and
    the target, and nothing else. A correct option (b) spelled
    ``build_judge_prompt(content, candidates, verdict_words,
    attach_target_id=None)`` therefore raised ``TypeError`` on every attempt,
    fell through to the non-target parameter, and was reported INDETERMINATE.
    """

    def test_required_positional_intervening_parameter_still_passes(self, tmp_path):
        src_root = _write_fake_judge(
            tmp_path / 'src', variant='required_intervening_target',
        )
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            f'probe failed a valid fix whose target sits behind a REQUIRED '
            f'parameter:\n{proc.stdout}\n{proc.stderr}'
        )
        assert _SWAP_HELD in proc.stdout, proc.stdout
        assert "'attach_target_id'" in proc.stdout, proc.stdout

    def test_required_keyword_only_parameter_forces_the_placeholder_ladder(self, tmp_path):
        """The first placeholder is rejected by the fixture, so a one-value
        ladder is not enough."""
        src_root = _write_fake_judge(
            tmp_path / 'src', variant='required_keyword_only_target',
        )
        proc = _run_probe(src_root)
        assert proc.returncode == 0, (
            f'probe failed a valid fix whose required intervening parameter is '
            f'iterated:\n{proc.stdout}\n{proc.stderr}'
        )
        assert _SWAP_HELD in proc.stdout, proc.stdout

    def test_unreachable_target_parameter_is_unverifiable_not_indeterminate(self, tmp_path):
        """Fails closed either way — but says what it actually measured.

        A target-NAMED parameter that never rendered decided nothing. Asserting
        INDETERMINATE there states a fact the run did not establish, and points
        the reader at the wrong remedy.
        """
        src_root = _write_fake_judge(
            tmp_path / 'src', variant='target_parameter_always_raises',
        )
        proc = _run_probe(src_root)
        assert proc.returncode != 0, f'probe passed an unrenderable target:\n{proc.stdout}'
        assert _UNVERIFIABLE in proc.stdout, proc.stdout
        assert _INDETERMINATE not in proc.stdout, proc.stdout
        assert "'attach_target_id'" in proc.stdout, proc.stdout


# ---------------------------------------------------------------------------
# The gate script, end to end against hermetic fixture repos
# ---------------------------------------------------------------------------

# Committed identity so a fixture commit does not depend on a global git
# identity being configured in the test environment (the idiom from
# fused-memory/tests/test_predicate_contradiction.py).
_GIT_ENV_ARGS = [
    '-c',
    'user.email=write-triage-gate-test@example.com',
    '-c',
    'user.name=write-triage-gate-test',
    '-c',
    'commit.gpgsign=false',
]

#: The fixture repo's branch, pinned so the test does not depend on whatever
#: `init.defaultBranch` the host git is configured with.
_FIXTURE_REF = 'fixture-main'

#: The budget the whole gate runs under in production, pinned by
#: fused-memory/tests/server/test_write_triage_flip_gate_invariants.py::FLIP_GATE_DELIVERED_CHECK.
#: A check that OVERRUNS it is ERRORED, and per docs/task-authoring.md §3.3 an
#: ERRORED check is a fail-safe wait with NO streak bump and NO escalation —
#: i.e. a SILENT indefinite hold on the dependent task. So the gate's worst case
#: has to fit this number; the number is not widened to fit the gate.
_DELIVERED_CHECK_TIMEOUT_SECS = 120

#: What the gate SCRIPT itself must come in under. Strictly below the budget
#: above, because that budget also covers the runner spawning and reaping the
#: script: a gate that merely equalled it would ERROR on a busy host.
_GATE_WORST_CASE_CEILING_SECS = 110

#: The ONE knob both probes' `timeout` is built from: its value, and the line
#: the gate spells it on. Pinned rather than merely exercised: two probes
#: bounded independently is exactly how a 120s budget silently becomes a 180s
#: worst case, and nothing in a passing run would show it.
_PROBE_TIMEOUT_SECS = 45
_PROBE_TIMEOUT_KNOB = f'PROBE_TIMEOUT_SECS={_PROBE_TIMEOUT_SECS}'


def _shrink_probe_timeout(gate: Path, secs: int) -> None:
    """Rewrite the gate's one probe-timeout knob, so a test need not wait it out.

    ASSERTED, not assumed: were the knob retuned, the replacement would be a
    silent no-op, and the test would wait out the REAL bound instead.
    """
    gate_src = gate.read_text()
    assert _PROBE_TIMEOUT_KNOB in gate_src, (
        f'the gate no longer spells `{_PROBE_TIMEOUT_KNOB}`'
    )
    gate.write_text(
        gate_src.replace(_PROBE_TIMEOUT_KNOB, f'PROBE_TIMEOUT_SECS={secs}'),
    )


def _hang_module(repo: Path, name: str) -> None:
    """Replace one of the ref's probe subjects with a module that never returns.

    Stands in for any hang inside code the probe EXECUTES — an import that
    blocks, a judge call that never comes back. What the gate must do about it
    is identical either way: kill it at the bound and fail the item closed.
    """
    module = (
        repo / 'fused-memory' / 'src' / 'fused_memory' / 'server' / name
    )
    module.write_text('import time\ntime.sleep(600)\n')


def _commit_all(repo: Path, message: str) -> None:
    """Commit the fixture repo's working tree, so ``git archive`` sees it.

    Every assertion in this file is made against a REF, so an edit that is not
    committed is an edit the gate cannot read.
    """
    subprocess.run(['git', 'add', '-A', '-f'], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ['git', *_GIT_ENV_ARGS, 'commit', '-q', '-m', message],
        cwd=repo, check=True, capture_output=True,
    )

# Item 2 greps for the frozenset being iterated directly; item 4 for the
# self-overwriting markdown sibling. These two fixtures straddle both.
_EVAL_FAILING = '''\
"""Fixture stand-in for fused-memory/scripts/eval_write_triage_judge.py."""
CONFUSION_COLUMNS = list(TRIAGE_OUTCOMES)


def publish(report_path):
    return report_path.with_suffix('.md')
'''

_EVAL_FIXED = '''\
"""Fixture stand-in with both cycle-2 findings fixed."""
EVAL_OUTCOMES = tuple(sorted(TRIAGE_OUTCOMES))
CONFUSION_COLUMNS = EVAL_OUTCOMES


def publish(report_path):
    sibling = report_path.parent / (report_path.stem + '.md')
    assert sibling != report_path
    return sibling
'''

_SCORING_FIXED = '''\
"""Fixture stand-in for fused-memory/scripts/eval_write_triage_scoring.py."""
EVAL_OUTCOMES = tuple(sorted(TRIAGE_OUTCOMES))
'''

_CONFIG_YAML ='write_triage:\n  enabled: false\n  judge_enabled: true\n'


def _make_gate_repo(
    tmp_path: Path,
    *,
    judge: str = 'flat',
    triage: str = 'band_top1',
    shared_src: bool = False,
    eval_src: str | None = None,
    eval_text: str | None = None,
    scoring_text: str | None = _SCORING_FIXED,
    repo_name: str = 'gate-repo',
) -> Path:
    """A throwaway git repo the gate script can be run from.

    The script derives ``REPO`` from ``BASH_SOURCE/..`` with no env override,
    so the gate, both probes and their shared helper are copied into
    ``<repo>/scripts/`` — that is what makes the fixture repo, rather than the
    real checkout, the thing item 1's ``git archive`` reads.

    ``triage`` selects the ``write_triage`` stand-in item 5's probe executes.
    It defaults to ``'band_top1'`` — main's shape, where the attach lands on
    the band's top-1 whatever the judge said — so a repo is unfixed on item 5
    unless a test says otherwise, and no test passes the gate by accident.

    ``shared_src`` lays down a first-party ``shared/src`` tree. The real
    ``write_triage`` imports ``shared.storm_counter``, which no ``fused-memory/src``
    pathspec reaches, so the gate archives it too — best-effort. Most fixture
    repos carry none, which is exactly what exercises the absent path.

    ``eval_text`` and ``eval_src`` are mutually exclusive: pass at most one.
    When ``eval_text`` is given, it is written VERBATIM as the fixture's
    ``eval_write_triage_judge.py`` instead of the ``_EVAL_FIXED``/
    ``_EVAL_FAILING`` constants ``eval_src`` selects between (default
    ``'failing'`` when neither is given, matching the historical default).

    ``scoring_text`` is written VERBATIM as the fixture's
    ``eval_write_triage_scoring.py``, which item 2 also reads; ``None`` leaves
    that file out of the fixture commit.
    """
    assert eval_text is None or eval_src is None, (
        'eval_text and eval_src are mutually exclusive'
    )
    repo = tmp_path / repo_name
    (repo / 'scripts').mkdir(parents=True)
    for script in (_GATE_SCRIPT, _PROBE, _PROBE5, _PROBE_COMMON):
        dest = repo / 'scripts' / script.name
        dest.write_bytes(script.read_bytes())
        dest.chmod(0o755)

    # Both stand-ins go into the SAME tree: item 1 reads write_triage_judge.py
    # and item 5 reads write_triage.py, and the gate extracts that tree once.
    _write_fake_judge(repo / 'fused-memory' / 'src', variant=judge)
    write_fake_triage(repo / 'fused-memory' / 'src', variant=triage)
    if shared_src:
        shared = repo / 'shared' / 'src' / 'shared'
        shared.mkdir(parents=True)
        (shared / '__init__.py').write_text('')
        (shared / 'storm_counter.py').write_text('STORM_COUNTER_FIXTURE = True\n')
    (repo / 'fused-memory' / 'scripts').mkdir(parents=True)
    if eval_text is not None:
        eval_source = eval_text
    else:
        eval_source = _EVAL_FIXED if eval_src == 'fixed' else _EVAL_FAILING
    (repo / 'fused-memory' / 'scripts' / 'eval_write_triage_judge.py').write_text(
        eval_source,
    )
    if scoring_text is not None:
        (repo / 'fused-memory' / 'scripts' / 'eval_write_triage_scoring.py').write_text(
            scoring_text,
        )
    (repo / 'fused-memory' / 'config').mkdir(parents=True)
    (repo / 'fused-memory' / 'config' / 'config.yaml').write_text(_CONFIG_YAML)

    subprocess.run(
        ['git', 'init', '-q', '-b', _FIXTURE_REF],
        cwd=repo, check=True, capture_output=True,
    )
    subprocess.run(['git', 'add', '-A', '-f'], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ['git', *_GIT_ENV_ARGS, 'commit', '-q', '-m', 'fixture'],
        cwd=repo, check=True, capture_output=True,
    )
    return repo


def _run_gate(
    script: Path,
    *,
    ref: str,
    probe_py: str | None = None,
    probe5_py: str | None = None,
    resolve_interpreter: bool = False,
):
    """Execute the gate script DIRECTLY, as DeterministicRunner does.

    ``resolve_interpreter=True`` UNSETS the env seam so the gate's own ladder
    ($REPO/.venv/bin/python3, then `uv run --no-sync --project ...`) decides. Those
    are the branches that run in production; with the seam always set they were
    never executed by any test, so a quoting regression there would ship green
    and surface only as an `exit 127` UNVERIFIABLE on the real gate.
    """
    full_env = dict(os.environ)
    full_env['WRITE_TRIAGE_GATE_REF'] = ref
    if resolve_interpreter:
        assert probe_py is None, 'resolve_interpreter and probe_py are exclusive'
        assert probe5_py is None, 'resolve_interpreter and probe5_py are exclusive'
        full_env.pop('CHECK_WRITE_TRIAGE_ATTACH_TARGET_PY', None)
        full_env.pop('CHECK_WRITE_TRIAGE_ATTACH_CONSUMPTION_PY', None)
    else:
        full_env['CHECK_WRITE_TRIAGE_ATTACH_TARGET_PY'] = probe_py or sys.executable
        # NOT `probe_py`: that seam is item 1's, and the tests that pass one
        # pass a STUB INTERPRETER that ignores its script and prints a canned
        # item-1 report. Pointing item 5 at it would measure item 1's stub
        # under item 5's marker, so item 5 would fail for a reason that has
        # nothing to do with the triage module the repo carries.
        full_env['CHECK_WRITE_TRIAGE_ATTACH_CONSUMPTION_PY'] = probe5_py or sys.executable
    return subprocess.run(
        [str(script)],
        capture_output=True,
        text=True,
        timeout=240,
        env=full_env,
    )


def _install_venv_interpreter(repo: Path) -> Path:
    """Put an executable stub where the gate's ladder looks FIRST.

    Returns the path the stub creates when it runs, so a test can prove the
    ladder resolved it rather than something else having quietly worked.
    """
    binary = repo / '.venv' / 'bin' / 'python3'
    binary.parent.mkdir(parents=True, exist_ok=True)
    marker = repo / 'venv-interpreter-was-used'
    binary.write_text(
        '#!/bin/sh\n'
        f': > {shlex.quote(str(marker))}\n'
        f'exec {shlex.quote(sys.executable)} "$@"\n',
    )
    binary.chmod(0o755)
    return marker


def _assert_no_bare_grep_verdict(stdout: str) -> None:
    """Item 1 must no longer report a source-text grep as its verdict.

    A grep asserts which MECHANISM landed, not whether the invariant holds: it
    fails a correct option-(b) fix and passes prose that changes no behaviour.
    """
    assert 'candidate_id ABSENT' not in stdout, stdout
    assert 'candidate_id present' not in stdout, stdout


class TestFlipPreconditionsScript:
    """The gate script end to end. Item 1 delegates to the probe; items 2 and
    4 keep their existing eval-source patterns, unchanged."""

    def test_flat_judge_fails_item_1(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='flat')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAIL  item 1' in proc.stdout, proc.stdout
        _assert_no_bare_grep_verdict(proc.stdout)

    def test_by_id_judge_with_fixed_eval_passes_everything(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        _assert_no_bare_grep_verdict(proc.stdout)

    def test_marking_candidates_zero_does_not_satisfy_the_gate(self, tmp_path):
        """The gate must not bless candidates[0]-as-attach-target."""
        repo = _make_gate_repo(tmp_path, judge='positional_target', eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAIL  item 1' in proc.stdout, proc.stdout
        assert _RESCUE_PATH in proc.stdout, proc.stdout

    def test_unreadable_ref_fails_closed(self):
        """NEGATIVE CONTROL, mandated by the script's own comment.

        A `$(...)` command substitution runs in a SUBSHELL, so a `fail=1`
        assigned inside one is discarded — the bug caught 2026-08-27, where an
        unreadable ref skipped its whole check block and the gate exited 0 on
        unverifiable input. Run against the REAL checkout, read-only.
        """
        proc = _run_gate(_GATE_SCRIPT, ref='no-such-ref')
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_unresolvable_probe_interpreter_fails_closed(self, tmp_path):
        """A judge that WOULD pass, but no interpreter to prove it with.

        An unverifiable invariant is not a satisfied one — this must never be
        the difference between exit 1 and exit 0.
        """
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name,
            ref=_FIXTURE_REF,
            probe_py=str(tmp_path / 'no-such-python3'),
        )
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_option_a_judge_passes_item_1_through_the_script(self, tmp_path):
        """Mechanism-agnostic END TO END, not just in the probe's own tests.

        Every other PASS-item-1 case here is an option (b). If the shell ever
        grew a step that presumed a marked PROMPT, the probe suite would not
        notice: it never runs the shell.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='option_a',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert _OPTION_A_HELD in proc.stdout, proc.stdout
        _assert_no_bare_grep_verdict(proc.stdout)

    def test_missing_probe_fails_closed(self, tmp_path):
        """A distinct record_fail site: the probe is simply not there.

        It is the one branch that cannot report anything from the probe, so a
        regression that dropped its record_fail would silently PASS item 1 on
        no evidence whatsoever.
        """
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        (repo / 'scripts' / _PROBE.name).unlink()
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, (
            f'the gate passed with no probe on disk:\n{proc.stdout}\n{proc.stderr}'
        )
        assert 'FAIL  item 1' in proc.stdout, proc.stdout
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_probe_timeout_fails_closed(self, tmp_path):
        """exit 124, the branch the bounded `timeout` exists to produce.

        Stands in for the probe hanging: a judge whose import never returns.
        The interpreter test covers exit 127 (cannot run at all); this covers
        ran-but-never-finished, which reaches a different record_fail site.
        """
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        gate = repo / 'scripts' / _GATE_SCRIPT.name
        _shrink_probe_timeout(gate, 2)
        _hang_module(repo, 'write_triage_judge.py')
        _commit_all(repo, 'hang')
        proc = _run_gate(gate, ref=_FIXTURE_REF)
        assert proc.returncode == 1, (
            f'the gate passed on a probe that never finished:\n{proc.stdout}'
        )
        assert 'FAIL  item 1' in proc.stdout, proc.stdout
        assert _UNVERIFIABLE in proc.stdout, proc.stdout

    def test_name_assisted_pass_is_reported_as_needing_confirmation(self, tmp_path):
        """The WARN has to reach the GATE's report, not just the probe's.

        Reviewer-reported hole (cycle 5): a judge whose only extra parameter
        merely interpolates its argument passes as long as the parameter is
        target-NAMED, and on a PASS the gate exits 0, DeterministicRunner files
        no escalation, and the gate's stdout is forwarded nowhere. The
        `_echo_forgiven_note` WARN therefore mitigated nothing — which is
        verbatim the argument `_write_triage_probe_common.py::TARGET_NAME_RE`'s
        comment uses to reject the `canonical` false PASS. Give it a machine-detectable channel instead.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='target_named_header',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert 'NEEDS CONFIRMATION' in proc.stdout, proc.stdout
        # The probe's own WARN survives into the gate's report ...
        assert _ECHO_FORGIVEN in proc.stdout, proc.stdout
        # ... and the demand for an eyeball sits in the TAIL, which is the part
        # that survives the escalation detail's 2000-char truncation.
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert _GATE_PENDING in tail, tail

    def test_a_behavioural_pass_is_not_reported_as_needing_confirmation(self, tmp_path):
        """The control: an ordinary PASS must stay an ordinary PASS."""
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert 'NEEDS CONFIRMATION' not in proc.stdout, proc.stdout

    def test_the_gate_resolves_its_own_venv_interpreter(self, tmp_path):
        """The interpreter ladder, which no test exercised before.

        Every other test here sets CHECK_WRITE_TRIAGE_ATTACH_TARGET_PY, so
        neither `$REPO/.venv/bin/python3` nor the `uv run` fallback ever ran —
        and those are the branches production uses under DeterministicRunner.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        marker = _install_venv_interpreter(repo)
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name,
            ref=_FIXTURE_REF,
            resolve_interpreter=True,
        )
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert marker.exists(), (
            'the gate did not run the interpreter its own ladder resolves first:\n'
            f'{proc.stdout}\n{proc.stderr}'
        )

    def test_the_gate_runs_from_a_path_containing_spaces(self, tmp_path):
        """$REPO is interpolated into a command word list, so it must be quoted.

        The resolved interpreter is deliberately word-split (the seam may carry
        a command LIST such as `uv run --no-sync --project ... python`), which
        used to break silently the moment $REPO contained a space — the
        interpreter path split into pieces and the gate reported UNVERIFIABLE
        on a judge that passes.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
            repo_name='gate repo with spaces',
        )
        marker = _install_venv_interpreter(repo)
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name,
            ref=_FIXTURE_REF,
            resolve_interpreter=True,
        )
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert marker.exists(), f'{proc.stdout}\n{proc.stderr}'

    def test_import_time_stderr_is_dropped_from_a_passing_report(self, tmp_path):
        """The ref's tree may write anything to stderr; a PASS carries none of it.

        Reviewer-reported (cycle 5): the probe was invoked with `2>&1`, so a
        multi-line deprecation warning from a transitive import of the ref's
        own tree was indented into the report — and only the TRAILING 2000
        characters of that report reach an operator's escalation detail.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id_noisy_import',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert 'fixture-import-noise' not in proc.stdout, proc.stdout

    def test_stderr_tail_is_bounded_and_kept_where_it_is_diagnostic(self, tmp_path):
        """On an outcome the gate could not read a verdict from, stderr is all
        there is — but a BOUNDED tail of it, not the whole stream."""
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        noisy = tmp_path / 'noisy-mute-probe'
        noisy.write_text(
            '#!/bin/sh\n'
            'i=1\n'
            'while [ "$i" -le 20 ]; do\n'
            '  printf "probe-stderr-line-%02d\\n" "$i" >&2\n'
            '  i=$((i + 1))\n'
            'done\n'
            'exit 0\n',
        )
        noisy.chmod(0o755)
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF, probe_py=str(noisy),
        )
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'exited 0 without reporting a PASS' in proc.stdout, proc.stdout
        assert 'probe-stderr-line-20' in proc.stdout, proc.stdout
        assert 'probe-stderr-line-01' not in proc.stdout, proc.stdout

    def test_items_2_and_4_still_fail_on_their_patterns(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='failing')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAIL  item 2' in proc.stdout, proc.stdout
        assert 'FAIL  item 4' in proc.stdout, proc.stdout

    def test_items_2_and_4_still_pass_on_the_fixed_patterns(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='flat', eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert 'PASS  item 2' in proc.stdout, proc.stdout
        assert 'PASS  item 4' in proc.stdout, proc.stdout


#: DeterministicRunner._default_run_script folds stderr into stdout and returns
#: ``decode()[-2000:]``, and _run_predicate feeds exactly that into the
#: milestone_check_failed escalation's detail. The all-FAIL report is several
#: times that, and item 1 is emitted FIRST — so item 1's rewritten guidance,
#: the corrected spec an implementer is meant to read, is precisely what gets
#: truncated away from what an operator actually sees.
_ESCALATION_DETAIL_CHARS = 2000


class TestItemFiveThroughTheGate:
    """Item 5 end to end: does the gate act on the consumption probe's verdict?

    Item 1 proves the judge path can BIND a verdict to a determinate candidate.
    Nothing proved anything downstream CONSUMES that binding, so a change that
    only widened the parse contract opened the gate while the attach still
    landed on the band's top-1 — the harm item 1 describes, still live. Item 5
    closes that, and it has to be able to block the flip ON ITS OWN, or a green
    items 1/2/4 would carry a repo where the write still mis-attaches.
    """

    def test_main_shape_fails_item_5(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_FAIL in proc.stdout, proc.stdout
        assert _ITEM5_PASS not in proc.stdout, proc.stdout

    def test_a_consuming_triage_module_passes_item_5(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path, judge='by_id', triage=_TRIAGE_CONSUMES, eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_PASS in proc.stdout, proc.stdout

    def test_item_5_blocks_the_flip_on_its_own(self, tmp_path):
        """Green on 1, 2 and 4 and still exit 1.

        This is the whole point of adding an item rather than widening item 1:
        a repo can satisfy every existing precondition and still be one where
        the verdict is filed against a candidate the judge never reasoned
        about. If item 5 could not fail alone, it would be decoration.
        """
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert 'PASS  item 2' in proc.stdout, proc.stdout
        assert 'PASS  item 4' in proc.stdout, proc.stdout
        assert _ITEM5_FAIL in proc.stdout, proc.stdout

    def test_item_5_reaches_the_operator_through_the_truncation_window(
        self, tmp_path,
    ):
        """The FAILING ITEMS tail is the only part an operator reliably sees.

        DeterministicRunner forwards the trailing 2000 characters, and item 5's
        own verdict and report are emitted first — so the summary line is where
        the item number has to survive.
        """
        repo = _make_gate_repo(tmp_path, judge='flat', eval_src='failing')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        # Vacuous otherwise: a report that fits inside the window proves nothing.
        assert len(proc.stdout) > _ESCALATION_DETAIL_CHARS, len(proc.stdout)
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 1 2 4 5' in tail, tail

    def test_the_result_block_blames_item_5_only_when_it_failed(self, tmp_path):
        """The ownership clause may never contradict the FAILING ITEMS line.

        Measured in both directions on the existing clauses: an ungated clause
        names an item the report declared PASS a few lines above, because the
        whole RESULT arm runs on ANY failure. Item 5's clause is gated on
        `item_failed 5` for the same reason.
        """
        blamed = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        proc = _run_gate(blamed / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_CLAUSE in _normalize_ws(_result_block(proc.stdout)), proc.stdout

        spared = _make_gate_repo(
            tmp_path,
            judge='flat',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
            repo_name='item5-green',
        )
        proc = _run_gate(spared / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_PASS in proc.stdout, proc.stdout
        assert _ITEM5_CLAUSE not in _normalize_ws(_result_block(proc.stdout)), (
            proc.stdout
        )


class TestOneExtractionServesBothProbes:
    """Both probe items read the SAME ref, extracted once.

    ``write_triage.py`` and ``write_triage_judge.py`` are siblings in one tree,
    so a second ``git archive`` of the same pathspec buys nothing and costs
    wall clock the 120s delivered-check budget cannot spare. Hoisting the
    extraction is only safe if the fail-closed branches keep failing BOTH items
    closed, which is what this class holds still.
    """

    def test_both_probe_items_report_against_the_same_ref(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert _ITEM5_FAIL in proc.stdout, proc.stdout

    def test_a_repo_without_shared_src_still_reports_both_items(self, tmp_path):
        """The absent path, and why the second archive must stay non-fatal.

        Every fixture repo here carries no `shared/src`, and so does any repo
        whose layout differs from this one's. If a failed second archive could
        fail an item, adding the pathspec would have invented a new way for the
        gate to report UNVERIFIABLE against a tree that is perfectly readable.
        """
        repo = _make_gate_repo(
            tmp_path, judge='by_id', triage=_TRIAGE_CONSUMES, eval_src='fixed',
        )
        assert not (repo / 'shared').exists()
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert _ITEM5_PASS in proc.stdout, proc.stdout
        assert _UNVERIFIABLE not in proc.stdout, proc.stdout

    def test_a_repo_with_shared_src_reports_both_items_normally(self, tmp_path):
        """The present path, so the flag the gate passes is exercised too.

        A best-effort branch that is only ever measured on its failing side is
        a branch nobody has run.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
            shared_src=True,
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        assert _ITEM5_PASS in proc.stdout, proc.stdout

    def test_an_unreadable_ref_fails_both_probe_items_closed(self, tmp_path):
        """The negative control the script's own comment says to keep.

        A `fail=1` assigned inside a `$(...)` is discarded when the subshell
        exits, and that is how an unreadable ref once skipped a whole check
        block and the gate exited 0 on unverifiable input. One extraction
        shared by two items doubles what a regression there would cost.
        """
        repo = _make_gate_repo(
            tmp_path, judge='by_id', triage=_TRIAGE_CONSUMES, eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref='no-such-ref')
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_FAIL in proc.stdout, proc.stdout
        assert 'FAIL  item 1' in proc.stdout, proc.stdout
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 1 2 4 5' in tail, tail


class TestBothProbesShareOneBudget:
    """Two probes, one 120s delivered-check budget — measured, not asserted.

    The gate's worst case is not the ref being unreadable; it is both probe
    subjects HANGING, because that is the only outcome whose cost is a wall
    clock rather than an exit status. Two probes bounded independently at
    item 1's historical `timeout 90` spend 180s reaching the same verdict a
    120s budget will not wait for — and overrunning does not FAIL the check,
    it ERRORS it, which per docs/task-authoring.md §3.3 is a fail-safe wait
    with no streak bump and no escalation. The dependent then waits silently
    and forever, which is strictly worse than the clean FAIL the gate spent
    all this machinery earning.

    So the bound is measured behaviourally, at a SHRUNK knob so the suite does
    not sleep out 90s. Everything the gate spends beyond the two bounds is
    overhead, and that overhead plus two REAL bounds must fit the budget. A
    probe whose bound did not shrink with the knob adds its whole bound to the
    measured overhead, so the same assertion catches a bound that is not
    derived from the one knob.
    """

    #: Small enough to keep the test quick, and large enough to exceed a
    #: probe's own startup, so each probe is killed by its bound mid-hang.
    _SHRUNK_SECS = 3

    def test_both_probes_hanging_stays_inside_the_delivered_check_budget(
        self, tmp_path,
    ):
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='fixed')
        gate = repo / 'scripts' / _GATE_SCRIPT.name
        _shrink_probe_timeout(gate, self._SHRUNK_SECS)
        _hang_module(repo, 'write_triage_judge.py')
        _hang_module(repo, 'write_triage.py')
        _commit_all(repo, 'both probe subjects hang')

        started = time.monotonic()
        proc = _run_gate(gate, ref=_FIXTURE_REF)
        elapsed = time.monotonic() - started

        # Fail CLOSED, both items, each with its own verdict: a hang is an
        # unverifiable invariant, and an unverifiable invariant is not a
        # satisfied one. Both via `timeout`'s own exit 124, so both bounds
        # really elapsed and `elapsed` below measures them.
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert f'FAIL  item 1  {_UNVERIFIABLE}' in proc.stdout, proc.stdout
        assert f'{_ITEM5_FAIL}  {_UNVERIFIABLE}' in proc.stdout, proc.stdout
        assert proc.stdout.count('(exit 124)') == 2, proc.stdout
        # ... and in time for anyone to read it, at the knob's REAL value.
        overhead = elapsed - 2 * self._SHRUNK_SECS
        worst_case = 2 * _PROBE_TIMEOUT_SECS + overhead
        assert worst_case < _GATE_WORST_CASE_CEILING_SECS, (
            f'both probes hanging at PROBE_TIMEOUT_SECS={self._SHRUNK_SECS} '
            f'took {elapsed:.1f}s, {overhead:.1f}s beyond the two bounds; at '
            f'the real {_PROBE_TIMEOUT_SECS}s that projects to {worst_case:.0f}s '
            f'against a {_DELIVERED_CHECK_TIMEOUT_SECS}s delivered-check budget. '
            'An overrunning check is ERRORED, not failed: the dependent waits '
            'silently and indefinitely instead of being told which item is '
            'unmet. Bound both probes from one knob sized so their sum fits.'
        )


class TestReportSurvivesTruncation:
    """What reaches the operator is the report's TAIL, not its head."""

    def test_all_fail_tail_still_names_every_failing_item(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='flat', eval_src='failing')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        # Vacuous otherwise: a report that fits inside the window proves nothing.
        assert len(proc.stdout) > _ESCALATION_DETAIL_CHARS, len(proc.stdout)
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        # Item NUMBERS, not guidance prose — the summary is deliberately a
        # summary, so this does not become a wording pin.
        assert 'FAILING ITEMS: 1 2 4' in tail, tail

    def test_all_pass_tail_reports_no_failing_items(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: none' in tail, tail


def _result_block(stdout: str) -> str:
    """The RESULT prose only, sliced from ``RESULT:`` to ``FAILING ITEMS:``.

    Assertions against this slice cannot be satisfied or defeated by text
    elsewhere in the ~9 KB report -- the item-2/4 and item-1 guidance blocks
    higher up discuss the same findings in their own words.
    """
    start = stdout.find('RESULT:')
    end = stdout.find('FAILING ITEMS:')
    if start == -1 or end == -1:
        raise AssertionError(
            f"expected both 'RESULT:' and 'FAILING ITEMS:' markers in stdout:\n{stdout}"
        )
    return stdout[start:end]


def _normalize_ws(text: str) -> str:
    """Collapse every run of whitespace -- including the report's own line
    wraps -- to a single space.

    The report wraps prose across several ``note`` calls purely for terminal
    width (e.g. today's unfixed else-arm splits ``"...task 4762's (priority"``
    and ``"high); ..."`` across two lines). A clause marker must not care
    WHERE the report happens to wrap it, only whether the words are there --
    otherwise a marker check can silently stop testing anything the moment a
    wrap point shifts, in either direction.
    """
    return ' '.join(text.split())


# The items-2/4 ownership clause's marker. NOT bare 'task 4762': the item-1
# clause also contains that substring ("option (b) is task 4762"), so it
# would not discriminate between the two clauses. The possessive "'s" alone
# already discriminates (the item-1 clause reads "is task 4762 --", never
# "task 4762's") -- deliberately NOT extended with "(priority high)", which
# is incidental wording (a mutable task-tracker attribute) rather than the
# ownership behaviour under test.
_TRIAGE_CLAUSE = "task 4762's"
#: The item-1 ownership clause's marker.
_ITEM1_CLAUSE = 'Item 1 is closed by EITHER'

# Item 2's defect pattern, with item 4 already FIXED -- isolates a report
# where exactly item 2 fails. Items 2 and 4 are independent greps over the
# same file, so a partial landing (one fixed, one not) is reachable.
_EVAL_ITEM2_ONLY_FAILING = '''\
"""Fixture stand-in: item 2 fails, item 4 fixed."""
CONFUSION_COLUMNS = list(TRIAGE_OUTCOMES)


def publish(report_path):
    sibling = report_path.parent / (report_path.stem + '.md')
    assert sibling != report_path
    return sibling
'''

# The mirror image: item 4 fails, item 2 already fixed.
_EVAL_ITEM4_ONLY_FAILING = '''\
"""Fixture stand-in: item 4 fails, item 2 fixed."""
EVAL_OUTCOMES = tuple(sorted(TRIAGE_OUTCOMES))
CONFUSION_COLUMNS = EVAL_OUTCOMES


def publish(report_path):
    return report_path.with_suffix('.md')
'''


class TestResultBlockBlamesOnlyFailingItems:
    """DEFECT B (fixed here): the RESULT block's ownership prose must never
    name a PASSING item -- reproduced from esc-4810-12, which misread this
    fixture's output as main's. The else-arm (``fail -ne 0``) used to print
    its ownership clauses UNCONDITIONALLY, so the report could say ``PASS
    item 2`` / ``PASS item 4`` and then blame items 2 and 4 a few lines later
    for a failure another item caused. Both clauses are now gated on
    ``item_failed()`` (see ``check_write_triage_flip_preconditions.sh``).
    Items 2 and 4 are independent greps over the same file, so exactly
    one can fail on a partial landing -- the clause names the actually
    -failing SUBSET, not a binary "Items 2 and 4 are ...". The symmetric
    item-1 half of this same defect is tested directly in this class below.
    """

    def test_items_2_and_4_passing_are_not_blamed(self, tmp_path):
        """PRIMARY: the exact fixture the task description names (esc-4810-12)."""
        repo = _make_gate_repo(tmp_path, judge='flat', eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        # Non-vacuity: prove the fixture really has items 2/4 passing and only
        # item 1 failing -- otherwise the clause-absence assertion below would
        # also pass on a report where items 2/4 legitimately failed.
        assert 'PASS  item 2' in proc.stdout, proc.stdout
        assert 'PASS  item 4' in proc.stdout, proc.stdout
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 1' in tail, tail
        block = _normalize_ws(_result_block(proc.stdout))
        assert _TRIAGE_CLAUSE not in block, proc.stdout
        # Mirrors test_item_1_passing_is_not_blamed's positive assertion: a
        # mis-gating of the item-1 clause (e.g. `if item_failed 3`) would drop
        # this guidance silently, and only the all-fail/unreadable-ref guards
        # would catch it -- neither of which isolates item 1 failing alone.
        assert _ITEM1_CLAUSE in block, proc.stdout

    def test_item_2_alone_failing_names_only_item_2(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_text=_EVAL_ITEM2_ONLY_FAILING)
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 2' in tail, tail
        block = _normalize_ws(_result_block(proc.stdout))
        assert _TRIAGE_CLAUSE in block, proc.stdout
        assert 'Item 2 is' in block, proc.stdout
        assert 'Items 2 and 4' not in block, proc.stdout

    def test_item_4_alone_failing_names_only_item_4(self, tmp_path):
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_text=_EVAL_ITEM4_ONLY_FAILING)
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 4' in tail, tail
        block = _normalize_ws(_result_block(proc.stdout))
        assert _TRIAGE_CLAUSE in block, proc.stdout
        assert 'Item 4 is' in block, proc.stdout
        assert 'Items 2 and 4' not in block, proc.stdout

    def test_item_1_passing_is_not_blamed(self, tmp_path):
        """The SYMMETRIC half: item 1 passes, items 2 and 4 fail -- the
        mirror image of ``test_items_2_and_4_passing_are_not_blamed`` above.
        The item-1 clause used to print unconditionally; it is now gated on
        ``item_failed 1``, the mirror image of the items-2/4 gating.
        """
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_src='failing')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        # Non-vacuity: prove item 1 really passed and items 2/4 really failed.
        assert 'PASS  item 1' in proc.stdout, proc.stdout
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 2 4' in tail, tail
        block = _normalize_ws(_result_block(proc.stdout))
        assert _ITEM1_CLAUSE not in block, proc.stdout
        assert _TRIAGE_CLAUSE in block, proc.stdout

    def test_all_items_failing_keeps_both_clauses(self, tmp_path):
        """GUARD: the all-fail run -- the one the gate actually produces
        against today's main -- must keep BOTH ownership clauses. Exists so
        gating either clause on its item's pass/fail state cannot "pass" the
        RED tests here by simply deleting the guidance an operator needs on
        the run that matters most: the one where every item still fails.
        """
        repo = _make_gate_repo(tmp_path, judge='flat', eval_src='failing')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 1 2 4' in tail, tail
        block = _normalize_ws(_result_block(proc.stdout))
        assert _TRIAGE_CLAUSE in block, proc.stdout
        assert _ITEM1_CLAUSE in block, proc.stdout
        assert 'Items 2 and 4 are' in block, proc.stdout

    def test_unreadable_ref_names_every_failing_item(self):
        """GUARD: the multi-word ``record_fail '2 4'`` path.

        ``ref='no-such-ref'`` is the ONLY caller that reaches a multi-word
        ``record_fail`` argument (the unreadable-EVAL branch), so it is the
        one case where ``item_failed()``'s ``case``-glob membership test
        could silently mis-parse ``failed_items``. Reuses the negative
        -control shape of ``test_unreadable_ref_fails_closed``: read-only
        against the REAL checkout. Measured output today: ``FAIL  items 2+4
        UNVERIFIABLE`` with ``FAILING ITEMS: 1 2 4``. Do not "simplify" this
        into a duplicate of the fixture-based tests above -- it is the only
        path that reaches this code shape.
        """
        proc = _run_gate(_GATE_SCRIPT, ref='no-such-ref')
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        tail = proc.stdout[-_ESCALATION_DETAIL_CHARS:]
        assert 'FAILING ITEMS: 1 2 4' in tail, tail
        block = _normalize_ws(_result_block(proc.stdout))
        assert _TRIAGE_CLAUSE in block, proc.stdout
        assert _ITEM1_CLAUSE in block, proc.stdout


def _gate_marker(name: str) -> str:
    """The gate's own literal value for a marker variable.

    Read from the script rather than duplicated here, for the same reason
    ``test_the_gates_pass_marker_matches_the_probes_own_wording`` does it: a
    reworded marker must not quietly make these tests assert nothing.
    """
    prefix = f'{name}='
    for line in _GATE_SCRIPT.read_text().splitlines():
        if line.startswith(prefix):
            return line.split('=', 1)[1].strip().strip("'\"")
    raise AssertionError(f'the gate no longer defines {name}')


# Large enough that a writer feeding `grep -q` through a PIPE is certain to be
# killed by SIGPIPE before it finishes: grep exits at the match, and ~1 MB
# still has to go down the pipe behind it. Measured on this host with the
# pre-fix spelling: 60 spurious failures in 60 iterations (deterministic),
# against 0 in 60 for the here-string. That determinism is the whole point --
# the same bug at the probe's own natural report size flakes at well under 2%
# per call, so a "run it 50 times and hope" test would miss it about half the
# time and then itself become the suite's flake.
_PROBE_FILLER_BYTES = 960_000


def _write_marker_first_probe_stub(path: Path, *, markers: list[str]) -> Path:
    """A stand-in probe: emit the markers FIRST, then a large report, exit 0.

    The ORDER is the mechanism under test. A marker at the end of the report
    lets the writer finish before grep can exit, so it would never expose the
    race no matter how large the report is.
    """
    body = '\n'.join(markers)
    path.write_text(
        '#!/bin/sh\n'
        f"printf '%s\\n' {shlex.quote(body)}\n"
        f"yes 'filler line, report body continues' | head -c {_PROBE_FILLER_BYTES}\n"
        'exit 0\n'
    )
    path.chmod(0o755)
    return path


class TestVerdictReadingIsNotRaceProne:
    """Reading the probe's verdict must not depend on process scheduling.

    Reviewer cycle-6 finding (correctness), measured and reproduced. The two
    item-1 verdict checks used to be ``printf '%s' "$probe_out" | grep -qF``
    under the script's ``set -uo pipefail``. ``grep -q`` exits at the first
    match, so the printf on the left of the pipe can be killed by SIGPIPE and
    exit 141 -- and pipefail then makes the whole pipeline non-zero even though
    the marker is PRESENT. Two opposite harms, both bad:

    * the PASS check flakes -> the gate reports item 1 UNVERIFIABLE and exits 1
      against a judge that demonstrably passes, re-blocking task 3169 on a
      correct fix. That is exactly the false-FAIL class task 4810 exists to
      remove, reintroduced one layer up.
    * the PENDING check flakes -> a name-assisted pass loses its
      PASS-NEEDS-CONFIRMATION detection, the tail confirmation block is never
      emitted, and the eyeball demand is silently dropped on a run that
      authorises a production ``write_triage.enabled`` flip. INVISIBLE: the
      gate still exits 0.

    These tests drive the gate through a stub probe, so they pin the SHELL's
    reading of the verdict and stay indifferent to how the real probe decides
    one.
    """

    def test_a_pass_marker_ahead_of_a_large_report_is_never_lost(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        stub = _write_marker_first_probe_stub(
            tmp_path / 'marker-first-probe',
            markers=[_gate_marker('PROBE_PASS_MARKER') + ' (option (b)).'],
        )
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name,
            ref=_FIXTURE_REF,
            probe_py=str(stub),
        )
        assert proc.returncode == 0, (
            'the gate lost a PASS marker its own report quotes back:\n'
            f'{proc.stdout[:4000]}\n{proc.stderr[:2000]}'
        )
        assert 'PASS  item 1' in proc.stdout, proc.stdout[:4000]
        assert 'exited 0 without reporting a PASS' not in proc.stdout, proc.stdout[:4000]

    def test_a_pending_marker_ahead_of_a_large_report_is_never_lost(self, tmp_path):
        """The silent half: item 1 still PASSES, so only this assertion catches it."""
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        stub = _write_marker_first_probe_stub(
            tmp_path / 'pending-marker-first-probe',
            markers=[
                _gate_marker('PROBE_PASS_MARKER') + ' (option (b)).',
                'WARN  ' + _gate_marker('PROBE_PENDING_MARKER') + ' accepted on a name.',
            ],
        )
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name,
            ref=_FIXTURE_REF,
            probe_py=str(stub),
        )
        assert proc.returncode == 0, f'{proc.stdout[:4000]}\n{proc.stderr[:2000]}'
        assert 'NEEDS CONFIRMATION' in proc.stdout, (
            'a name-assisted pass was reported as an ordinary clean pass, so the '
            'eyeball confirmation was silently dropped:\n' + proc.stdout[:4000]
        )

    def test_repeated_runs_against_a_passing_judge_all_agree(self, tmp_path):
        """The reviewer's own requested shape, kept as a cheap backstop.

        Weaker than the two above -- at the real probe's report size the race
        fires well under 2% of calls, so this would miss a reintroduced pipe
        roughly half the time on its own. It is here because it exercises the
        REAL probe end to end, so it also catches a non-determinism the stub
        cannot reach (one in the probe itself). Build the fixture repo once and
        re-run only the gate.
        """
        repo = _make_gate_repo(
            tmp_path, judge='by_id', triage=_TRIAGE_CONSUMES, eval_src='fixed',
        )
        gate = repo / 'scripts' / _GATE_SCRIPT.name
        verdicts = []
        for _ in range(30):
            proc = _run_gate(gate, ref=_FIXTURE_REF)
            verdicts.append((proc.returncode, 'PASS  item 1' in proc.stdout))
        assert set(verdicts) == {(0, True)}, (
            f'the gate did not agree with itself across 30 identical runs: '
            f'{sorted(set(verdicts))}'
        )


def _defect_first_eval_source(pattern_line: str) -> str:
    """A synthetic ``eval_write_triage_judge.py`` source, defect pattern FIRST.

    Mirrors ``_write_marker_first_probe_stub``'s shape one layer over: put the
    matched pattern FIRST, then ``_PROBE_FILLER_BYTES`` of inert filler, so a
    writer feeding this through ``grep -q PATTERN`` over a PIPE is certain to
    be killed by SIGPIPE before it finishes -- grep exits at the match, and
    ~1 MB still has to go down the pipe behind it. The ORDER is the mechanism
    under test: a pattern at the END would let the writer finish before grep
    can exit, so it would never expose the race no matter how large the
    filler is. The filler line itself contains neither item 2's nor item 4's
    pattern.
    """
    filler_line = 'filler line, module body continues\n'
    repeats = _PROBE_FILLER_BYTES // len(filler_line) + 1
    return pattern_line + '\n' + (filler_line * repeats)


class TestItemsTwoAndFourReadingIsNotRaceProne:
    """DEFECT-A regression lock for items 2 and 4 -- the other half of
    ``TestVerdictReadingIsNotRaceProne``'s defect, over a different stream.

    Item 1's verdict is read from the probe's stdout (``$probe_out``); items 2
    and 4 read the ref's eval source (``$eval_src``) via the identical
    ``printf | grep -q`` shape task 4810 also fixed in this file (commit
    a671556834), over a here-string instead. Nothing pinned that fix until
    now: ``test_items_2_and_4_still_fail_on_their_patterns`` uses a ~150-byte
    fixture, far under the 64 KB pipe buffer, so a re-introduced pipe never
    SIGPIPEs there and that test would stay green regardless. These tests
    reuse the marker-first + large-filler technique above, applied to
    ``$eval_src`` instead of ``$probe_out``, to make a reintroduced pipe
    deterministically wrong rather than a rare flake.

    ``judge='by_id'`` throughout so item 1 passes and a failure is
    unambiguously attributable to the item under test.
    """

    def test_a_defect_pattern_ahead_of_a_large_eval_source_fails_item_2(self, tmp_path):
        eval_text = _defect_first_eval_source('CONFUSION_COLUMNS = list(TRIAGE_OUTCOMES)')
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_text=eval_text)
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert 'FAIL  item 2' in proc.stdout, proc.stdout[:4000]
        assert 'PASS  item 2' not in proc.stdout, proc.stdout[:4000]

    def test_a_defect_pattern_ahead_of_a_large_eval_source_fails_item_4(self, tmp_path):
        eval_text = _defect_first_eval_source(
            "def publish(report_path):\n    return report_path.with_suffix('.md')",
        )
        repo = _make_gate_repo(tmp_path, judge='by_id', eval_text=eval_text)
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert 'FAIL  item 4' in proc.stdout, proc.stdout[:4000]
        assert 'PASS  item 4' not in proc.stdout, proc.stdout[:4000]

    def test_a_defect_pattern_ahead_of_a_large_scoring_source_fails_item_2(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            eval_src='fixed',
            scoring_text=_defect_first_eval_source('EVAL_OUTCOMES = list(TRIAGE_OUTCOMES)'),
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert 'FAIL  item 2' in proc.stdout, proc.stdout[:4000]
        assert 'PASS  item 2' not in proc.stdout, proc.stdout[:4000]


_SCORING_MODULE = 'eval_write_triage_scoring.py'
_CLI_MODULE = 'eval_write_triage_judge.py'
_REAL_EVAL_SCRIPTS = _REPO_ROOT / 'fused-memory' / 'scripts'


def _item2_fail_lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if 'FAIL  item 2' in line]


class TestItemTwoReadsTheScoringModule:
    """Since task 5845, EVAL_OUTCOMES and the confusion/per-class order live in
    eval_write_triage_scoring.py, so an item 2 that reads only the CLI passes
    whatever happens there. Items 1 and 5 pass throughout, so the FAILING
    ITEMS line names only the item under test.
    """

    @pytest.mark.parametrize(
        'scoring_text',
        [
            'EVAL_OUTCOMES = list(TRIAGE_OUTCOMES)\n',
            'confusion = dict.fromkeys(TRIAGE_OUTCOMES, 0)\n',
        ],
    )
    def test_a_defect_in_the_scoring_module_fails_item_2(self, tmp_path, scoring_text):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
            scoring_text=scoring_text,
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert any(_SCORING_MODULE in line for line in _item2_fail_lines(proc.stdout)), (
            proc.stdout
        )
        assert 'PASS  item 2' not in proc.stdout, proc.stdout
        assert 'PASS  item 4' in proc.stdout, proc.stdout
        assert 'FAILING ITEMS: 2' in proc.stdout.splitlines(), proc.stdout

    def test_a_missing_scoring_module_fails_item_2_closed(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
            scoring_text=None,
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert any(
            _UNVERIFIABLE in line and _SCORING_MODULE in line
            for line in _item2_fail_lines(proc.stdout)
        ), proc.stdout
        assert 'PASS  item 4' in proc.stdout, proc.stdout
        assert 'FAILING ITEMS: 2' in proc.stdout.splitlines(), proc.stdout

    def test_a_defect_in_the_cli_is_blamed_on_the_cli(self, tmp_path):
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_text=_EVAL_ITEM2_ONLY_FAILING,
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        fail_lines = _item2_fail_lines(proc.stdout)
        assert any(_CLI_MODULE in line for line in fail_lines), proc.stdout
        assert not any(_SCORING_MODULE in line for line in fail_lines), proc.stdout


class TestItemTwoPolicesTheRealEvalModules:
    """Item 2 run over the checkout's OWN eval CLI and scoring sources.

    The clean run is the control that makes the mutation run non-vacuous; the
    mutation is the reviewer's own, planted where EVAL_OUTCOMES is built today.
    """

    def _gate_repo(self, tmp_path: Path, *, scoring_text: str) -> Path:
        return _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_text=(_REAL_EVAL_SCRIPTS / _CLI_MODULE).read_text(),
            scoring_text=scoring_text,
        )

    def test_the_real_modules_pass_items_2_and_4(self, tmp_path):
        repo = self._gate_repo(
            tmp_path, scoring_text=(_REAL_EVAL_SCRIPTS / _SCORING_MODULE).read_text(),
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert 'PASS  item 2' in proc.stdout, proc.stdout
        assert 'PASS  item 4' in proc.stdout, proc.stdout

    def test_the_reviewers_mutation_of_the_real_scoring_module_fails_item_2(self, tmp_path):
        source = (_REAL_EVAL_SCRIPTS / _SCORING_MODULE).read_text()
        assert source.count('tuple(sorted(TRIAGE_OUTCOMES))') == 1, (
            'EVAL_OUTCOMES is no longer built in eval_write_triage_scoring.py: '
            'repoint SCORING in scripts/check_write_triage_flip_preconditions.sh '
            '(item 2) at its new home, then update this test'
        )
        mutated = source.replace('tuple(sorted(TRIAGE_OUTCOMES))', 'list(TRIAGE_OUTCOMES)')
        repo = self._gate_repo(tmp_path, scoring_text=mutated)
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAILING ITEMS: 2' in proc.stdout.splitlines(), proc.stdout
        assert any(_SCORING_MODULE in line for line in _item2_fail_lines(proc.stdout)), (
            proc.stdout
        )


def _item5_note(stdout: str) -> str:
    """The gate's OWN item-5 verdict block, stopping where the probe's starts.

    The probe's report is indented under that verdict and names its branch
    there too, so an assertion made against the whole of stdout would be
    satisfied by the probe's copy alone and would prove nothing about what the
    GATE said. What an operator reads first is the gate's line.
    """
    lines = stdout.splitlines()
    start = next(
        (
            index
            for index, line in enumerate(lines)
            if _ITEM5_PASS in line or _ITEM5_FAIL in line
        ),
        None,
    )
    assert start is not None, stdout
    block: list[str] = []
    for line in lines[start:]:
        if _PROBE5_REPORT_HEAD in line:
            break
        block.append(line)
    return '\n'.join(block)


class TestItemFiveNamesTheBranchThatSatisfiedIt:
    """Item 5 PASSes on evidence of two different kinds, and must say which.

    A judge-side designation swap is a MEASURED consumption result: the probe
    drove the write twice and watched the attach follow. This codebase's option
    (b) is not — announced target and attach target are one expression
    (`decision.canonical_id`), so consumption holds BY CONSTRUCTION and no swap
    ever ran. Both are sound, and both authorise flipping a production flag —
    but on different evidence, and an operator reading a bare `PASS  item 5`
    cannot tell which they are being handed.

    The same pairing is also the false FAIL this class exists to prevent
    recurring: measured on main before the judge-target branch landed, item 1
    PASSed and item 5 reported a consumption defect the run had never measured,
    re-blocking task 3169 on a correct fix.
    """

    def test_the_real_option_b_passes_item_5_and_names_its_branch(self, tmp_path):
        """triage='band_top1' is the DEFAULT here, and that is the point.

        Option (b) changes nothing in the triage module: `judge_write` already
        holds the decision, so the whole remedy is two lines in the judge. A
        gate that could only see a changed `triage_write` could never see it.
        """
        repo = _make_gate_repo(
            tmp_path, judge=_JUDGE_OPTION_B, eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_PASS in proc.stdout, proc.stdout
        assert _BRANCH_JUDGE_TARGET in _item5_note(proc.stdout), proc.stdout

    def test_a_measured_swap_names_its_own_branch_instead(self, tmp_path):
        """The converse, without which the name above proves nothing.

        A report that said "judge-module attach target" on every PASS would
        carry no information at all.
        """
        repo = _make_gate_repo(
            tmp_path,
            judge='by_id',
            triage=_TRIAGE_CONSUMES,
            eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_PASS in proc.stdout, proc.stdout
        note = _item5_note(proc.stdout)
        assert _BRANCH_SWAP in note, proc.stdout
        assert _BRANCH_JUDGE_TARGET not in note, proc.stdout

    @pytest.mark.parametrize(
        'judge',
        ['by_id', 'positional_target', 'required_keyword_only_target'],
    )
    def test_a_widened_judge_signature_alone_does_not_open_item_5(
        self, tmp_path, judge,
    ):
        """A target parameter the judge never feeds is not consumption.

        These are existing item-1 fixtures that carry an attach-target
        parameter, paired with the default `triage='band_top1'`. None defines
        `judge_write`, so nothing ever hands the renderer an id and the prompt
        it builds is the one it would have built anyway.
        """
        repo = _make_gate_repo(tmp_path, judge=judge, eval_src='fixed')
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert _ITEM5_FAIL in proc.stdout, proc.stdout
        assert _ITEM5_PASS not in proc.stdout, proc.stdout

    def test_no_pre_existing_judge_variant_defines_judge_write(self, tmp_path):
        """Every pairing written before this branch keeps its item-5 verdict.

        Asserted once, here, rather than by re-running every variant through
        the gate: `judge_write` is the ONLY way a judge fixture can satisfy the
        judge-target branch, so its absence is what makes every other pairing
        inert. It also keeps the tests above honest — `test_main_shape_fails_item_5`
        and `test_item_5_blocks_the_flip_on_its_own` both use `by_id`, and if a
        later edit taught it to feed its own target they would silently stop
        testing what they were written to test.

        Read off each fixture as LOADED, not off its source text, so prose that
        merely mentions the name cannot trip it. `option_b_end_to_end` is the
        control showing that a loaded fixture exposes the name at all.
        """
        assert hasattr(_load_judge_fixture(tmp_path, _JUDGE_OPTION_B), 'judge_write')
        carriers = [
            name
            for name in _VARIANT_TAILS
            if name != _JUDGE_OPTION_B
            and hasattr(_load_judge_fixture(tmp_path, name), 'judge_write')
        ]
        assert not carriers, carriers

    def test_the_branch_name_survives_the_truncation_window(self, tmp_path):
        """DeterministicRunner forwards the trailing 2000 characters only.

        Item 5 is the LAST item checked, so a run where it passes and items 2
        and 4 do not is both over the window and the case where the branch name
        has to survive: that escalation is what an operator reads.
        """
        repo = _make_gate_repo(
            tmp_path, judge=_JUDGE_OPTION_B, eval_src='failing',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        # Vacuous otherwise: a report that fits inside the window proves nothing.
        assert len(proc.stdout) > _ESCALATION_DETAIL_CHARS, len(proc.stdout)
        note = _item5_note(proc.stdout)
        assert _BRANCH_JUDGE_TARGET in note, proc.stdout
        assert note in proc.stdout[-_ESCALATION_DETAIL_CHARS:], proc.stdout


#: What a probe that died before it could report leaves behind: a traceback on
#: stderr and nothing on stdout. A missing or broken
#: scripts/_write_triage_probe_common.py, which both probes import, is the
#: realistic carrier.
_CRASH_BEFORE_REPORT = 'crash-before-report: No module named _write_triage_probe_common'


def _write_crash_before_report_stub(path: Path) -> Path:
    """A stand-in probe interpreter that exits 1 having reported nothing."""
    path.write_text(
        '#!/bin/sh\n'
        f"printf '%s\\n' {shlex.quote(_CRASH_BEFORE_REPORT)} >&2\n"
        'exit 1\n',
    )
    path.chmod(0o755)
    return path


class TestARcOneWithoutAVerdictIsUnverifiable:
    """Exit 1 is a NOT-held verdict only when the report carries one.

    Both probes start every not-held and every unverifiable verdict line with
    the gate's PROBE_FAIL_PREFIX. A probe that dies before it can report -- a
    missing or broken shared helper, or a crash of the probe itself -- exits 1
    too, through Python's own traceback, with an EMPTY stdout. Read as a
    verdict, that told the operator the judge path does NOT bind (or the
    candidate is NOT consumed) on a run that measured nothing, and dropped the
    traceback naming the real cause. The rc-1 twin of the rc-0-without-a-PASS
    lock: a report that claims no verdict is not one.
    """

    def _repo(self, tmp_path: Path) -> Path:
        return _make_gate_repo(
            tmp_path, judge='by_id', triage=_TRIAGE_CONSUMES, eval_src='fixed',
        )

    def test_item_1_dying_before_its_report_is_unverifiable(self, tmp_path):
        repo = self._repo(tmp_path)
        stub = _write_crash_before_report_stub(tmp_path / 'crashing-probe')
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF, probe_py=str(stub),
        )
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAIL  item 1  UNVERIFIABLE' in proc.stdout, proc.stdout
        assert 'exited 1 without reporting a verdict' in proc.stdout, proc.stdout
        assert 'does NOT bind' not in proc.stdout, proc.stdout
        assert _CRASH_BEFORE_REPORT in proc.stdout, proc.stdout

    def test_item_5_dying_before_its_report_is_unverifiable(self, tmp_path):
        repo = self._repo(tmp_path)
        stub = _write_crash_before_report_stub(tmp_path / 'crashing-probe5')
        proc = _run_gate(
            repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF, probe5_py=str(stub),
        )
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert f'{_ITEM5_FAIL}  {_UNVERIFIABLE}' in proc.stdout, proc.stdout
        assert 'exited 1 without reporting a verdict' in proc.stdout, proc.stdout
        assert 'NOT consumed by the attach' not in proc.stdout, proc.stdout
        assert _CRASH_BEFORE_REPORT in proc.stdout, proc.stdout
        assert 'PASS  item 1' in proc.stdout, proc.stdout

    def test_a_missing_probe_helper_fails_item_1_unverifiable(self, tmp_path):
        """The real carrier, end to end: the helper is gone from the tree.

        The gate runs the probes from the WORKING TREE, so unlinking the file
        is enough; no commit is needed.
        """
        repo = self._repo(tmp_path)
        (repo / 'scripts' / _PROBE_COMMON.name).unlink()
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAIL  item 1  UNVERIFIABLE' in proc.stdout, proc.stdout
        assert _PROBE_COMMON.stem in proc.stdout, proc.stdout
        assert 'FAIL  item 1  the judge path does NOT bind' not in proc.stdout, proc.stdout

    def test_a_missing_probe_helper_fails_item_5_unverifiable(self, tmp_path):
        """Item 5's twin. Item 1 fails the same way on this repo, so the module
        name is looked for in item 5's own block, not anywhere in stdout."""
        repo = self._repo(tmp_path)
        (repo / 'scripts' / _PROBE_COMMON.name).unlink()
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert f'{_ITEM5_FAIL}  {_UNVERIFIABLE}' in proc.stdout, proc.stdout
        assert _PROBE_COMMON.stem in _item5_note(proc.stdout), proc.stdout
        assert 'FAIL  item 5  the judge-bound candidate is NOT consumed' not in proc.stdout, (
            proc.stdout
        )

    def test_a_real_not_held_verdict_still_reads_as_one(self, tmp_path):
        """The control: the new arm must not swallow a verdict the probe made."""
        repo = _make_gate_repo(
            tmp_path, judge='flat', triage=_TRIAGE_CONSUMES, eval_src='fixed',
        )
        proc = _run_gate(repo / 'scripts' / _GATE_SCRIPT.name, ref=_FIXTURE_REF)
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert 'FAIL  item 1  the judge path does NOT bind' in proc.stdout, proc.stdout
        assert 'exited 1 without reporting a verdict' not in proc.stdout, proc.stdout

    @pytest.mark.parametrize('variant', ['flat', 'missing'], ids=['not-held', 'unverifiable'])
    def test_item_1s_every_exit_1_carries_the_gates_fail_prefix(self, tmp_path, variant):
        """Pinned from both ends, like the PASS marker: a drift here would turn
        every real item-1 verdict into a misdiagnosed UNVERIFIABLE."""
        prefix = _gate_marker('PROBE_FAIL_PREFIX')
        proc = _run_probe(_write_fake_judge(tmp_path / 'src', variant=variant))
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert any(line.startswith(prefix) for line in proc.stdout.splitlines()), (
            f'the gate reads exit 1 as a verdict only under {prefix!r}:\n{proc.stdout}'
        )

    @pytest.mark.parametrize(
        'variant', ['band_top1', 'missing'], ids=['not-held', 'unverifiable'],
    )
    def test_item_5s_every_exit_1_carries_the_gates_fail_prefix(self, tmp_path, variant):
        prefix = _gate_marker('PROBE_FAIL_PREFIX')
        src_root = write_fake_triage(tmp_path / 'src', variant=variant)
        proc = subprocess.run(
            [sys.executable, str(_PROBE5), '--src-root', str(src_root)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 1, f'{proc.stdout}\n{proc.stderr}'
        assert any(line.startswith(prefix) for line in proc.stdout.splitlines()), (
            f'the gate reads exit 1 as a verdict only under {prefix!r}:\n{proc.stdout}'
        )
