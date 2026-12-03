"""Unit tests for the completion-claim gate's non-assertive-mood filter (tasks 6677 and 6824).

A completion marker only makes a claim when the writer ASSERTS it. Quoted
text, modal forms, conditional/interrogative/imperative scopes, present-tense
temporal clauses, attributive participles and reported descriptions ('memory M
describes task N as landed') mention a task's landing without asserting it, and
the reify escalations behind this task
(esc-unverified-claim-5471-*, -7407-3, -8246-5, -6020-2, -5023-2) were each
tagged for exactly that confusion. Refs governed by a contingency, necessity or
simulation head are covered too, as are premise notes whose 'dependency N' is
the marker's true subject.

Only the public :func:`extract_completion_claims` is driven here.
"""

from __future__ import annotations

import pytest

from fused_memory.services.completion_claim_gate import (
    CompletionClaim,
    extract_completion_claims,
)

_KNOWN = frozenset({
    'reify', 'dark_factory', 'solar_challenge', 'solar_challenge_platform', 'scoping_intake',
})

# Verbatim from reify memory 4e6fb418. The quotation spans the '...' clause
# boundary, so the clause holding 'shipped' has no closing quote of its own.
_ESC_5471_4_MEMORY = (
    '- esc-unverified-claim-5471-3: "#5471 owns the shipped Bool-balance ... '
    'examples" while 5471 was pending.'
)

# Verbatim from solar_challenge_platform memory 04a1706d.
_ESC_536_1_MEMORY = (
    'solar_challenge_platform test convention (task 536, on branch task/536 until merged): '
    'give a test SetpointCommand an expiry measured from the clock that judges it, via '
    'tests/control/command_expiry.py::optimiser_expiry(issued_at), which is issued_at + 2 x '
    'DEFAULT_OPTIMISER_INTERVAL_SECONDS (the 3600 s life optimiser/translate.py::to_setpoint '
    "gives), e.g. optimiser_expiry(clock()) for a ControlPlane's clock or "
    'optimiser_expiry(HARNESS_CLOCK_START) for a conformance harness. Never use a far-future '
    'constant such as 2030-01-01: a ControlPlane on the real clock rejects it from that date. '
    'To test I5 eviction without sleeping out the hour, give the plane a SteppableClock and '
    'step it one REFRESH_INTERVAL past the expiry, as the task 536 cases in '
    'tests/control/test_modbus_binding.py and tests/control/test_p3_sim_conformance.py do.'
)

# Verbatim from solar_challenge memory 0d38599e.
_ESC_1053_1_MEMORY = (
    "solar_challenge correction (task 1053 implementer, 2026-11-02): task 894's decision-15 "
    'step split, merged to main at c6a4195, is what deleted load._try_richardsonpy_profile; '
    'task 1053 deletes and renames nothing. On branch task/1053 (holds once merged), '
    "load._simulated_household_kw's Elexon fallback warning reads \"the household model "
    'failed; falling back to Elexon deterministic profile: <type>: <message>", pinned as '
    'literals in two tests in tests/unit/test_load.py and in the forked child of '
    'tests/unit/test_load_reproducibility.py, while docs/prds/rng-hand-off.md C7 '
    'deliberately keeps quoting the old "richardsonpy stochastic generation failed" text as '
    'a historical record.'
)


# Verbatim from solar_challenge memory a51fb7b9 (esc-unverified-claim-1125-1). 'need task
# 1125 landed first' states a precondition; nothing in the record says 1125 landed.
_ESC_1125_1_MEMORY = (
    "Ordering facts for task 1125 (validate config reads a fleet file's finance: block), "
    'checked 2026-10-29 at main 716a8eb. Its required row, bristol-phase1-flex.yaml with '
    "event_hours: .inf exiting 1, needs task 862's EventWindow refusal, so 1125 was "
    "reported blocked on task 862. Task 862's plan adds a tests/unit/test_cli_validate.py "
    "test on a scenario: document whose docstring says a fleet file's finance: block is not "
    'read (esc-862-1), and 1125 must restate it. Task 957 (S6 γ) later rewrites '
    "cli/validate.py's _homes_defined_by onto load_scenarios/parse_scenario, which reads "
    "finance, seg and flex_band for every document form, so 1125's validate.py code is "
    'interim and its rows pin behaviour 957 must keep. Task 866 (S4 ε)\'s C3 rows through '
    'validate config on that fleet file need task 1125 landed first, but 866 does not '
    'depend on 1125.'
)


# The claimed clause of scoping_intake esc-unverified-claim-433-1, verbatim; it is also
# the whole text of scoping-intake task 440. What merged is a mock of the planned edits.
_ESC_433_1_CLAIM = (
    'Measured: `git merge-file` of the prototype against a mock of task 433\'s planned '
    "edits merged cleanly, and so did a merge against a mock of task 422's"
)


# A verbatim excerpt of the claimed clause of scoping_intake esc-unverified-claim-506-1
# (memory dd0410c1). 'task 506's merged tree' here is the tree of branch task/506 with main
# merged into it; task 506 itself had not landed.
_ESC_506_1_CLAIM = (
    'measured on 2026-11-02 the full suite on task 506\'s merged tree took 692 s '
    'for 5778 tests under host load ~100 on 32 cores (604 s for 5737 at 17:20 the same day)'
)


# Verbatim from dark_factory esc-unverified-claim-6670-1: 6671 was folded INTO task 6670, pending when written.
_ESC_6670_1_CLAIM = (
    'The harness/workflow wiring, including on_host_readmitted → HostPool.note_readmitted, '
    'is owned by pending task 6670 (6671 δ2 was merged into it 2026-11-01)'
)


# Verbatim from dark_factory esc-unverified-claim-9007-1: 10625 asked that 9007 be cancelled, pending when written.
_ESC_9007_1_CLAIM = (
    'Task 10625 (info-l0-router, esc-6646-3) asked only that task 9007 be cancelled or folded '
    'into task 9631, which is a task-store disposition with no code left to change'
)


# Verbatim from dark_factory esc-unverified-claim-7364-1 (Mem0 1495021a): 7364 was pending when written.
_ESC_7364_1_CLAIM = (
    'Memory 9ff081c8-1984-478e-95b4-9569284166ca describes task 7364 (OrchestratorConfig '
    'refusing a fused_memory.project_id that differs from the basename id) as landed'
)


# Verbatim from dark_factory Mem0 9bf114af, a precedent correction disputing the description it reports.
_ESC_183_3_PRECEDENT = (
    'Design-rationale memory 89939e89-5159-4b9f-bd93-52bcfaece322 and reconciliation finding '
    'b5505a02-f9c7-425d-8b0b-9024c419662d (run ca07417d) described task 107 as having landed a '
    'tally-checking pytest guard, and that description seeded solar_challenge_platform task '
    "183's action items 2 and 3"
)


# Verbatim from reify Mem0 334cb1c4, the clause after its ';': a true filing claim on #2228.
_REIFY_334CB1C4_CLAUSE = 'the task it described had already been filed as #2228 by another session'


# Verbatim from dark_factory Mem0 059e1429: a true applied_work claim on task 1973.
_DARK_FACTORY_059E1429_CLAUSE = (
    "Escalation/brief prose describing U2 as 'deferred/absent' was stale relative to "
    "task 1973's landed work"
)


def _extract(text: str, default_project_id: str = 'reify') -> list[CompletionClaim]:
    return extract_completion_claims(
        text,
        default_project_id=default_project_id,
        known_project_ids=_KNOWN,
    )


def _triples(
    text: str, default_project_id: str = 'reify',
) -> list[tuple[str, str, str]]:
    return [
        (claim.kind, claim.subject, claim.ref)
        for claim in _extract(text, default_project_id)
    ]


class TestQuotationsAreMentions:

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('the memory said "task 5422 has landed" earlier', id='straight'),
            pytest.param('the memory said “task 5422 has landed” earlier', id='curly'),
            pytest.param(_ESC_5471_4_MEMORY, id='esc-unverified-claim-5471-4'),
            pytest.param(
                'which had asserted reify task 5638 "was re-filed into '
                "dark_factory's task tree as ticket tkt_0RRRC5AASJ9Z630VP4PCN9H376\"",
                id='quoted-filing',
            ),
        ],
    )
    def test_a_quoted_marker_is_not_a_claim(self, text):
        assert _triples(text) == []

    @pytest.mark.parametrize(
        'text',
        [
            'evidence="task 3016 merged 1a925afbf4"',
            'status:"task 3016 merged"',
            pytest.param('status: "task 3016 merged"', id='yaml-spaced'),
            pytest.param('{"status": "task 3016 merged"}', id='json'),
        ],
    )
    def test_a_key_value_literal_is_still_read(self, text):
        assert _triples(text) == [('applied_work', 'task', '3016')]

    def test_an_unpaired_quote_does_not_cross_a_newline(self):
        assert _triples('note "x\ntask 5422 has landed') == [
            ('applied_work', 'task', '5422'),
        ]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(
                'the 12" pipe is fine; task 5422 landed; he said "ok"', id='semicolon',
            ),
            pytest.param(
                'the 12" pipe is fine. Task 5422 landed. He said "ok"', id='sentence-end',
            ),
            pytest.param(
                'the 12" pipe is fine? task 5422 landed! he said "ok"', id='question-mark',
            ),
        ],
    )
    def test_a_stray_quote_does_not_swallow_a_later_clause(self, text):
        assert _triples(text) == [('applied_work', 'task', '5422')]

    def test_terminal_punctuation_inside_a_quotation_keeps_it_a_quotation(self):
        assert _triples('the memory said "task 5422 has landed." earlier') == []

    def test_backticks_do_not_delimit_a_quotation(self):
        assert _triples('task 5422 was left `cancelled`') == [
            ('disposition', 'task', '5422'),
        ]

    def test_an_apostrophe_does_not_open_a_quotation(self):
        assert _triples("task 5422's fix has been applied") == [
            ('applied_work', 'task', '5422'),
        ]


class TestModalFormsAreNotClaims:

    @pytest.mark.parametrize(
        'text',
        [
            'task 5422 must have landed by now',
            'task 5422 should have landed yesterday',
            'task 5422 would have been merged without the conflict',
            'task 5422 could have shipped earlier',
            'task 5422 may have been applied twice',
            'task 5422 must be merged first',
            'task 5422 will have landed by Friday',
            "task 5422 won't have shipped",
            'task 5422 can be closed as duplicate',
            pytest.param("task 5422 can't be merged yet", id='cant'),
            pytest.param('task 5422 can’t have landed', id='cant-curly'),
            pytest.param('task 5422 won’t be merged', id='wont-curly'),
            pytest.param('task 5422 shouldn’t be filed as tkt_0RRRC5AASJ9Z630VP4PCN9H376',
                         id='shouldnt-curly-filing'),
            pytest.param("task 5422 must've landed by now", id='must-ve'),
            pytest.param('task 5422 would’ve been merged', id='would-ve-curly'),
            pytest.param('task 5422 must have been fully merged', id='adverb-fully'),
            pytest.param('task 5422 should have been successfully merged',
                         id='adverb-successfully'),
            pytest.param('task 5422 is supposed to be fully merged', id='intention-adverb'),
        ],
    )
    def test_a_modal_governed_marker_is_not_a_claim(self, text):
        assert _triples(text) == []

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(
                'task 5422 has landed and will be reviewed', id='modal-after-barrier',
            ),
            pytest.param(
                'task 5422 landed; it would have been faster otherwise',
                id='modal-in-next-clause',
            ),
        ],
    )
    def test_a_modal_elsewhere_leaves_the_claim(self, text):
        assert _triples(text) == [('applied_work', 'task', '5422')]

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(_ESC_9007_1_CLAIM, 'dark_factory', id='esc-unverified-claim-9007-1'),
            pytest.param('requested that task 5422 be merged', 'reify', id='requested-merged'),
            pytest.param(
                'proposed that task 5422 be closed as duplicate', 'reify', id='proposed-closed-as',
            ),
            pytest.param('let task 5422 be merged first', 'reify', id='let-complement'),
            pytest.param(
                'asked that it be filed as tkt_0RRRC5AASJ9Z630VP4PCN9H376', 'reify',
                id='asked-filed-as-ticket',
            ),
            pytest.param(
                'PREREQUISITES: task 208 and task 762 must both be merged to main first.',
                'solar_challenge_platform', id='solar-must-both-be-merged',
            ),
        ],
    )
    def test_a_marker_after_a_bare_be_is_not_a_claim(self, text, project):
        assert _triples(text, project) == []

    @pytest.mark.parametrize(
        ('text', 'claim'),
        [
            pytest.param(
                'asked that task 5422 be cancelled; task 5423 was cancelled',
                ('disposition', 'task', '5423'),
                id='indicative-clause-still-claims',
            ),
            pytest.param(
                'task 5422 has been cancelled', ('disposition', 'task', '5422'),
                id='been-is-not-be',
            ),
            pytest.param(
                "task 5422's BE landed", ('applied_work', 'task', '5422'),
                id='upper-case-BE-is-an-acronym',
            ),
            pytest.param(
                'task 5422 BE merged into main', ('applied_work', 'task', '5422'),
                id='upper-case-BE-before-the-marker',
            ),
        ],
    )
    def test_a_bare_be_elsewhere_leaves_the_claim(self, text, claim):
        assert _triples(text) == [claim]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param("it'll be when task 5422 has landed", id='contracted-will-when'),
            pytest.param(
                "the next step'll be after task 5422 has merged", id='contracted-will-after',
            ),
            pytest.param(
                "the question'll be whether task 5422 has landed", id='contracted-will-whether',
            ),
            pytest.param("that'd be once #5422 has shipped", id='contracted-would-once'),
            pytest.param("it'd be when task 5422 has landed", id='contracted-would-when'),
            pytest.param('let it be if task 5422 has landed', id='let-if'),
            pytest.param('let the rollout be after task 5422 has landed', id='let-after'),
            pytest.param('the right moment would be once task 5422 has landed', id='modal-once'),
            pytest.param('the plan was to be after task 5422 has landed', id='to-be-after'),
            pytest.param(
                "it'll be as soon as task 5422 has landed", id='multi-word-as-soon-as',
            ),
            pytest.param("it'll be in case task 5422 has landed", id='multi-word-in-case'),
        ],
    )
    def test_a_mood_cue_after_be_keeps_its_scope(self, text):
        assert _triples(text) == []

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param("it'd be after task 5422 landed", id='would-after-simple-past'),
            pytest.param("it'll be once task 5422 landed", id='will-once-simple-past'),
        ],
    )
    def test_a_past_tense_cue_scope_after_be_still_claims(self, text):
        assert _triples(text) == [('applied_work', 'task', '5422')]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('if we let it be and task 5423 was merged', id='let-be-and'),
            pytest.param('whether the plan be and task 5423 was merged', id='subjunctive-be-and'),
            pytest.param('if it be while task 5423 has merged', id='subjunctive-be-while'),
            pytest.param('if it be rather than task 5423 merged', id='be-rather-than'),
            pytest.param('if it be - task 5423 was merged', id='be-spaced-dash'),
            pytest.param('if it should be and task 5423 was merged', id='modal-be-and'),
        ],
    )
    def test_a_barrier_after_be_still_ends_the_scope(self, text):
        assert _triples(text) == [('applied_work', 'task', '5423')]


class TestNonAssertiveScopes:

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(
                "check #8246's status for whether it has landed)",
                id='esc-unverified-claim-8246-5',
            ),
            pytest.param(
                "Merge-stall triage (check #8246's status for whether it has landed on main)",
                id='imperative-after-paren',
            ),
            pytest.param(
                'if #6020 has landed, ROUTE THROUGH IT rather than re-implementing '
                'the Applied case',
                id='esc-unverified-claim-6020-2',
            ),
            pytest.param(
                "the task text says to add an event only 'if #5455 has landed'",
                id='if-inside-single-quotes',
            ),
            pytest.param('unless task 5422 is merged first', id='unless'),
            pytest.param('in case task 5422 has shipped', id='in-case'),
            pytest.param('verify task 5422 was merged', id='imperative-verify'),
            pytest.param('Next: confirm #5422 has shipped', id='imperative-after-colon'),
            pytest.param('- check that task 5422 landed', id='imperative-bullet'),
        ],
    )
    def test_a_non_veridical_or_imperative_scope_is_not_a_claim(self, text):
        assert _triples(text) == []

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(
                'Doing it BEFORE #7407 stamps the PRD SHIPPED is the correct order',
                id='esc-unverified-claim-7407-3',
            ),
            pytest.param(
                'Task 1371 can be unblocked once Task 1374 is cancelled', id='once',
            ),
            pytest.param(
                'should NOT be marked superseded until task 791 is merged', id='until',
            ),
            pytest.param(
                'a #5023 cite would rot silently the day #5023 is cancelled',
                id='esc-unverified-claim-5023-2',
            ),
            pytest.param('when task 5422 has landed, re-run the sweep', id='when'),
            pytest.param(
                'On branch task/1053 (holds once it is merged), the warning reads X.',
                id='once-it-is-merged',
            ),
            pytest.param(
                'On branch task/1053 (holds once it has merged), the warning reads X.',
                id='once-it-has-merged',
            ),
            pytest.param(
                'Test convention (task 536, on branch task/536 until it is merged): '
                'use optimiser_expiry.',
                id='until-it-is-merged',
            ),
        ],
    )
    def test_a_present_tense_temporal_scope_is_not_a_claim(self, text):
        assert _triples(text) == []

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(
                'Test convention (task 536, on branch task/536 until merged): '
                'use optimiser_expiry.',
                'solar_challenge_platform',
                id='esc-unverified-claim-536-1',
            ),
            pytest.param(
                _ESC_536_1_MEMORY, 'solar_challenge_platform',
                id='esc-unverified-claim-536-1-record',
            ),
            pytest.param(
                'On branch task/1053 (holds once merged), the warning reads X.',
                'solar_challenge',
                id='esc-unverified-claim-1053-1',
            ),
            pytest.param(
                'On branch task/1053 (true when merged), the warning reads X.',
                'solar_challenge',
                id='when-merged',
            ),
            pytest.param(
                'On branch task/1053 (true until merged), the warning reads X.',
                'solar_challenge',
                id='until-merged',
            ),
            pytest.param(
                'Task 758 adds tests/_schema_state.py::index_shapes for this '
                '(holds once merged)',
                'solar_challenge_platform',
                id='esc-unverified-claim-758-2',
            ),
            pytest.param(
                'Coordination for task 728 (telemetry_hh compression), from task '
                "1378's plan, branch task/1378 (holds once merged)",
                'solar_challenge_platform',
                id='esc-unverified-claim-1378-2',
            ),
            pytest.param('task 5422 stays on its branch till merged', 'reify', id='till'),
            pytest.param(
                'task 5422 stays on its branch as soon as merged', 'reify', id='as-soon-as',
            ),
            pytest.param('task 5422 is rebased before merged', 'reify', id='before'),
            pytest.param('task 5422 reopens the day merged', 'reify', id='the-day'),
            pytest.param(
                'the guard on branch task/5422 applies whenever landed', 'reify',
                id='whenever',
            ),
            pytest.param(
                'the guard on branch task/5422 holds after merged', 'reify', id='after',
            ),
            pytest.param('task 5422 (holds once fully merged)', 'reify', id='adverb'),
            pytest.param('task 5422 stays open until cancelled', 'reify', id='disposition'),
            pytest.param('task 5422 runs once queued', 'reify', id='filing'),
            pytest.param('The freeze on task 5422 is until merged', 'reify', id='copular-until'),
            pytest.param(
                'the branch task/5422 guard is when merged', 'reify', id='copular-when',
            ),
            pytest.param(
                'the branch task/5422 guard was after merged', 'reify', id='copular-after',
            ),
        ],
    )
    def test_a_verbless_temporal_clause_is_not_a_claim(self, text, project):
        assert _triples(text, project) == []

    def test_the_1053_record_does_not_claim_its_branch_task(self):
        # Not '== []': the record also states task 894's true landing, which the gate misses.
        claimed = {(subject, ref) for _, subject, ref in _triples(_ESC_1053_1_MEMORY, 'solar_challenge')}
        assert ('task', '1053') not in claimed

    @pytest.mark.parametrize(
        ('text', 'ref'),
        [
            pytest.param('After task 5 landed, the suite went green.', '5', id='after-past'),
            pytest.param('When task 5 was merged, the queue halted.', '5', id='when-past'),
            pytest.param('once task 5 landed we re-ran the sweep', '5', id='once-past'),
            pytest.param(
                'recorded before task 3445 landed tests/x.py (+1 test)', '3445',
                id='before-past',
            ),
            pytest.param(
                'Task 3815 (if-then-else returning a Solid) shipped via geometry.rs', '3815',
                id='hyphen-attached-cue',
            ),
            pytest.param(
                'if task 6 is pending, note that task 5 has landed', '5',
                id='scope-ends-at-comma',
            ),
            pytest.param(
                'Task 5 has landed. Check the dashboard.', '5',
                id='imperative-in-next-clause',
            ),
            pytest.param('Task 536 merged in abc1234.', '536', id='declarative-merged-in'),
            pytest.param('#5422 landed in abc123', '5422', id='declarative-hash-landed-in'),
            pytest.param(
                'task 5422 was merged and holds once merged', '5422',
                id='verbless-clause-in-the-same-clause',
            ),
            pytest.param(
                'Task 5 was once merged into main but reverted', '5',
                id='adverbial-once-after-was',
            ),
            pytest.param(
                'task 5422 had once landed before the revert', '5422',
                id='adverbial-once-after-had',
            ),
            pytest.param('task 5422 has once been merged', '5422', id='adverbial-once-after-has'),
        ],
    )
    def test_an_asserted_landing_outside_any_scope_is_still_a_claim(self, text, ref):
        assert _triples(text) == [('applied_work', 'task', ref)]

    def test_a_participle_after_a_temporal_preposition_still_binds_forward(self):
        text = (
            'They are named saved_fleet_presets and saved_fleet_preset_named, after '
            "cancelled task 359's branch (commit 64dfb4a), and take α's Database in "
            'place of a path'
        )
        assert _triples(text, 'solar_challenge') == [('disposition', 'task', '359')]

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(
                'task 5422 is conditional on #6020 having landed', 'reify',
                id='conditional-on',
            ),
            pytest.param(
                'conditional upon task 6020 having merged', 'reify', id='conditional-upon',
            ),
            pytest.param(
                'contingent on task 6020 having landed', 'reify', id='contingent-on',
            ),
            pytest.param(
                'the rollout is contingent upon task 6020 having shipped', 'reify',
                id='contingent-upon',
            ),
            pytest.param(
                'dependent on task 6020 having landed', 'reify', id='dependent-on',
            ),
            pytest.param('the fix is gated on task 6020 landed', 'reify', id='gated-on'),
            pytest.param(
                'task 5422 stays blocked on task 6020 merged', 'reify', id='blocked-on',
            ),
            pytest.param('subject to task 6020 having shipped', 'reify', id='subject-to'),
            pytest.param('provided that task 6020 has landed', 'reify', id='provided-that'),
            pytest.param('provided task 6020 has landed', 'reify', id='provided'),
            pytest.param('assuming task 6020 has landed', 'reify', id='assuming'),
            pytest.param('assuming that task 6020 has landed', 'reify', id='assuming-that'),
            pytest.param(
                'Depends on task 5707 having landed (jsx_open_tag_end must exist on main)',
                'dark_factory',
                id='depends-on-70528099',
            ),
            pytest.param(
                'Depends on task 4317 (param-before-let fix) being merged first', 'reify',
                id='depends-on-4e700da5',
            ),
            pytest.param(
                'DEPENDS ON task 826 being merged, because times.Clock lands there',
                'scoping_intake',
                id='depends-on-b028e795',
            ),
            pytest.param(
                'Do not skip S1 work assuming Task 1648 was cancelled', 'reify',
                id='assuming-c33dbed7',
            ),
            pytest.param(
                "Rationale: The task's two branches assume that task 222 is either "
                'unplanned or landed',
                'solar_challenge',
                id='esc-unverified-claim-222-2',
            ),
            pytest.param(
                'depends on dark_factory task 5707 having landed', 'reify', id='qualified-ref',
            ),
        ],
    )
    def test_a_ref_governed_by_a_contingency_head_is_not_claimed(self, text, project):
        assert _triples(text, project) == []

    @pytest.mark.parametrize(
        ('text', 'claim'),
        [
            pytest.param(
                'depends on task 5707 and task 5708 having landed',
                ('applied_work', 'task', '5708'),
                id='coordinated-object',
            ),
            pytest.param(
                'Depends on: task 5707 having landed',
                ('applied_work', 'task', '5707'),
                id='colon-after-the-head',
            ),
        ],
    )
    def test_a_head_not_directly_before_the_ref_is_a_known_residual(self, text, claim):
        # Known residual, unchanged by task 6824 and unmeasured: the head is read only
        # directly before the ref, so a second coordinated object or a colon escapes it.
        assert _triples(text) == [claim]

    @pytest.mark.parametrize(
        ('text', 'project', 'claim'),
        [
            pytest.param(
                'task 1543 depends on cancelled task 1542', 'reify',
                ('disposition', 'task', '1542'),
                id='forward-bound-attributive',
            ),
            pytest.param(
                'Task 445 (test_web_chart_colours.py palette-edit guard no longer depends on '
                'a hand-listed set of chart builders) landed via merge c63fb49c15 touching '
                'tests/unit/test_web_chart_colours.py',
                'solar_challenge',
                ('applied_work', 'task', '445'),
                id='head-inside-a-parenthetical',
            ),
            # 'pending' is left out of the heads by measurement: its status-adjective reading dominates.
            pytest.param(
                'Pending task 1686 is filed the same way: task_kind normal, and no dependency '
                'on the task 1523 merge it waits for',
                'solar_challenge',
                ('filing_dispatch', 'task', '1686'),
                id='pending-is-not-a-head',
            ),
            pytest.param(
                'task 5423 is blocked on task 5422 which merged yesterday', 'reify',
                ('applied_work', 'task', '5422'),
                id='relative-clause-after-the-object',
            ),
            pytest.param(
                'task 5422 depends on task 5421 which has since landed', 'reify',
                ('applied_work', 'task', '5421'),
                id='relative-clause-has-since',
            ),
        ],
    )
    def test_a_contingency_head_governs_only_its_own_object(self, text, project, claim):
        assert _triples(text, project) == [claim]

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(
                _ESC_1125_1_MEMORY, 'solar_challenge', id='esc-unverified-claim-1125-1',
            ),
            pytest.param(
                'It needs task 465 merged, since make_fleet_results_of must exist on main',
                'solar_challenge',
                id='needs',
            ),
            pytest.param(
                'This needs task 506 merged first, because the public harness names exist '
                'only on task/506 until then',
                'solar_challenge',
                id='needs-first',
            ),
            pytest.param(
                'Deferred actions (require task 3543 branch merged to main first):', 'reify',
                id='require',
            ),
            pytest.param(
                'Both modules need task 736 merged first, because as_read must exist',
                'scoping_intake',
                id='need',
            ),
            pytest.param('wants task 5422 landed before the cut', 'reify', id='wants'),
        ],
    )
    def test_a_ref_governed_by_a_necessity_verb_is_not_claimed(self, text, project):
        assert _triples(text, project) == []

    @pytest.mark.parametrize(
        ('text', 'claim'),
        [
            pytest.param(
                'Task 2320 branch needs rebase onto main after task 2330 merged',
                ('applied_work', 'task', '2330'),
                id='necessity-object-is-not-the-ref',
            ),
            pytest.param(
                "task 2682 required a fused-memory restart to load task 2697's merged fix",
                ('applied_work', 'task', '2697'),
                id='necessity-verb-earlier-in-the-clause',
            ),
            pytest.param(
                'it required task 5422 which landed', ('applied_work', 'task', '5422'),
                id='relative-clause-after-the-object',
            ),
            pytest.param(
                'the required task 5422 has landed', ('applied_work', 'task', '5422'),
                id='attributive-participle',
            ),
        ],
    )
    def test_a_necessity_verb_governs_only_its_own_object(self, text, claim):
        assert _triples(text) == [claim]

    def test_a_trial_merge_against_a_mock_claims_neither_task(self):
        claimed = {ref for _, _, ref in _triples(_ESC_433_1_CLAIM, 'scoping_intake')}
        assert claimed.isdisjoint({'433', '422'})

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('a dry run of task 5422 merged cleanly', id='dry-run-of'),
            pytest.param('a trial merge of task 5422 merged cleanly', id='trial-merge-of'),
            pytest.param('a mock of the task 5422 edits merged cleanly', id='mock-of-the'),
        ],
    )
    def test_a_ref_governed_by_a_simulation_head_is_not_claimed(self, text):
        assert _triples(text) == []

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('The prototype of task 5422 merged at abc1234', id='prototype-of'),
            pytest.param('the stub of task 5422 landed in abc1234', id='stub-of'),
        ],
    )
    def test_a_stand_in_head_no_specimen_evidences_still_claims(self, text):
        assert _triples(text) == [('applied_work', 'task', '5422')]

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(
                '- 195: branch task/195 (6e75730) is merged up to aca7236 and waits on a '
                'stale L2 escalation',
                'solar_challenge',
                id='esc-unverified-claim-195-2',
            ),
            pytest.param('branch task/5422 is merged up with main', 'reify', id='merged-up-with'),
            pytest.param('task/5422 was merged up to abc1234', 'reify', id='merged-up-to-sha'),
        ],
    )
    def test_a_catch_up_merge_into_a_branch_is_not_a_claim(self, text, project):
        assert _triples(text, project) == []

    def test_a_merge_into_main_is_still_a_claim(self):
        assert _triples('task 5422 was merged into main') == [('applied_work', 'task', '5422')]

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(_ESC_6670_1_CLAIM, 'dark_factory', id='esc-unverified-claim-6670-1'),
            pytest.param(
                'branch task/5422 with main merged into it', 'reify',
                id='main-merged-into-the-branch',
            ),
            pytest.param(
                'task 5422 and task 5423 (5421 was merged into them)', 'reify',
                id='merged-into-them',
            ),
        ],
    )
    def test_a_merge_into_a_pronoun_does_not_claim_its_antecedent(self, text, project):
        assert _triples(text, project) == []

    def test_a_merge_into_a_possessive_still_claims(self):
        # Unlike 'it', 'its' can corefer with the marker's own subject.
        assert _triples('task 5422 was merged into its target branch') == [
            ('applied_work', 'task', '5422'),
        ]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('task 5422 was merged into it', id='task'),
            pytest.param('commit abc1234 was merged into it', id='commit'),
        ],
    )
    def test_a_merged_into_it_on_the_subject_ref_is_an_accepted_residual(self, text):
        # Accepted residual (task 8600): 'it' cannot be the subject itself, so this is a real landing
        # claim the gate gives up. Over 96,955 Mem0 records and 42,351 Episodic nodes (2026-11-22),
        # each of the 13 'merged into it/them' hits names the destination.
        assert _triples(text) == []

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('task 5422 merged into it as commit abc1234', id='as-complement'),
            pytest.param('the fix was merged into it in commit abc1234', id='in-adjunct'),
        ],
    )
    def test_a_commit_bound_forward_from_merged_into_it_is_an_accepted_residual(self, text):
        # Blanking 'merged' also gives up the commit the merge produced, which the pronoun never
        # names and a git probe would settle cheaply; the same corpus holds no such hit.
        assert _triples(text) == []

    def test_a_possessive_merged_tree_is_an_accepted_residual(self):
        # Accepted residual (task 6824): over 93,986 Mem0 records (2026-11-16) about 39 of 42 possessive
        # participle claims assert the landing ('task 4105's landed fix'), so the gate keeps the reading;
        # see TestAttributiveMarkersBindForwardOnly::test_a_possessive_lead_still_claims_its_owner.
        assert _triples(_ESC_506_1_CLAIM, 'scoping_intake') == [('applied_work', 'task', '506')]


class TestPremiseNotesClaimTheirDependency:

    @pytest.mark.parametrize(
        ('text', 'project', 'claim'),
        [
            pytest.param(
                'Analysis: PREMISES, verified on task/432 == main == a106cd8 '
                '(dependency 327 merged at a106cd8):',
                'solar_challenge',
                ('applied_work', 'task', '327'),
                id='esc-unverified-claim-432-2',
            ),
            pytest.param(
                'Dependency 6399 (L8a) is done (merged 4b891fe407)', 'dark_factory',
                ('applied_work', 'task', '6399'),
                id='dependency-00a117d0',
            ),
        ],
    )
    def test_a_bare_dependency_ref_takes_the_marker(self, text, project, claim):
        assert _triples(text, project) == [claim]

    def test_a_dependency_ref_honours_a_project_qualifier(self):
        claims = _extract('dark_factory dependency 6020 has landed', 'reify')
        assert [(c.ref, c.project_id) for c in claims] == [('6020', 'dark_factory')]

    def test_a_hash_dependency_ref_is_claimed_once(self):
        assert _triples('dependency #6020 has landed') == [('applied_work', 'task', '6020')]

    def test_a_dependency_version_is_not_a_ref(self):
        assert _triples("task 5422's dependency 2.0 upgrade landed") == [
            ('applied_work', 'task', '5422'),
        ]


_ESC_5471_1 = (
    '(3) PRD2 ε #5471 owns the shipped Bool-balance and stock-size examples, '
    'so a new Bool exemplar here would duplicate it'
)

# Verbatim from dark_factory esc-unverified-claim-10474-2: 10474 was in-progress when written; the parenthetical is its title gloss.
_ESC_10474_2_CLAIM = (
    'Task 10474 (early-start landed question + pausing replay) had task 11411 '
    '(git_ops.py split) as a dependency only because it declared '
    "orchestrator/src/orchestrator/git_ops.py in its files (the split's blanket gate)"
)


class TestAttributiveMarkersBindForwardOnly:

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(_ESC_5471_1, id='esc-unverified-claim-5471-1'),
            pytest.param(
                'task 5578 is merge-deferred with a queued carrier branch',
                id='queued-carrier',
            ),
            pytest.param(
                "This task's cite lands under merge task_id=9207, so #9236 gets no "
                'landed-outbox hit',
                id='esc-unverified-claim-9236-3',
            ),
            pytest.param('task 5422 has no landed fix yet', id='negative-determiner'),
            pytest.param(
                '#7129 fixed the eval half and #6577 the compile half, so keeping the member '
                'read would leave the demo showing a workaround, and #6577\'s Type::Field '
                'typing arm with no shipped-example coverage',
                id='no-shipped-example',
            ),
        ],
    )
    def test_an_attributive_marker_does_not_claim_an_earlier_ref(self, text):
        assert _triples(text) == []

    def test_an_attributive_marker_does_not_add_applied_work(self):
        text = (
            'task 5317 was EXPANDED to also own wiring the Manifold route into '
            'the shipped `reify build` CLI'
        )
        assert [t for t in _triples(text) if t[0] == 'applied_work'] == []

    def test_an_attributive_marker_leaves_the_filing_claim(self):
        text = 'dark_factory task 3846 was filed to give recon a landed-on-main check'
        assert _triples(text) == [('filing_dispatch', 'task', '3846')]

    def test_an_attributive_marker_still_binds_forward(self):
        assert _triples('the merged commit abc1234 fixed it') == [
            ('applied_work', 'commit', 'abc1234'),
        ]

    @pytest.mark.parametrize(
        ('text', 'ref'),
        [
            pytest.param(
                "Task 4105's landed fix deviates from its task text", '4105',
                id='possessive-is-not-attributive',
            ),
            pytest.param(
                "task 5422's de-flake fix has been applied", '5422',
                id='possessive-copula',
            ),
        ],
    )
    def test_a_possessive_lead_still_claims_its_owner(self, text, ref):
        assert _triples(text) == [('applied_work', 'task', ref)]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param(_ESC_10474_2_CLAIM, id='esc-unverified-claim-10474-2'),
            pytest.param(
                'task 1750 (run-spanning landed-check) correctly deferred gated on 1749',
                id='mem0-a5b25b8c-title-gloss',
            ),
        ],
    )
    def test_a_marker_after_a_parenthesised_compound_modifier_is_attributive(self, text):
        assert _triples(text, 'dark_factory') == []

    def test_a_hyphenated_noun_heading_a_parenthetical_is_an_accepted_residual(self):
        # Accepted residual (task 12600): 'merged' is predicative here, but the hyphenated noun
        # heading the parenthetical reads as a modifier. It had zero occurrences in the
        # 83k-record Mem0 replay.
        assert _triples('task 5422 (follow-up merged) fixed it', 'dark_factory') == []

    @pytest.mark.parametrize(
        ('text', 'claim'),
        [
            pytest.param(
                'task 5024 (merged d25fa3fdb0)', ('applied_work', 'task', '5024'),
                id='marker-heads-the-parenthetical',
            ),
            pytest.param(
                'task 2644 (hotfix 65cb4257d0 landed 4 min later)',
                ('applied_work', 'task', '2644'),
                id='unhyphenated-inner-subject',
            ),
            pytest.param(
                'task 5422 (de-flake fix merged) is green', ('applied_work', 'task', '5422'),
                id='compound-not-directly-before-the-marker',
            ),
            pytest.param(
                'task 5422 (early-start) landed on main', ('applied_work', 'task', '5422'),
                id='parenthetical-closed-before-the-marker',
            ),
            pytest.param(
                'task 5422 (2026-11-30 merged)', ('applied_work', 'task', '5422'),
                id='hyphenated-date-is-not-a-modifier',
            ),
            pytest.param(
                'task 5422 (step-4 landed)', ('applied_work', 'task', '5422'),
                id='hyphenated-step-number-is-not-a-modifier',
            ),
            pytest.param(
                'task 4262 (follow-up filed as task 4263)',
                ('filing_dispatch', 'task', '4263'),
                id='still-binds-forward',
            ),
        ],
    )
    def test_a_parenthetical_status_note_still_claims(self, text, claim):
        assert _triples(text) == [claim]

    def test_a_determiner_led_compound_modifier_is_a_known_residual(self):
        # The esc-unverified-claim-10474-1 shape. Widening the determiner slot to hyphenated
        # compounds would also drop the genuine filing claim in dark_factory Mem0 bd9ec14f,
        # 'task 5126 is the follow-up filed from the L0'.
        text = (
            'task 10474 (the four-valued landed question and a replay onto main that '
            'pauses at a conflict)'
        )
        assert _triples(text, 'dark_factory') == [('applied_work', 'task', '10474')]


class TestReportedDescriptionsAreNotClaims:

    @pytest.mark.parametrize(
        ('text', 'project'),
        [
            pytest.param(_ESC_7364_1_CLAIM, 'dark_factory', id='esc-unverified-claim-7364-1'),
            pytest.param(_ESC_183_3_PRECEDENT, 'dark_factory', id='esc-183-3-precedent'),
            pytest.param('Memory M described task 5422 as having merged', 'reify', id='described'),
            pytest.param(
                'Memory M describing task 5422 as shipped is wrong', 'reify', id='describing',
            ),
            pytest.param('Task 5422 is described as landed in memory M', 'reify', id='passive'),
            pytest.param('The PRD would describe task 5422 as landed', 'reify', id='modal'),
            pytest.param(
                'Memory M describes task 5422 as cancelled', 'reify', id='disposition',
            ),
            pytest.param(
                'Memory M describes task 5422 as landed: that is wrong', 'reify',
                id='scope-ends-at-colon',
            ),
            pytest.param('Memory M describes task 5422 as filed', 'reify', id='filing-family'),
            pytest.param(
                'Memory M describes task 5422 as already landed', 'reify',
                id='filler-before-the-marker',
            ),
        ],
    )
    def test_a_describe_as_complement_is_not_a_claim(self, text, project):
        assert _triples(text, project) == []

    @pytest.mark.parametrize(
        ('text', 'project', 'claim'),
        [
            pytest.param(
                _REIFY_334CB1C4_CLAUSE, 'reify', ('filing_dispatch', 'task', '2228'),
                id='filed-as-a-ref',
            ),
            pytest.param(
                _DARK_FACTORY_059E1429_CLAUSE, 'dark_factory', ('applied_work', 'task', '1973'),
                id='quoted-state-complement',
            ),
            pytest.param(
                'Memory M describes how task 5422 merged as planned', 'reify',
                ('applied_work', 'task', '5422'), id='merged-as-planned',
            ),
            pytest.param(
                'The fix described in the PRD was merged as commit abc1234f', 'reify',
                ('applied_work', 'commit', 'abc1234f'), id='merged-as-a-commit',
            ),
            pytest.param(
                'The migration described in the PRD shipped as task 5422', 'reify',
                ('applied_work', 'task', '5422'), id='shipped-as-a-ref',
            ),
            pytest.param(
                'The design described in task 5422 has landed as expected', 'reify',
                ('applied_work', 'task', '5422'), id='landed-as-expected',
            ),
            pytest.param(
                'The runbook describes task 5422 which merged as the fix', 'reify',
                ('applied_work', 'task', '5422'), id='relative-clause-in-scope',
            ),
            pytest.param(
                'The hotfix described in task 5422 shipped as soon as merged', 'reify',
                ('applied_work', 'task', '5422'), id='shipped-as-soon-as-merged',
            ),
        ],
    )
    def test_an_as_without_a_completion_marker_does_not_blank_the_scope(
        self, text, project, claim,
    ):
        assert _triples(text, project) == [claim]

    def test_a_describe_scope_ends_at_a_barrier(self):
        assert _triples('Memory M describes task 5421 as landed, and task 5422 merged') == [
            ('applied_work', 'task', '5422'),
        ]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('Memory M describes how task 5422 merged', id='describes-how'),
            pytest.param(
                'Task 5422 landed as described in memory M', id='cue-after-the-marker',
            ),
            pytest.param(
                'task 5422 landed and memory M describes it as merged',
                id='claim-before-the-cue',
            ),
        ],
    )
    def test_a_describe_without_an_as_complement_still_claims(self, text):
        assert _triples(text) == [('applied_work', 'task', '5422')]

    @pytest.mark.parametrize(
        'text',
        [
            pytest.param('Memory M says task 5422 has landed', id='says'),
            pytest.param('Memory M claims task 5422 landed', id='claims'),
        ],
    )
    def test_a_reporting_verb_no_specimen_evidences_still_claims(self, text):
        assert _triples(text) == [('applied_work', 'task', '5422')]
