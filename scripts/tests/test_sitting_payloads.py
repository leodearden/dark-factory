"""Tests for scripts/sitting/payloads.py — the apply vocabulary the sitting hands the agent (task 5376)."""
from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import pytest
from escalation.models import RESOLUTION_CLASSES, recut_action_conflict
from escalation.shadow_ruling import SHADOW_RULING_MARKER
from orchestrator.decision_registry import (
    DecisionRecord,
    decision_path_for_id,
    decisions_dir,
    list_decisions,
    normalize_escalations_dir,
    write_decision,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
from sitting import payloads as mod
from sitting.inventory import OpenItem, decision_key, escalation_key, queue_tag

from orchestrator import session_registry

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

REPO_ROOT = Path(__file__).resolve().parents[2]
ESCALATION_SERVER = REPO_ROOT / 'escalation' / 'src' / 'escalation' / 'server.py'
FUSED_MEMORY_TOOLS = REPO_ROOT / 'fused-memory' / 'src' / 'fused_memory' / 'server' / 'tools.py'
SKILL = REPO_ROOT / 'skills' / 'escalation-watcher' / 'SKILL.md'

#: tool -> (source file, the server factory the tool is nested in)
TOOL_SOURCES = {
    'resolve_issue': (ESCALATION_SERVER, 'create_server'),
    'update_task': (FUSED_MEMORY_TOOLS, 'create_mcp_server'),
    'add_dependency': (FUSED_MEMORY_TOOLS, 'create_mcp_server'),
    'submit_task': (FUSED_MEMORY_TOOLS, 'create_mcp_server'),
    'stamp_triage': (ESCALATION_SERVER, 'create_server'),
    'add_memory': (FUSED_MEMORY_TOOLS, 'create_mcp_server'),
}

PROJECT_ROOT = '/home/leo/src/dark-factory'
RULING = mod.Ruling(esc_id='esc-4803-2', action='resume', text='Leo: option B', resolved_by='leo',
                    at='2026-09-26T09:00:00+00:00')
FINDING = mod.Finding(escalation_id='esc-6798-1', summary='rebase hazard', detail='use rerere.enabled=false')
PREPARED = mod.PreparedMarker(recommendation='B', no_lean_reason='', sitting_id='nightly-2026-09-26',
                              prepared_at='2026-09-26T05:30:00+00:00')
AGREED = mod.AgreedMarker(answer='B', agreed=True, answer_rounds=1, at='2026-09-26T09:00:00+00:00')
#: The provenance every resolve_issue_payload call must state.
PROVENANCE = {'resolution_class': 'actionable', 'ruled_by_human': True}

DF_QUEUE = '/src/dark-factory/data/escalations'
DF_RECON_QUEUE = '/src/dark-factory/data/reconciliation/escalations'


def _l2(queue_dir: str = DF_QUEUE, project: str = 'dark_factory', **overrides) -> OpenItem:
    fields = {'key': escalation_key(queue_dir, 'esc-4803-2'), 'escalation_id': 'esc-4803-2', 'queue_dir': queue_dir,
              'project': project, 'task_id': '4803', 'severity': 'blocking', 'text': 'the question'}
    return OpenItem(**{**fields, **overrides})


def _tool_parameters(tool: str) -> tuple[set[str], set[str]]:
    """(every parameter, the parameters without a default) of the MCP tool's public definition."""
    source, factory = TOOL_SOURCES[tool]
    tree = ast.parse(source.read_text(encoding='utf-8'))
    (outer,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == factory]
    (fn,) = [n for n in ast.walk(outer) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == tool]
    positional = [*fn.args.posonlyargs, *fn.args.args]
    first_defaulted = len(positional) - len(fn.args.defaults)
    required = {a.arg for i, a in enumerate(positional) if i < first_defaulted}
    required |= {a.arg for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True) if d is None}
    return {a.arg for a in [*positional, *fn.args.kwonlyargs]}, required


def _server_resolve_actions() -> set[str]:
    tree = ast.parse(ESCALATION_SERVER.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if value is not None and any(isinstance(t, ast.Name) and t.id == 'RESOLVE_ACTIONS' for t in targets):
            return set(ast.literal_eval(value))
    raise AssertionError('RESOLVE_ACTIONS assignment not found in escalation/server.py')


def _args(payload: mod.ApplyPayload) -> dict:
    assert isinstance(payload.args, dict), payload
    return payload.args


def _argvs(payload: mod.ApplyPayload) -> list[list[str]]:
    assert isinstance(payload.args, list), payload
    return payload.args


def _all_builder_payloads() -> list[mod.ApplyPayload]:
    return [
        mod.resolve_issue_payload('esc-4803-2', 'ruled B', 'restart', recut=True, resolved_by='leo',
                                  resolution_turns=2, **PROVENANCE),
        mod.update_task_payload('4803', PROJECT_ROOT, RULING, existing=None),
        mod.append_details_payload('5255', PROJECT_ROOT, FINDING),
        mod.add_dependency_payload('5255', '4803', PROJECT_ROOT),
        mod.submit_task_payload(PROJECT_ROOT, 'title', 'description', metadata={'source': 'sitting-preparer'}),
        mod.stamp_markers_payload('esc-4803-2', 'verified', PREPARED, AGREED),
        *mod.memory_payloads(
            _l2(), option_label='B', option_text='rebase', note='', rationale='reversible', agent_id='a',
        ),
    ]


class TestSignatureContract:
    @pytest.mark.parametrize('payload', _all_builder_payloads(), ids=lambda p: p.tool)
    def test_payload_keys_fit_the_public_tool_definition(self, payload):
        accepted, required = _tool_parameters(payload.tool)

        assert set(_args(payload)) <= accepted
        assert required <= set(_args(payload))

    def test_every_mcp_tool_has_a_builder(self):
        assert {p.tool for p in _all_builder_payloads()} == set(TOOL_SOURCES)


class TestResolveIssuePayload:
    def test_actions_mirror_the_server(self):
        assert set(mod.RESOLVE_ACTIONS) == _server_resolve_actions()

    @pytest.mark.parametrize('action', sorted(_server_resolve_actions()))
    def test_every_server_action_is_accepted(self, action):
        payload = mod.resolve_issue_payload('esc-1-1', 'r', action, resolved_by='leo', resolution_turns=1,
                                            **PROVENANCE)

        assert _args(payload)['action'] == action

    def test_unknown_action_is_refused(self):
        with pytest.raises(ValueError):
            mod.resolve_issue_payload('esc-1-1', 'r', 'dismiss', resolved_by='leo', resolution_turns=1,
                                      **PROVENANCE)

    def test_resolution_turns_is_carried_as_an_int(self):
        payload = mod.resolve_issue_payload('esc-1-1', 'r', 'resume', resolved_by='leo', resolution_turns=3,
                                            **PROVENANCE)

        assert _args(payload)['resolution_turns'] == 3
        assert type(_args(payload)['resolution_turns']) is int

    @pytest.mark.parametrize('turns', ['3', True, 0, -1, 2.0])
    def test_non_int_or_non_positive_turns_are_refused(self, turns):
        with pytest.raises(ValueError):
            mod.resolve_issue_payload('esc-1-1', 'r', 'resume', resolved_by='leo', resolution_turns=turns,
                                      **PROVENANCE)

    @pytest.mark.parametrize('omitted', sorted(PROVENANCE))
    def test_each_provenance_field_is_required(self, omitted):
        stated = {k: v for k, v in PROVENANCE.items() if k != omitted}

        with pytest.raises(TypeError, match=omitted):
            mod.resolve_issue_payload('esc-1-1', 'r', 'resume', resolved_by='leo', resolution_turns=1, **stated)

    @pytest.mark.parametrize('resolution_class', sorted(RESOLUTION_CLASSES))
    @pytest.mark.parametrize('ruled_by_human', [True, False])
    def test_the_args_carry_the_class_and_the_human_ruling_flag(self, resolution_class, ruled_by_human):
        payload = mod.resolve_issue_payload('esc-1-1', 'r', 'resume', resolved_by='leo', resolution_turns=1,
                                            resolution_class=resolution_class, ruled_by_human=ruled_by_human)

        assert _args(payload)['resolution_class'] == resolution_class
        assert _args(payload)['ruled_by_human'] is ruled_by_human

    def test_a_class_outside_the_vocabulary_is_refused_naming_the_legal_values(self):
        with pytest.raises(ValueError) as refused:
            mod.resolve_issue_payload('esc-1-1', 'r', 'resume', resolved_by='leo', resolution_turns=1,
                                      resolution_class='urgent', ruled_by_human=True)

        assert all(legal in str(refused.value) for legal in RESOLUTION_CLASSES)

    @pytest.mark.parametrize('flag', ['true', 1, 0, None])
    def test_a_non_bool_human_ruling_flag_is_refused(self, flag):
        with pytest.raises(ValueError, match='ruled_by_human'):
            mod.resolve_issue_payload('esc-1-1', 'r', 'resume', resolved_by='leo', resolution_turns=1,
                                      resolution_class='actionable', ruled_by_human=flag)

    def test_a_restart_carries_recut(self):
        payload = mod.resolve_issue_payload('esc-1-1', 'r', 'restart', recut=True, resolved_by='leo',
                                            resolution_turns=1, **PROVENANCE)

        assert _args(payload)['action'] == 'restart'
        assert _args(payload)['recut'] is True

    @pytest.mark.parametrize('action', sorted(set(mod.RESOLVE_ACTIONS) - {'restart'}))
    def test_recut_with_any_other_action_is_refused_in_the_servers_words(self, action):
        with pytest.raises(ValueError) as refused:
            mod.resolve_issue_payload('esc-1-1', 'r', action, recut=True, resolved_by='leo', resolution_turns=1,
                                      **PROVENANCE)

        conflict = recut_action_conflict(action, True)

        assert conflict is not None and conflict in str(refused.value)

    def test_an_omitted_recut_is_stated_false(self):
        payload = mod.resolve_issue_payload('esc-1-1', 'r', 'restart', resolved_by='leo', resolution_turns=1,
                                            **PROVENANCE)

        assert _args(payload)['recut'] is False

    @pytest.mark.parametrize('recut', ['true', 1, None])
    def test_a_non_bool_recut_is_refused(self, recut):
        with pytest.raises(ValueError, match='recut'):
            mod.resolve_issue_payload('esc-1-1', 'r', 'restart', recut=recut, resolved_by='leo', resolution_turns=1,
                                      **PROVENANCE)


class TestResolveIntent:
    @pytest.mark.parametrize('intent', [('restart', True), ('resume', False)])
    def test_a_legal_intent_constructs(self, intent):
        action, recut = intent

        assert mod.ResolveIntent(action, recut=recut) == mod.ResolveIntent(action, recut)

    def test_recut_defaults_to_false(self):
        assert mod.ResolveIntent('resume').recut is False

    def test_recut_without_restart_is_refused_in_the_servers_words(self):
        with pytest.raises(ValueError) as refused:
            mod.ResolveIntent('resume', recut=True)

        conflict = recut_action_conflict('resume', True)

        assert conflict is not None and conflict in str(refused.value)

    def test_an_unknown_action_is_refused_naming_the_legal_actions(self):
        with pytest.raises(ValueError) as refused:
            mod.ResolveIntent('dismiss')

        assert all(legal in str(refused.value) for legal in mod.RESOLVE_ACTIONS)

    def test_it_is_frozen(self):
        intent = mod.ResolveIntent('restart', recut=True)

        with pytest.raises(dataclasses.FrozenInstanceError):
            intent.recut = False  # type: ignore[misc]


class TestUpdateTaskPayload:
    def test_shape_is_a_shallow_merge_of_one_p3_6_ruling(self):
        payload = mod.update_task_payload('4803', PROJECT_ROOT, RULING, existing=None)

        assert payload.tool == 'update_task'
        assert _args(payload) == {
            'id': '4803',
            'project_root': PROJECT_ROOT,
            'metadata': {mod.X_RULING_KEY: {
                'esc_id': 'esc-4803-2', 'action': 'resume', 'text': 'Leo: option B', 'resolved_by': 'leo',
                'at': '2026-09-26T09:00:00+00:00',
            }},
            'metadata_mode': 'merge',
        }
        assert mod.X_RULING_KEY == 'x_ruling'
        assert payload.supersedes == ''

    def test_long_ruling_text_is_capped_with_a_pointer(self):
        long = mod.Ruling(esc_id='esc-4803-2', action='resume', text='x' * (mod.X_RULING_TEXT_CAP * 2),
                          resolved_by='leo', at='2026-09-26T09:00:00+00:00')

        text = _args(mod.update_task_payload('4803', PROJECT_ROOT, long, existing=None))['metadata']['x_ruling']['text']

        assert len(text) <= mod.X_RULING_TEXT_CAP
        assert text.startswith('xxx')
        assert text.endswith('esc-4803-2]')

    @pytest.mark.parametrize(('existing', 'quoted'), [
        ('esc-5580-4 / Leo 2026-09-21: action D', 'esc-5580-4 / Leo 2026-09-21: action D'),
        ({'esc_id': 'esc-1-1', 'action': 'park'}, '{"esc_id": "esc-1-1", "action": "park"}'),
    ])
    def test_a_prior_value_is_disclosed_verbatim(self, existing, quoted):
        payload = mod.update_task_payload('5089', PROJECT_ROOT, RULING, existing=existing)

        assert payload.supersedes == quoted


class TestAddDependencyPayload:
    def test_shape(self):
        payload = mod.add_dependency_payload('5255', '4803', PROJECT_ROOT)

        assert _args(payload) == {'id': '5255', 'depends_on': '4803', 'project_root': PROJECT_ROOT}

    def test_self_dependency_is_refused(self):
        with pytest.raises(ValueError):
            mod.add_dependency_payload('5255', '5255', PROJECT_ROOT)


class TestRouteFindingToOwner:
    def test_pending_owner_gets_an_append_to_details(self):
        payload = mod.route_finding_to_owner('5255', 'pending', FINDING, PROJECT_ROOT)

        assert payload.tool == 'update_task'
        assert _args(payload)['id'] == '5255'
        assert _args(payload)['append'] is True
        assert FINDING.detail in _args(payload)['details']
        assert 'esc-6798-1' in _args(payload)['details']
        assert 'metadata' not in _args(payload)
        assert not payload.put_to_leo

    @pytest.mark.parametrize('status', ['in-progress', 'blocked', 'done', 'deferred', 'cancelled', 'review', ''])
    def test_any_other_owner_status_files_a_follow_up_put_to_leo(self, status):
        payload = mod.route_finding_to_owner('5255', status, FINDING, PROJECT_ROOT)

        assert payload.tool == 'submit_task'
        assert payload.put_to_leo
        assert _args(payload)['project_root'] == PROJECT_ROOT
        metadata = _args(payload)['metadata']
        assert metadata['spawned_from'] == '5255'
        assert metadata['escalation_id'] == 'esc-6798-1'
        assert metadata['source'] == 'sitting-preparer'


def _flag(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class TestCloseDecisionArgv:
    """The item alone decides the decision id and the compare-and-swap expectations; the caller chooses neither."""

    def test_a_linked_item_closes_its_own_record_by_identity(self):
        item = _l2('/q', decision_id='df-esc-4803-2', decision_project='dark_factory')

        payload = mod.close_decision_argv(item, 'answered', 'gate evidence')

        assert payload.tool == 'cli:session_registry'
        (argv,) = _argvs(payload)
        assert Path(argv[1]).name == 'session_registry.py'
        assert argv[2:] == ['close-decision', '--id', 'df-esc-4803-2', '--state', 'answered',
                            '--evidence', 'gate evidence', '--project', 'dark_factory', '--escalations-dir', '/q']

    def test_a_linked_close_expects_the_records_project_not_the_queues(self):
        item = _l2(DF_RECON_QUEUE, decision_id='know_live-esc-4803-2', decision_project='know_live')

        (argv,) = _argvs(mod.close_decision_argv(item, 'answered', 'gate evidence'))

        assert _flag(argv, '--project') == 'know_live'
        assert _flag(argv, '--escalations-dir') == DF_RECON_QUEUE

    @pytest.mark.parametrize(
        ('queue_dir', 'local_id'), [(DF_QUEUE, 'esc-4803-2'), (DF_RECON_QUEUE, 'recon-esc-4803-2')]
    )
    def test_an_unlinked_item_is_one_file_and_close_run_of_its_local_id(self, queue_dir, local_id):
        item = _l2(queue_dir)

        (argv,) = _argvs(mod.close_decision_argv(item, 'dropped', 'Leo: drop it'))

        assert argv[2] == 'file-and-close-decision'
        assert _flag(argv, '--id') == local_id
        assert _flag(argv, '--project') == item.project
        assert _flag(argv, '--escalations-dir') == item.queue_dir
        assert _flag(argv, '--escalation-id') == 'esc-4803-2'
        assert (_flag(argv, '--state'), _flag(argv, '--evidence')) == ('dropped', 'Leo: drop it')
        assert 'close-decision' not in argv
        assert 'write-decision' not in argv

    @pytest.mark.parametrize('queue_dir', [DF_QUEUE, DF_RECON_QUEUE])
    def test_the_filed_record_is_the_one_the_close_names(self, tmp_path, monkeypatch, queue_dir):
        monkeypatch.setenv('CLAUDE_FLEET_ROOT', str(tmp_path))
        argvs = _argvs(mod.close_decision_argv(_l2(queue_dir), 'answered', 'gate evidence'))

        assert [session_registry.main(argv[2:]) for argv in argvs] == [0] * len(argvs)

        (record,) = [
            r for r in list_decisions(root=tmp_path)
            if r.escalation_id == 'esc-4803-2' and r.escalations_dir == normalize_escalations_dir(queue_dir)
        ]
        assert (record.state, record.closing_evidence) == ('answered', 'gate evidence')

    @pytest.mark.parametrize(
        ('state', 'escalations_dir'),
        [('dropped', ''), ('open', normalize_escalations_dir(DF_QUEUE))],
        ids=['closed-unstamped', 'open-same-queue'],
    )
    def test_a_same_project_legacy_record_at_the_bare_id_is_continued_and_closed(
        self, tmp_path, monkeypatch, state, escalations_dir
    ):
        """Task 7495: a record filed before ids were qualified by project is the one the close lands on."""
        monkeypatch.setenv('CLAUDE_FLEET_ROOT', str(tmp_path))
        item = _l2(DF_QUEUE)
        legacy = DecisionRecord(
            id='esc-4803-2', project='dark_factory', text='old ask', filed_at='2026-08-01T00:00:00+00:00',
            escalation_id='esc-4803-2', state=state, escalations_dir=escalations_dir,
        )
        write_decision(legacy, root=tmp_path)
        argvs = _argvs(mod.close_decision_argv(item, 'answered', 'gate evidence'))

        assert [session_registry.main(argv[2:]) for argv in argvs] == [0] * len(argvs)

        assert sorted(path.name for path in decisions_dir(tmp_path).glob('*.json')) == ['esc-4803-2.json']
        record = DecisionRecord.from_json(decision_path_for_id('esc-4803-2', root=tmp_path).read_text())
        assert (record.state, record.closing_evidence) == ('answered', 'gate evidence')

    @pytest.mark.parametrize('evidence', ['', '   '])
    def test_empty_evidence_is_refused(self, evidence):
        with pytest.raises(ValueError):
            mod.close_decision_argv(_l2(), 'answered', evidence)

    def test_open_is_not_a_closing_state(self):
        with pytest.raises(ValueError):
            mod.close_decision_argv(_l2(), 'open', 'evidence')


class TestUnlinkedFilingId:
    """The project-LOCAL id an unlinked item's payload files; write-decision alone qualifies it by project."""

    def _filed(self, item: OpenItem) -> str:
        (argv,) = _argvs(mod.close_decision_argv(item, 'answered', 'gate evidence'))
        return _flag(argv, '--id')

    def test_a_primary_queue_files_the_bare_escalation_id(self):
        assert self._filed(_l2()) == 'esc-4803-2'

    def test_a_recon_queue_adds_its_tag(self):
        assert self._filed(_l2(DF_RECON_QUEUE)) == 'recon-esc-4803-2'

    def test_any_other_queue_adds_its_digest_tag(self):
        assert self._filed(_l2('/elsewhere/queue')) == f'{queue_tag("/elsewhere/queue")}-esc-4803-2'

    def test_one_escalation_id_in_three_queues_gives_distinct_ids(self):
        ids = {self._filed(_l2(queue_dir)) for queue_dir in (DF_QUEUE, DF_RECON_QUEUE, '/elsewhere/queue')}

        assert len(ids) == 3

    @pytest.mark.parametrize('queue_dir', [DF_QUEUE, DF_RECON_QUEUE, '/elsewhere/queue'])
    def test_the_id_survives_the_registrys_sanitiser(self, tmp_path, queue_dir):
        local = self._filed(_l2(queue_dir))

        assert decision_path_for_id(local, root=tmp_path).stem == local

    def test_an_item_with_no_decision_and_no_escalation_id_is_refused(self):
        item = OpenItem(key=decision_key('lone'), project='dark_factory', queue_dir=DF_QUEUE)

        with pytest.raises(ValueError, match='only an escalation item'):
            mod.close_decision_argv(item, 'answered', 'gate evidence')


class TestMarkers:
    def test_prepared_marker_is_one_sorted_json_line_that_round_trips(self):
        line = mod.render_prepared_marker(PREPARED)

        assert '\n' not in line
        assert line.startswith(f'{mod.PREPARED_MARKER} ')
        payload = line[len(mod.PREPARED_MARKER) + 1:]
        assert payload == json.dumps(json.loads(payload), sort_keys=True)
        assert mod.parse_prepared_marker(line) == PREPARED

    def test_agreed_marker_round_trips(self):
        line = mod.render_agreed_marker(AGREED)

        assert line.startswith(f'{mod.AGREED_MARKER} ')
        assert mod.parse_agreed_marker(line) == AGREED

    def test_agreement_is_computed_from_the_prepared_recommendation(self):
        assert mod.AgreedMarker.for_answer(PREPARED, 'B', answer_rounds=2, at='t').agreed is True
        assert mod.AgreedMarker.for_answer(PREPARED, 'C', answer_rounds=1, at='t').agreed is False
        no_lean = mod.PreparedMarker(recommendation='', no_lean_reason='both reversible', sitting_id='s',
                                     prepared_at='t')
        assert mod.AgreedMarker.for_answer(no_lean, 'C', answer_rounds=1, at='t').agreed is None

    @pytest.mark.parametrize('fields', [
        {'recommendation': '', 'no_lean_reason': ''},
        {'recommendation': 'B', 'no_lean_reason': 'also a reason'},
    ])
    def test_prepared_needs_exactly_one_of_recommendation_or_no_lean(self, fields):
        with pytest.raises(ValueError):
            mod.PreparedMarker(sitting_id='s', prepared_at='t', **fields)

    @pytest.mark.parametrize('line', [
        'x_prepared: {not json',
        'x_prepared: ["a list"]',
        'x_prepared: {"recommendation": "B"}',
        'x_prepared: {"no_lean_reason": "", "prepared_at": "t", "recommendation": "", "sitting_id": "s"}',
    ])
    def test_malformed_payload_is_a_rejected_marker_not_an_exception(self, line):
        parsed = mod.parse_prepared_marker(line)

        assert isinstance(parsed, mod.RejectedMarker)
        assert parsed.marker == mod.PREPARED_MARKER
        assert parsed.line == line

    def test_absent_marker_parses_to_none(self):
        assert mod.parse_prepared_marker('verified 2026-09-25: predicate holds') is None
        assert mod.parse_agreed_marker('') is None


class TestAppendMarkers:
    def test_existing_note_survives_verbatim_and_repeats_append(self):
        existing = 'verified 2026-09-25: task 5255 still pending (probe: get_task)'
        first = mod.append_markers(existing, mod.render_prepared_marker(PREPARED))
        later = mod.PreparedMarker(recommendation='C', no_lean_reason='', sitting_id='s2', prepared_at='t2')

        note = mod.append_markers(first, mod.render_prepared_marker(later), mod.render_agreed_marker(AGREED))

        assert note.startswith(existing + '\n')
        assert note.splitlines()[0] == existing
        assert sum(line.startswith(mod.PREPARED_MARKER) for line in note.splitlines()) == 2
        assert mod.parse_prepared_marker(note) == later
        assert mod.parse_agreed_marker(note) == AGREED

    def test_empty_note_gets_just_the_markers(self):
        line = mod.render_agreed_marker(AGREED)

        assert mod.append_markers('', line) == line

    def test_a_multi_line_marker_is_refused(self):
        with pytest.raises(ValueError):
            mod.append_markers('note', 'x_agreed: {}\nsmuggled')


class TestMarkerVocabulary:
    def test_markers_are_distinct_from_the_shadow_ruling_marker(self):
        assert len({mod.PREPARED_MARKER, mod.AGREED_MARKER, SHADOW_RULING_MARKER}) == 3

    @pytest.mark.parametrize('marker', [mod.PREPARED_MARKER, mod.AGREED_MARKER])
    def test_the_watcher_skill_names_each_marker_slug(self, marker):
        assert marker.removesuffix(':') in SKILL.read_text(encoding='utf-8')


class TestStampMarkersPayload:
    def test_appends_both_markers_to_the_existing_note(self):
        payload = mod.stamp_markers_payload('esc-4803-2', 'verified 2026-09-25', PREPARED, AGREED)

        assert payload.tool == 'stamp_triage'
        assert set(_args(payload)) == {'escalation_id', 'triage_note'}
        assert _args(payload)['escalation_id'] == 'esc-4803-2'
        note = _args(payload)['triage_note']
        assert note == mod.append_markers(
            'verified 2026-09-25', mod.render_prepared_marker(PREPARED), mod.render_agreed_marker(AGREED),
        )
        assert mod.parse_prepared_marker(note) == PREPARED
        assert mod.parse_agreed_marker(note) == AGREED

    def test_an_unprepared_item_stamps_no_prepared_line(self):
        unprepared = mod.AgreedMarker(answer='C', agreed=None, answer_rounds=1, at='2026-09-26T09:00:00+00:00')

        note = _args(mod.stamp_markers_payload('esc-4803-2', '', None, unprepared))['triage_note']

        assert mod.parse_prepared_marker(note) is None
        assert mod.parse_agreed_marker(note) == unprepared


class TestRulingResolution:
    def test_names_the_option_and_appends_a_note(self):
        text = mod.ruling_resolution('B', 'rebase onto main', 'after the freeze')

        assert 'B' in text and 'rebase onto main' in text and 'after the freeze' in text

    def test_an_empty_note_adds_nothing(self):
        assert mod.ruling_resolution('B', 'rebase onto main', '') == mod.ruling_resolution(
            'B', 'rebase onto main', '   '
        ).rstrip()
        assert 'note' not in mod.ruling_resolution('B', 'rebase onto main', '').lower()


class TestMemoryPayloads:
    def _payloads(self, item: OpenItem) -> tuple[mod.ApplyPayload, ...]:
        return mod.memory_payloads(
            item, option_label='B', option_text='rebase onto main', note='after the freeze',
            rationale='reversible, and the freeze lifts Friday', agent_id='sitting-apply',
        )

    def test_a_decision_and_its_rationale(self):
        decision, rationale = self._payloads(_l2(project='Dark-Factory'))

        assert decision.tool == rationale.tool == 'add_memory'
        assert _args(decision)['category'] == mod.MEMORY_DECISION_CATEGORY == 'decisions_and_rationale'
        assert _args(rationale)['category'] == mod.MEMORY_RATIONALE_CATEGORY == 'observations_and_summaries'
        assert 'reversible, and the freeze lifts Friday' in _args(rationale)['content']
        for payload in (decision, rationale):
            args = _args(payload)
            assert args['project_id'] == 'dark_factory'
            assert args['agent_id'] == 'sitting-apply'
            assert 'esc-4803-2' in args['content']
            assert args['entities'] == [{'kind': 'task', 'id': 4803}]
            assert 'task 4803' in args['content']

    @pytest.mark.parametrize('task_id', [None, 'dashboard-watchdog'])
    def test_an_item_without_a_numeric_task_declares_no_entity(self, task_id):
        decision, rationale = self._payloads(_l2(task_id=task_id))

        assert _args(decision)['entities'] == _args(rationale)['entities'] == []

    def test_a_reconciliation_gate_declares_no_task_of_the_queue_project(self):
        decision, rationale = self._payloads(_l2(DF_RECON_QUEUE, task_id='7459'))

        for payload in (decision, rationale):
            args = _args(payload)
            assert args['entities'] == []
            assert 'task 7459' not in args['content']
            assert 'esc-4803-2' in args['content']

    def test_a_decision_item_cites_its_decision_id(self):
        item = OpenItem(key=decision_key('dec-77'), decision_id='dec-77', decision_project='reify',
                        project='reify', text='q')

        decision, _ = self._payloads(item)

        assert 'dec-77' in _args(decision)['content']
