"""Tests for cockpit.panes.decision_queue — pure scoring adapters, row
formatting, and order_queue's queue-build/sort (Fleet Cockpit C5b, PRD §9).

Pure, deterministic unit tests only -- no Textual import, no pilot. The
DecisionQueue(DataTable) widget itself is covered by test_app.py's pilot
tests (a later C5b step). Mirrors test_registry_reader.py::_make_record and
_cockpit_session_records.py::make_record: a fields dict + .update(overrides).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import cast

from orchestrator import decision_registry as dr
from orchestrator import session_records

from cockpit.panes.decision_queue import QueueItem, _QueueRowLike

_NOW = datetime(2026, 7, 11, tzinfo=UTC)


def _make_row_item(**overrides) -> _QueueRowLike:
    """A duck-typed stand-in exposing exactly format_queue_row's attribute
    contract (score/filed_at/project/task_id/question) -- mirrors
    ScoringItem/DisplayTarget's own "structural, not isinstance" convention.
    QueueItem itself doesn't exist yet at this step (see TestOrderQueue
    below), so format_queue_row must not require one. The cast is a
    type-checker-only annotation (SimpleNamespace has no statically-visible
    attributes of its own) -- it asserts nothing at runtime, so a missing
    override still degrades exactly like a real _QueueRowLike would.
    """
    fields: dict = {
        'score': 1.0,
        'filed_at': datetime(2026, 7, 1, tzinfo=UTC),
        'project': 'df',
        'task_id': '2085',
        'question': 'Which port?',
    }
    fields.update(overrides)
    return cast(_QueueRowLike, SimpleNamespace(**fields))


def _make_queue_item(**overrides) -> QueueItem:
    """A real QueueItem, built for format_copy_payload's tests (task 2517) --
    unlike _make_row_item's duck-typed stand-in, format_copy_payload reads
    QueueItem-only fields (key/kind/decision_id/escalation_id), so a real
    instance is required."""
    fields: dict = {
        'key': 'decision:dec-1',
        'kind': 'decision',
        'decision_id': 'dec-1',
        'project': 'df',
        'task_id': '2085',
        'question': 'Which port?',
        'filed_at': datetime(2026, 7, 1, tzinfo=UTC),
        'score': 1.0,
        'target': None,
        'escalation_id': 'esc-1',
        'session_slug': None,
    }
    fields.update(overrides)
    return QueueItem(**fields)


def _make_decision(**overrides):
    fields: dict = {
        'id': 'dec-1',
        'project': 'df',
        'text': 'Which port?',
        'filed_at': '2026-07-07T00:00:00+00:00',
    }
    fields.update(overrides)
    return dr.DecisionRecord(**fields)


def _make_session(**overrides):
    """Mirrors _cockpit_session_records.py::make_record and test_registry_reader.py::_make_record."""
    fields: dict = {
        'session_slug': 'unblock-df-2085-4242',
        'status': session_records.Status.RUNNING,
        'title': 'unblock:df#2085 slug',
        'role': 'unblock',
        'project': 'df',
        'task_id': '2085',
        'start_ts': '2026-07-07T00:00:00+00:00',
    }
    fields.update(overrides)
    return session_records.SessionRecord(**fields)


class TestScoringAdapters:
    def test_decision_to_scoring_item_maps_fields(self):
        from cockpit.panes.decision_queue import decision_to_scoring_item
        from cockpit.priority import ScoringItem

        decision = _make_decision(
            project='df',
            manual_boost=3,
            state=dr.DecisionState.OPEN,
            filed_at='2026-07-01T00:00:00+00:00',
        )

        item = decision_to_scoring_item(decision, now=_NOW)

        assert isinstance(item, ScoringItem)
        assert item.project == 'df'
        assert item.manual_boost == 3
        assert item.state == 'open'
        assert item.severity == ''
        assert item.category == ''
        assert item.filed_at == datetime(2026, 7, 1, tzinfo=UTC)

    def test_decision_to_scoring_item_threads_severity(self):
        """A DecisionRecord's real severity flows into ScoringItem.severity (not '')."""
        from cockpit.panes.decision_queue import decision_to_scoring_item

        decision = _make_decision(severity='critical')

        item = decision_to_scoring_item(decision, now=_NOW)

        assert item.severity == 'critical'

    def test_decision_to_scoring_item_state_copied_through_for_non_open(self):
        """state is copied through verbatim -- order_queue is what filters to 'open'."""
        from cockpit.panes.decision_queue import decision_to_scoring_item

        decision = _make_decision(state=dr.DecisionState.DROPPED)

        item = decision_to_scoring_item(decision, now=_NOW)

        assert item.state == 'dropped'

    def test_decision_to_scoring_item_empty_filed_at_degrades_to_now(self):
        from cockpit.panes.decision_queue import decision_to_scoring_item

        decision = _make_decision(filed_at='')

        item = decision_to_scoring_item(decision, now=_NOW)

        assert item.filed_at == _NOW

    def test_decision_to_scoring_item_unparseable_filed_at_degrades_to_now(self):
        from cockpit.panes.decision_queue import decision_to_scoring_item

        decision = _make_decision(filed_at='not-a-timestamp')

        item = decision_to_scoring_item(decision, now=_NOW)

        assert item.filed_at == _NOW

    def test_session_to_scoring_item_awaiting_input_maps_to_open(self):
        from cockpit.panes.decision_queue import session_to_scoring_item

        session = _make_session(
            status=session_records.Status.AWAITING_INPUT,
            project='df',
            question=session_records.Question(text='Which port?', asked_at='2026-07-05T00:00:00+00:00'),
        )

        item = session_to_scoring_item(session, now=_NOW)

        assert item.project == 'df'
        assert item.state == 'open'
        assert item.manual_boost == 0
        assert item.severity == ''
        assert item.category == ''
        assert item.filed_at == datetime(2026, 7, 5, tzinfo=UTC)

    def test_session_to_scoring_item_falls_back_to_start_ts_without_question(self):
        from cockpit.panes.decision_queue import session_to_scoring_item

        session = _make_session(
            status=session_records.Status.AWAITING_INPUT,
            question=None,
            start_ts='2026-07-03T00:00:00+00:00',
        )

        item = session_to_scoring_item(session, now=_NOW)

        assert item.filed_at == datetime(2026, 7, 3, tzinfo=UTC)

    def test_session_to_scoring_item_empty_start_ts_degrades_to_now(self):
        from cockpit.panes.decision_queue import session_to_scoring_item

        session = _make_session(status=session_records.Status.AWAITING_INPUT, question=None, start_ts='')

        item = session_to_scoring_item(session, now=_NOW)

        assert item.filed_at == _NOW

    def test_session_to_scoring_item_unparseable_start_ts_degrades_to_now(self):
        from cockpit.panes.decision_queue import session_to_scoring_item

        session = _make_session(
            status=session_records.Status.AWAITING_INPUT, question=None, start_ts='not-a-timestamp'
        )

        item = session_to_scoring_item(session, now=_NOW)

        assert item.filed_at == _NOW


class TestQuestionWidth:
    """derive_question_width(items, now, available_width) -- how many cells
    the question column gets once the three fixed columns have taken theirs.

    Pure: the widget supplies the measured width, this decides the bound.
    With _make_row_item()'s defaults at available_width=200, cell_padding=1
    the three fixed columns render 7 + 5 + 14 = 26 cells ('score' the label
    beats '1.0', 'age' the label ties '10d', 'project#task' the label beats
    'df#2085', each plus two padding cells), leaving 200 - 26 - 2 == 172.
    """

    def test_wide_terminal_leaves_the_question_everything_the_others_do_not_take(self):
        from cockpit.panes.decision_queue import derive_question_width

        assert derive_question_width([_make_row_item()], _NOW, 200) == 172

    def test_a_column_label_wider_than_every_cell_sets_that_column_s_floor(self):
        from cockpit.panes.decision_queue import derive_question_width

        item = _make_row_item(project='d', task_id=None)

        assert derive_question_width([item], _NOW, 200) == 172

    def test_a_cell_wider_than_its_label_takes_the_excess_from_the_question(self):
        from cockpit.panes.decision_queue import derive_question_width

        long_project = 'a-very-long-project-name-here'
        item = _make_row_item(project=long_project, task_id=None)

        excess = len(long_project) - len('project#task')

        assert derive_question_width([item], _NOW, 200) == 172 - excess

    def test_the_bound_grows_one_for_one_with_the_available_width(self):
        from cockpit.panes.decision_queue import derive_question_width

        items = [_make_row_item()]

        wide = derive_question_width(items, _NOW, 300)
        narrow = derive_question_width(items, _NOW, 200)

        assert wide - narrow == 100

    def test_zero_cell_padding_frees_two_cells_per_column(self):
        from cockpit.panes.decision_queue import derive_question_width

        items = [_make_row_item()]

        padded = derive_question_width(items, _NOW, 200, cell_padding=1)
        unpadded = derive_question_width(items, _NOW, 200, cell_padding=0)

        assert unpadded - padded == 8

    def test_a_narrow_terminal_floors_rather_than_going_to_zero_or_negative(self):
        from cockpit.panes.decision_queue import derive_question_width

        bound = derive_question_width([_make_row_item()], _NOW, 30)

        assert bound == 20
        assert bound >= len('(no question)')

    def test_an_unmeasured_width_returns_the_pre_layout_fallback(self):
        from cockpit.panes.decision_queue import derive_question_width

        assert derive_question_width([_make_row_item()], _NOW, 0) == 60

    def test_no_items_still_reserves_the_three_column_labels(self):
        from cockpit.panes.decision_queue import derive_question_width

        assert derive_question_width([], _NOW, 200) == 172

    def test_a_double_width_cell_claims_two_cells_per_character(self):
        """The budget is spent in the unit Textual lays a column out in.
        Measured in characters, a 6-character CJK project would claim 6 of
        the 12 'project#task' already reserves and cost the question column
        nothing -- while rendering 12 cells wide on screen and pushing the
        row past the terminal."""
        from cockpit.panes.decision_queue import derive_question_width

        item = _make_row_item(project='プロジェクト', task_id=None)

        # 6 characters, 12 cells: exactly ties 'project#task''s own 12
        assert derive_question_width([item], _NOW, 200) == 172

        wider = _make_row_item(project='プロジェクトー', task_id=None)

        # one more double-width character takes TWO cells from the question
        assert derive_question_width([wider], _NOW, 200) == 170


class TestFormatQueueRow:
    def test_renders_four_column_row(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(score=2.567, project='df', task_id='2085', question='Which port?')
        now = datetime(2026, 7, 8, tzinfo=UTC)

        row = format_queue_row(item, now)

        assert len(row) == 4
        score_col, _age_col, project_task_col, question_col = row
        assert score_col == '2.6'
        assert project_task_col == 'df#2085'
        assert question_col == 'Which port?'

    def test_age_column_matches_session_table_format_age(self):
        from cockpit.panes.decision_queue import format_queue_row
        from cockpit.panes.session_table import format_age

        filed_at = datetime(2026, 7, 1, tzinfo=UTC)
        now = datetime(2026, 7, 8, tzinfo=UTC)
        item = _make_row_item(filed_at=filed_at)

        _score_col, age_col, _project_task_col, _question_col = format_queue_row(item, now)

        assert age_col == format_age(filed_at.isoformat(), now)

    def test_task_id_none_omits_hash_segment(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(project='df', task_id=None)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, project_task_col, _ = format_queue_row(item, now)

        assert project_task_col == 'df'

    def test_question_newlines_collapsed_to_single_line(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='Which port?\nAlso which host?')
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now)

        assert '\n' not in question_col
        assert question_col == 'Which port? Also which host?'

    def test_long_question_truncated_with_ellipsis(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='x' * 200)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now)

        assert len(question_col) < 200
        assert question_col.endswith('…')

    def test_empty_question_degrades_to_placeholder_not_raise(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='')
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now)

        assert question_col != ''

    def test_none_question_does_not_raise(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question=None)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now)

        assert question_col != ''


    def test_the_question_is_cut_to_the_supplied_bound(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='x' * 200)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now, question_width=25)

        assert len(question_col) == 25
        assert question_col.endswith('\u2026')

    def test_the_cut_tracks_the_bound_rather_than_a_constant(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='x' * 200)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now, question_width=120)

        assert len(question_col) == 120
        assert question_col.endswith('\u2026')

    def test_a_question_under_the_bound_passes_through_unmarked(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='Which port?')
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now, question_width=40)

        assert question_col == 'Which port?'
        assert '\u2026' not in question_col

    def test_a_question_exactly_at_the_bound_is_not_truncated(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='x' * 40)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now, question_width=40)

        assert question_col == 'x' * 40

    def test_whitespace_still_collapses_before_the_bound_is_applied(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='word\n\nword   word  ' * 10)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now, question_width=25)

        assert len(question_col) == 25
        assert '\n' not in question_col
        assert '  ' not in question_col
        assert question_col == 'word word word word word\u2026'

    def test_a_blank_question_degrades_to_the_placeholder_at_any_bound(self):
        from cockpit.panes.decision_queue import format_queue_row

        now = datetime(2026, 7, 8, tzinfo=UTC)

        for blank in ('', None, '   '):
            _, _, _, question_col = format_queue_row(
                _make_row_item(question=blank), now, question_width=25
            )
            assert question_col == '(no question)'

    def test_omitting_the_bound_falls_back_to_the_unmeasured_width(self):
        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='x' * 200)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now)

        assert len(question_col) == 60
        assert question_col.endswith('\u2026')

    def test_the_bound_is_spent_in_cells_not_characters(self):
        """The bound must buy the same number of CELLS whatever the script,
        because that is what the column is laid out and cropped in. Cut by
        character count, a Japanese question bounded at 172 renders 343 cells
        wide, so Textual crops it near its middle -- taking the ellipsis with
        it and leaving no sign the text was truncated."""
        from rich.cells import cell_len

        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='\u3053\u308c\u306f\u30c6\u30b9\u30c8\u7528\u306e\u8cea\u554f\u3067\u3059\u3002' * 30)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        _, _, _, question_col = format_queue_row(item, now, question_width=172)

        assert cell_len(question_col) <= 172
        assert cell_len(question_col) >= 171  # fills the column, minus a split-char cell
        assert len(question_col) < 172  # ... in far fewer characters
        assert question_col.endswith('\u2026')

    def test_an_odd_bound_across_a_double_width_character_still_fits(self):
        """Cutting at an odd cell count splits a double-width character.
        The result must stay INSIDE the bound (rich pads the split with a
        space; that padding is stripped before the ellipsis is appended)
        rather than rounding up and overrunning the column by a cell."""
        from rich.cells import cell_len

        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='\u3042' * 50)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        for bound in range(20, 31):
            _, _, _, question_col = format_queue_row(item, now, question_width=bound)

            assert cell_len(question_col) <= bound
            assert question_col.endswith('\u2026')

    def test_a_non_positive_bound_degrades_instead_of_inverting_the_cut(self):
        """format_queue_row exposes the bound as a public keyword, so the
        function is total for every int it accepts -- not only for the ones
        derive_question_width happens to return. A negative bound used to
        become a negative slice and silently return almost the whole
        question; it is clamped to the placeholder's width instead."""
        from rich.cells import cell_len

        from cockpit.panes.decision_queue import format_queue_row

        item = _make_row_item(question='x' * 200)
        now = datetime(2026, 7, 8, tzinfo=UTC)

        for bound in (-5, 0, 1, 13):
            _, _, _, question_col = format_queue_row(item, now, question_width=bound)

            assert cell_len(question_col) == len('(no question)')
            assert question_col.endswith('\u2026')


class TestFormatCopyPayload:
    """format_copy_payload(item) -- the copy affordance's clipboard text
    (task 2517). A pure QueueItem -> str transform, mirroring
    format_queue_row's own pure-formatter contract."""

    def test_decision_item_payload_contains_core_fields(self):
        from cockpit.panes.decision_queue import format_copy_payload

        item = _make_queue_item(
            key='decision:dec-1',
            kind='decision',
            decision_id='dec-1',
            project='df',
            task_id='2085',
            question='Which port?',
            escalation_id='esc-9',
        )

        payload = format_copy_payload(item)

        assert 'Which port?' in payload
        assert '2085' in payload
        assert 'esc-9' in payload
        assert 'df' in payload
        assert 'dec-1' in payload

    def test_session_item_payload_contains_question_and_slug(self):
        from cockpit.panes.decision_queue import format_copy_payload

        item = _make_queue_item(
            key='session:my-slug',
            kind='session',
            decision_id=None,
            question='Which host?',
            session_slug='my-slug',
        )

        payload = format_copy_payload(item)

        assert 'Which host?' in payload
        assert 'my-slug' in payload

    def test_none_ids_render_placeholder_not_literal_none(self):
        """Fail-soft (PRD §2): task_id=None/escalation_id=None must degrade
        to a placeholder, never the literal string 'None'."""
        from cockpit.panes.decision_queue import format_copy_payload

        item = _make_queue_item(task_id=None, escalation_id=None)

        payload = format_copy_payload(item)

        assert 'None' not in payload
        assert '(none)' in payload

    def test_long_question_is_capped_for_clipboard_safety(self):
        """Some terminals silently DROP (rather than truncate) an
        over-long OSC 52 clipboard write, so an unbounded question could
        otherwise land on the clipboard as nothing at all with no
        operator-visible feedback (task 2517 amendment: reviewer_comprehensive
        robustness suggestion). Only the OSC 52 leg needs that cap, but the
        payload is formatted once for both legs, so it is unconditional here
        -- see _cap_for_clipboard's comment (task 5448)."""
        from cockpit.panes.decision_queue import _COPY_QUESTION_MAX_CHARS, format_copy_payload

        long_question = 'x' * (_COPY_QUESTION_MAX_CHARS + 500)
        item = _make_queue_item(question=long_question)

        payload = format_copy_payload(item)

        assert long_question not in payload
        assert payload.count('x') <= _COPY_QUESTION_MAX_CHARS
        assert '…' in payload

    def test_short_question_is_unaffected_by_the_clipboard_cap(self):
        """A realistic short question passes through untouched -- the cap
        is purely defensive against pathological input, not a general
        truncation of every question."""
        from cockpit.panes.decision_queue import format_copy_payload

        item = _make_queue_item(question='Which port do we bind?')

        payload = format_copy_payload(item)

        assert 'question: Which port do we bind?' in payload
        assert '…' not in payload


class TestOrderQueue:
    def test_includes_only_open_decisions_and_awaiting_sessions(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        open_decision = _make_decision(id='dec-open', state=dr.DecisionState.OPEN)
        dropped_decision = _make_decision(id='dec-dropped', state=dr.DecisionState.DROPPED)
        answered_decision = _make_decision(id='dec-answered', state=dr.DecisionState.ANSWERED)
        awaiting_session = _make_session(session_slug='awaiting-1', status=session_records.Status.AWAITING_INPUT)
        running_session = _make_session(session_slug='running-1', status=session_records.Status.RUNNING)

        items = order_queue(
            [open_decision, dropped_decision, answered_decision],
            [awaiting_session, running_session],
            Priorities.default(),
            _NOW,
        )

        assert len(items) == 2
        assert {item.decision_id for item in items if item.kind == 'decision'} == {'dec-open'}
        session_items = [item for item in items if item.kind == 'session']
        assert len(session_items) == 1

    def test_returns_queue_item_instances(self):
        from cockpit.panes.decision_queue import QueueItem, order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(state=dr.DecisionState.OPEN)

        items = order_queue([decision], [], Priorities.default(), _NOW)

        assert len(items) == 1
        assert isinstance(items[0], QueueItem)

    def test_higher_manual_boost_decision_precedes_lower(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        low = _make_decision(id='dec-low', manual_boost=0)
        high = _make_decision(id='dec-high', manual_boost=5)

        items = order_queue([low, high], [], Priorities.default(), _NOW)

        assert [item.decision_id for item in items] == ['dec-high', 'dec-low']

    def test_pure_deterministic_across_calls(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decisions = [
            _make_decision(id='dec-a', manual_boost=1),
            _make_decision(id='dec-b', manual_boost=3),
        ]
        sessions = [_make_session(session_slug='s-1', status=session_records.Status.AWAITING_INPUT)]

        first = order_queue(decisions, sessions, Priorities.default(), _NOW)
        second = order_queue(decisions, sessions, Priorities.default(), _NOW)

        assert [item.key for item in first] == [item.key for item in second]
        assert [item.score for item in first] == [item.score for item in second]

    def test_session_item_target_resolved_from_own_display(self):
        from cockpit.backends import DisplayTarget
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        display = session_records.Display(kind='wm', wm_title='unblock:df#2085 slug')
        session = _make_session(
            session_slug='awaiting-1', status=session_records.Status.AWAITING_INPUT, display=display
        )

        items = order_queue([], [session], Priorities.default(), _NOW)

        assert len(items) == 1
        assert items[0].target == DisplayTarget(kind='wm', wm_title='unblock:df#2085 slug')

    def test_session_item_target_carries_the_t3_thread_and_environment(self):
        from cockpit.backends import DisplayTarget
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        display = session_records.Display(
            kind='t3', wm_title='unblock:df#7489 t', t3_thread_id='th-1', t3_environment_id='env-1'
        )
        session = _make_session(
            session_slug='awaiting-t3', status=session_records.Status.AWAITING_INPUT, display=display
        )

        items = order_queue([], [session], Priorities.default(), _NOW)

        assert len(items) == 1
        assert items[0].target == DisplayTarget(
            kind='t3', wm_title='unblock:df#7489 t', t3_thread_id='th-1', t3_environment_id='env-1'
        )

    def test_decision_item_target_carries_the_linked_t3_thread_and_environment(self):
        from cockpit.backends import DisplayTarget
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        display = session_records.Display(
            kind='t3', wm_title='unblock:df#7489 t', t3_thread_id='th-1', t3_environment_id='env-1'
        )
        linked_session = _make_session(
            session_slug='linked-t3', status=session_records.Status.RUNNING, display=display
        )
        decision = _make_decision(session_id='linked-t3', state=dr.DecisionState.OPEN)

        items = order_queue([decision], [linked_session], Priorities.default(), _NOW)

        assert len(items) == 1
        assert items[0].target == DisplayTarget(
            kind='t3', wm_title='unblock:df#7489 t', t3_thread_id='th-1', t3_environment_id='env-1'
        )

    def test_decision_item_target_resolved_from_linked_session_display(self):
        from cockpit.backends import DisplayTarget
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        display = session_records.Display(kind='tmux', tmux_target='fleet-df:3')
        linked_session = _make_session(
            session_slug='linked-1', status=session_records.Status.RUNNING, display=display
        )
        decision = _make_decision(session_id='linked-1', state=dr.DecisionState.OPEN)

        items = order_queue([decision], [linked_session], Priorities.default(), _NOW)

        assert len(items) == 1
        assert items[0].target == DisplayTarget(kind='tmux', tmux_target='fleet-df:3')

    def test_decision_item_target_none_when_session_unresolvable(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(session_id='no-such-session', state=dr.DecisionState.OPEN)

        items = order_queue([decision], [], Priorities.default(), _NOW)

        assert len(items) == 1
        assert items[0].target is None

    def test_decision_item_target_none_when_no_session_id(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(session_id=None, state=dr.DecisionState.OPEN)

        items = order_queue([decision], [], Priorities.default(), _NOW)

        assert items[0].target is None

    def test_boosts_overlay_can_flip_order(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        low = _make_decision(id='dec-low', manual_boost=0)
        high = _make_decision(id='dec-high', manual_boost=0)

        baseline = order_queue([low, high], [], Priorities.default(), _NOW)
        assert [item.decision_id for item in baseline] == ['dec-high', 'dec-low']

        boosted = order_queue(
            [low, high], [], Priorities.default(), _NOW, boosts={'decision:dec-low': 10}
        )

        assert boosted[0].decision_id == 'dec-low'

    def test_deferred_overlay_resets_effective_age(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        older = _make_decision(id='dec-older', filed_at='2020-01-01T00:00:00+00:00')
        newer = _make_decision(id='dec-newer', filed_at=_NOW.isoformat())

        baseline = order_queue([older, newer], [], Priorities.default(), _NOW)
        assert baseline[0].decision_id == 'dec-older'

        deferred = order_queue(
            [older, newer],
            [],
            Priorities.default(),
            _NOW,
            deferred={'decision:dec-older': _NOW},
        )

        assert deferred[0].decision_id == 'dec-newer'

    def test_escalation_id_populated_from_backing_record_for_both_kinds(self):
        """USER-OBSERVABLE SIGNAL (task 2517): the copy affordance needs the
        escalation id on QueueItem for both a decision row and an
        awaiting-input session row -- and a record with no escalation_id
        must degrade to None rather than a missing attribute."""
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(id='dec-1', state=dr.DecisionState.OPEN, escalation_id='esc-9')
        no_escalation = _make_decision(
            id='dec-2', state=dr.DecisionState.OPEN, escalation_id=None
        )
        session = _make_session(
            session_slug='awaiting-1', status=session_records.Status.AWAITING_INPUT, escalation_id='esc-7'
        )

        items = order_queue(
            [decision, no_escalation], [session], Priorities.default(), _NOW
        )

        by_key = {item.key: item for item in items}
        assert by_key['decision:dec-1'].escalation_id == 'esc-9'
        assert by_key['session:awaiting-1'].escalation_id == 'esc-7'
        assert by_key['decision:dec-2'].escalation_id is None

    def test_fresh_critical_decision_outranks_week_old_content_less_session(self):
        """USER-OBSERVABLE SIGNAL (F7): a freshly-filed critical ask ranks at
        the top of the queue -- a week-old idle awaiting-input session (no
        question, so content-less) must not outrank it on age alone."""
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(
            id='dec-critical',
            severity='critical',
            state=dr.DecisionState.OPEN,
            filed_at=_NOW.isoformat(),
        )
        stale_session = _make_session(
            session_slug='stale-1',
            status=session_records.Status.AWAITING_INPUT,
            question=None,
            start_ts=(_NOW - timedelta(days=8)).isoformat(),
        )

        items = order_queue([decision], [stale_session], Priorities.default(), _NOW)

        assert items[0].kind == 'decision'
        assert items[0].decision_id == 'dec-critical'

    def test_fresh_blocking_decision_outranks_week_old_content_less_session(self):
        """Same as above with severity='blocking' -- the realistic, non-critical
        escalate_blocker default (fix 2) also outranks a stale content-less session."""
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(
            id='dec-blocking',
            severity='blocking',
            state=dr.DecisionState.OPEN,
            filed_at=_NOW.isoformat(),
        )
        stale_session = _make_session(
            session_slug='stale-1',
            status=session_records.Status.AWAITING_INPUT,
            question=None,
            start_ts=(_NOW - timedelta(days=8)).isoformat(),
        )

        items = order_queue([decision], [stale_session], Priorities.default(), _NOW)

        assert items[0].kind == 'decision'
        assert items[0].decision_id == 'dec-blocking'


class TestKnownProjectRoots:
    def test_distinct_nonempty_cwds_deduped_and_sorted(self):
        from cockpit.panes.decision_queue import known_project_roots

        sessions = [
            _make_session(session_slug='s-1', cwd='/home/leo/src/dark-factory'),
            _make_session(session_slug='s-2', cwd='/home/leo/src/other-project'),
            _make_session(session_slug='s-3', cwd='/home/leo/src/dark-factory'),
        ]

        roots = known_project_roots(sessions, [])

        assert roots == ['/home/leo/src/dark-factory', '/home/leo/src/other-project']

    def test_unions_with_extra_roots(self):
        from cockpit.panes.decision_queue import known_project_roots

        sessions = [_make_session(session_slug='s-1', cwd='/home/leo/src/dark-factory')]

        roots = known_project_roots(sessions, ['/home/leo/src/extra-project'])

        assert roots == ['/home/leo/src/dark-factory', '/home/leo/src/extra-project']

    def test_empty_records_returns_extras_alone(self):
        from cockpit.panes.decision_queue import known_project_roots

        roots = known_project_roots([], ['/home/leo/src/extra-project'])

        assert roots == ['/home/leo/src/extra-project']

    def test_empty_records_and_no_extras_returns_empty_list(self):
        from cockpit.panes.decision_queue import known_project_roots

        assert known_project_roots([], []) == []

    def test_empty_cwd_records_excluded_and_never_raise(self):
        from cockpit.panes.decision_queue import known_project_roots

        sessions = [
            _make_session(session_slug='s-1', cwd=''),
            _make_session(session_slug='s-2', cwd='/home/leo/src/dark-factory'),
        ]

        roots = known_project_roots(sessions, [])

        assert roots == ['/home/leo/src/dark-factory']

    def test_duplicate_extra_deduped_against_records(self):
        from cockpit.panes.decision_queue import known_project_roots

        sessions = [_make_session(session_slug='s-1', cwd='/home/leo/src/dark-factory')]

        roots = known_project_roots(sessions, ['/home/leo/src/dark-factory'])

        assert roots == ['/home/leo/src/dark-factory']


class TestQueueItemSessionSlug:
    """QueueItem.session_slug -- carried from the SessionRecord order_queue
    already holds, so it is asserted on order_queue's own output rather than
    on a hand-built item."""

    def test_order_queue_carries_the_slug_on_a_session_item_and_none_on_a_decision(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(id='dec-1', state=dr.DecisionState.OPEN)
        sessions = [_make_session(session_slug='awaiting-1', status=session_records.Status.AWAITING_INPUT)]

        items = order_queue([decision], sessions, Priorities.default(), _NOW)

        by_kind = {item.kind: item for item in items}
        assert by_kind['session'].session_slug == 'awaiting-1'
        assert by_kind['decision'].session_slug is None


class TestResolveTargetLinksThroughRecordSlug:
    """A decision focuses the session its filer's record_slug names (task 4237).

    session_id is the filer's provenance label -- in production a watcher's
    lease token, never a registry key -- so it resolves only as a fallback.
    """

    _WATCHER_SLUG = 'session-dark-factory-sess-watcher'
    _LEASE_TOKEN = 'watcher-df-1348600'

    def _sessions(self, *sessions: session_records.SessionRecord) -> dict[str, session_records.SessionRecord]:
        return {session.session_slug: session for session in sessions}

    def _watcher(self, **overrides) -> session_records.SessionRecord:
        display = session_records.Display(kind='wm', wm_title='escalation-watcher df')
        return _make_session(
            **{'session_slug': self._WATCHER_SLUG, 'display': display, **overrides}
        )

    def test_record_slug_resolves_to_that_sessions_display(self):
        from cockpit.backends import DisplayTarget
        from cockpit.panes.decision_queue import resolve_target

        decision = _make_decision(session_id=self._LEASE_TOKEN, record_slug=self._WATCHER_SLUG)

        target = resolve_target(decision, self._sessions(self._watcher()))

        assert target == DisplayTarget(kind='wm', wm_title='escalation-watcher df')

    def test_record_slug_wins_over_a_session_id_naming_another_known_session(self):
        from cockpit.backends import DisplayTarget
        from cockpit.panes.decision_queue import resolve_target

        other = _make_session(
            session_slug='other-session',
            display=session_records.Display(kind='tmux', tmux_target='fleet-df:9'),
        )
        decision = _make_decision(session_id='other-session', record_slug=self._WATCHER_SLUG)

        target = resolve_target(decision, self._sessions(self._watcher(), other))

        assert target == DisplayTarget(kind='wm', wm_title='escalation-watcher df')

    def test_a_lease_token_session_id_without_record_slug_stays_unresolved(self):
        from cockpit.panes.decision_queue import resolve_target

        decision = _make_decision(session_id=self._LEASE_TOKEN, record_slug='')

        assert resolve_target(decision, self._sessions(self._watcher())) is None

    def test_both_blank_is_unresolved(self):
        from cockpit.panes.decision_queue import resolve_target

        decision = _make_decision(session_id=None, record_slug='')

        assert resolve_target(decision, self._sessions(self._watcher())) is None

    def test_a_linked_session_without_a_display_is_unresolved(self):
        from cockpit.panes.decision_queue import resolve_target

        decision = _make_decision(record_slug=self._WATCHER_SLUG)

        assert resolve_target(decision, self._sessions(self._watcher(display=None))) is None

    def test_order_queue_gives_a_record_slug_decision_a_focus_target(self):
        from cockpit.panes.decision_queue import order_queue
        from cockpit.priority import Priorities

        decision = _make_decision(
            session_id=self._LEASE_TOKEN,
            record_slug=self._WATCHER_SLUG,
            state=dr.DecisionState.OPEN,
        )

        [item] = order_queue([decision], [self._watcher()], Priorities.default(), _NOW)

        assert item.target is not None
