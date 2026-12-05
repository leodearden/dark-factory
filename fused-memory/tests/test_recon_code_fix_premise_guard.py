"""Tests for the recon code-fix premise-verification guard.

Mirrors tests/test_task_curator.py's TestCancelledPremiseBlocklistLoader /
TestCancelledPremiseBlocklistMatcher, extended with source_assertions and
live source/test re-verification (verify_premise_refuted).
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.middleware.curator_types import CandidateTask
from fused_memory.utils.safe_yaml import YamlListFileError

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

# ──────────────────────────────────────────────────────────────────────────────
# task-1972 step-03 RED: TestLoadPremiseRegistry
# ──────────────────────────────────────────────────────────────────────────────


class TestLoadPremiseRegistry:
    """Tests for load_premise_registry() and PremiseEntry/SourceAssertion from
    fused_memory.middleware.recon_code_fix_premise_guard.
    """

    def test_load_valid_yaml_returns_entries(self, tmp_path):
        """(a) Valid YAML returns a list of PremiseEntry dataclasses with source_assertions."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            PremiseEntry,
            SourceAssertion,
            load_premise_registry,
        )

        yaml_content = """
- name: test_entry
  reason: A test reason for the premise being refuted
  title_substrings:
    - "entity-summary rebuild"
  description_substrings:
    - "invalid_at filter"
  source_assertions:
    - file: src/fused_memory/services/memory_service.py
      must_contain:
        - "invalid_at"
      must_not_contain: []
"""
        p = tmp_path / "registry.yaml"
        p.write_text(yaml_content, encoding="utf-8")

        entries = load_premise_registry(p)

        assert len(entries) == 1
        e = entries[0]
        assert isinstance(e, PremiseEntry)
        assert e.name == "test_entry"
        assert e.reason == "A test reason for the premise being refuted"
        assert e.title_substrings == ["entity-summary rebuild"]
        assert e.description_substrings == ["invalid_at filter"]
        assert len(e.source_assertions) == 1
        sa = e.source_assertions[0]
        assert isinstance(sa, SourceAssertion)
        assert sa.file == "src/fused_memory/services/memory_service.py"
        assert sa.must_contain == ["invalid_at"]
        assert sa.must_not_contain == []

    def test_load_missing_path_raises(self, tmp_path):
        """(b) A missing file raises YamlListFileError naming the path."""
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry

        missing = tmp_path / "does_not_exist.yaml"
        with pytest.raises(YamlListFileError) as excinfo:
            load_premise_registry(missing)

        assert excinfo.value.path == missing
        assert str(excinfo.value) == f"file not found: {missing}"

    def test_load_malformed_yaml_raises(self, tmp_path):
        """(c) Malformed YAML raises YamlListFileError."""
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("key: [unclosed bracket\n: invalid\n", encoding="utf-8")

        with pytest.raises(YamlListFileError) as excinfo:
            load_premise_registry(bad_yaml)

        assert excinfo.value.path == bad_yaml
        assert "YAML parse error" in str(excinfo.value)

    # task-4483 step-01 RED: undecodable-encoding registry
    def test_load_undecodable_encoding_raises(self, tmp_path):
        """(c2) A file whose bytes are not valid UTF-8 raises YamlListFileError."""
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry

        bad_encoding = tmp_path / "bad_encoding.yaml"
        bad_encoding.write_bytes(b"\xff\xfe- name: x\x00")

        with pytest.raises(YamlListFileError) as excinfo:
            load_premise_registry(bad_encoding)

        assert excinfo.value.path == bad_encoding
        assert str(bad_encoding) in str(excinfo.value)
        assert "UTF-8" in str(excinfo.value)

    def test_load_entry_missing_required_field_skips_and_warns(self, tmp_path, caplog):
        """(d) Entry missing title_substrings is skipped with WARNING; well-formed entries returned."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            PremiseEntry,
            load_premise_registry,
        )

        yaml_content = """
- name: good_entry
  reason: A good entry
  title_substrings:
    - "pattern"
  description_substrings:
    - "description match"
  source_assertions:
    - file: some/file.py
      must_contain: ["token"]
- name: bad_entry
  reason: Missing title_substrings
  description_substrings:
    - "description match"
  source_assertions:
    - file: some/other.py
      must_contain: ["token"]
"""
        p = tmp_path / "mixed.yaml"
        p.write_text(yaml_content, encoding="utf-8")

        with caplog.at_level("WARNING"):
            entries = load_premise_registry(p)

        assert len(entries) == 1
        assert entries[0].name == "good_entry"
        assert isinstance(entries[0], PremiseEntry)

        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) >= 1

    def test_load_entry_with_non_list_source_assertions_skips_and_warns(self, tmp_path, caplog):
        """(d2) Entry whose source_assertions is not a list is skipped with WARNING."""
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry

        yaml_content = """
- name: good_entry
  reason: A good entry
  title_substrings:
    - "pattern"
  description_substrings:
    - "description match"
  source_assertions:
    - file: some/file.py
      must_contain: ["token"]
- name: bad_entry
  reason: source_assertions is a dict, not a list
  title_substrings:
    - "other pattern"
  description_substrings:
    - "other match"
  source_assertions:
    file: some/other.py
"""
        p = tmp_path / "mixed2.yaml"
        p.write_text(yaml_content, encoding="utf-8")

        with caplog.at_level("WARNING"):
            entries = load_premise_registry(p)

        assert len(entries) == 1
        assert entries[0].name == "good_entry"

        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) >= 1

    def test_load_none_path_returns_empty_no_warning(self, caplog):
        """(bonus) path=None returns [] without any warnings."""
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry

        with caplog.at_level("WARNING"):
            entries = load_premise_registry(None)

        assert entries == []
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 0

    def test_load_entry_missing_must_contain_defaults_to_empty_list(self, tmp_path):
        """must_contain/must_not_contain default to [] when omitted from a source_assertion."""
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry

        yaml_content = """
- name: test_entry
  reason: test reason
  title_substrings:
    - "pattern"
  description_substrings:
    - "match"
  source_assertions:
    - file: some/file.py
"""
        p = tmp_path / "defaults.yaml"
        p.write_text(yaml_content, encoding="utf-8")

        entries = load_premise_registry(p)

        assert len(entries) == 1
        sa = entries[0].source_assertions[0]
        assert sa.must_contain == []
        assert sa.must_not_contain == []


# ──────────────────────────────────────────────────────────────────────────────
# task-1972 step-05 RED: TestMatchCandidate
# ──────────────────────────────────────────────────────────────────────────────


class TestMatchCandidate:
    """Tests for match_candidate() from fused_memory.middleware.recon_code_fix_premise_guard.

    Same matching shape as cancelled_premise_blocklist.match_candidate — see
    TestCancelledPremiseBlocklistMatcher in test_task_curator.py.
    """

    def _make_entry(
        self,
        name: str = "test_entry",
        title_subs: list | None = None,
        desc_subs: list | None = None,
        reason: str = "test reason",
        source_assertions: list | None = None,
    ):
        from fused_memory.middleware.recon_code_fix_premise_guard import PremiseEntry
        return PremiseEntry(
            name=name,
            reason=reason,
            title_substrings=title_subs or ["entity-summary rebuild", "invalid_at"],
            description_substrings=desc_subs or ["missing invalid_at filter"],
            source_assertions=source_assertions or [],
        )

    def _make_candidate(self, title: str, description: str = "", details: str = ""):
        return CandidateTask(title=title, description=description, details=details)

    def test_match_all_title_subs_and_one_desc_sub(self):
        """(a) Matches when ALL title_substrings AND at least one description_substring hit."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entry = self._make_entry(
            title_subs=["entity-summary rebuild", "invalid_at"],
            desc_subs=["missing invalid_at filter", "stale entities"],
        )
        candidate = self._make_candidate(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="Rebuild does not check missing invalid_at filter before writing.",
        )
        result = match_candidate(candidate, [entry])
        assert result is entry

    def test_no_match_when_title_substring_missing(self):
        """(b) Returns None when any title_substring is absent."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entry = self._make_entry(
            title_subs=["entity-summary rebuild", "invalid_at"],
            desc_subs=["missing invalid_at filter"],
        )
        # Title has 'invalid_at' but NOT 'entity-summary rebuild'
        candidate = self._make_candidate(
            title="Fix invalid_at handling in memory service",
            description="Includes missing invalid_at filter check.",
        )
        result = match_candidate(candidate, [entry])
        assert result is None

    def test_no_match_when_no_description_substring_hits(self):
        """(c) Returns None when none of description_substrings appear."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entry = self._make_entry(
            title_subs=["entity-summary rebuild", "invalid_at"],
            desc_subs=["missing invalid_at filter", "stale entities"],
        )
        # Title matches but description has neither substring
        candidate = self._make_candidate(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="Completely unrelated description about something else.",
        )
        result = match_candidate(candidate, [entry])
        assert result is None

    def test_no_match_when_entries_empty(self):
        """(d) Returns None when entries list is empty."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        candidate = self._make_candidate(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="Rebuild does not check missing invalid_at filter.",
        )
        result = match_candidate(candidate, [])
        assert result is None

    def test_returns_first_match_in_list_order(self):
        """(e) When multiple entries match, returns the first one."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entry_a = self._make_entry(
            name="entry_a",
            title_subs=["entity-summary rebuild", "invalid_at"],
            desc_subs=["missing invalid_at filter"],
        )
        entry_b = self._make_entry(
            name="entry_b",
            title_subs=["entity-summary rebuild", "invalid_at"],
            desc_subs=["stale entities"],
        )
        # Candidate matches both
        candidate = self._make_candidate(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="missing invalid_at filter causes stale entities to linger.",
        )
        result = match_candidate(candidate, [entry_a, entry_b])
        assert result is entry_a

    def test_case_insensitive_matching(self):
        """Match is case-insensitive for both title and description."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entry = self._make_entry(
            title_subs=["ENTITY-SUMMARY REBUILD", "INVALID_AT"],
            desc_subs=["MISSING INVALID_AT FILTER"],
        )
        candidate = self._make_candidate(
            title="fix entity-summary rebuild missing invalid_at filter",
            description="missing invalid_at filter in the rebuild path.",
        )
        result = match_candidate(candidate, [entry])
        assert result is entry

    def test_desc_substring_can_appear_in_details(self):
        """Description_substrings are matched against description + details combined."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entry = self._make_entry(
            title_subs=["entity-summary rebuild", "invalid_at"],
            desc_subs=["stale entities"],
        )
        # Match is in details, not description
        candidate = self._make_candidate(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="Unrelated description.",
            details="Leaves stale entities visible after tombstoning.",
        )
        result = match_candidate(candidate, [entry])
        assert result is entry


# ──────────────────────────────────────────────────────────────────────────────
# task-1972 step-07 RED: TestVerifyPremiseRefuted
# ──────────────────────────────────────────────────────────────────────────────


class TestVerifyPremiseRefuted:
    """Tests for verify_premise_refuted() from
    fused_memory.middleware.recon_code_fix_premise_guard.

    source_root is a tmp_path standing in for the curator's source root;
    each SourceAssertion.file is relative to it.
    """

    def _make_entry(self, source_assertions):
        from fused_memory.middleware.recon_code_fix_premise_guard import PremiseEntry
        return PremiseEntry(
            name="test_entry",
            reason="test reason",
            title_substrings=["irrelevant"],
            description_substrings=["irrelevant"],
            source_assertions=source_assertions,
        )

    def test_true_when_single_assertion_holds(self, tmp_path):
        """(a) True when the only assertion's must_contain/must_not_contain both hold."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        target = tmp_path / "memory_service.py"
        target.write_text("def rebuild():\n    filter_by(invalid_at=None)\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(
                file="memory_service.py",
                must_contain=["invalid_at"],
                must_not_contain=["deprecated_marker"],
            )
        ])

        assert verify_premise_refuted(entry, tmp_path) is True

    def test_false_when_must_contain_token_absent(self, tmp_path):
        """(b) False when a must_contain token is absent from the cited file."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        target = tmp_path / "memory_service.py"
        target.write_text("def rebuild():\n    pass\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="memory_service.py", must_contain=["invalid_at"], must_not_contain=[])
        ])

        assert verify_premise_refuted(entry, tmp_path) is False

    def test_false_when_must_not_contain_token_present(self, tmp_path):
        """(c) False when a must_not_contain token IS present in the cited file."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        target = tmp_path / "recon_report.py"
        target.write_text("description: str = Field(max_length=500)\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="recon_report.py", must_contain=[], must_not_contain=["max_length"])
        ])

        assert verify_premise_refuted(entry, tmp_path) is False

    def test_false_when_cited_file_missing(self, tmp_path):
        """(d) Fail-open: False when the cited file does not exist under source_root."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        entry = self._make_entry([
            SourceAssertion(file="does_not_exist.py", must_contain=["token"], must_not_contain=[])
        ])

        assert verify_premise_refuted(entry, tmp_path) is False

    def test_false_when_any_one_of_multiple_assertions_fails(self, tmp_path):
        """(e) AND semantics: one failing assertion among several makes the whole entry False."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        good = tmp_path / "good.py"
        good.write_text("has_token = True\n", encoding="utf-8")
        bad = tmp_path / "bad.py"
        bad.write_text("nothing relevant here\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="good.py", must_contain=["has_token"], must_not_contain=[]),
            SourceAssertion(file="bad.py", must_contain=["missing_token"], must_not_contain=[]),
        ])

        assert verify_premise_refuted(entry, tmp_path) is False

    def test_true_when_all_of_multiple_assertions_hold(self, tmp_path):
        """(f) True only when ALL assertions across multiple files hold."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        a = tmp_path / "a.py"
        a.write_text("alpha_token\n", encoding="utf-8")
        b = tmp_path / "b.py"
        b.write_text("beta_token\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="a.py", must_contain=["alpha_token"], must_not_contain=["forbidden"]),
            SourceAssertion(file="b.py", must_contain=["beta_token"], must_not_contain=["forbidden"]),
        ])

        assert verify_premise_refuted(entry, tmp_path) is True

    def test_reads_file_fresh_not_cached(self, tmp_path):
        """(g) Self-correcting: re-reads the file fresh each call, no caching across calls."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            verify_premise_refuted,
        )

        target = tmp_path / "memory_service.py"
        target.write_text("no marker here\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="memory_service.py", must_contain=["invalid_at"], must_not_contain=[])
        ])

        assert verify_premise_refuted(entry, tmp_path) is False

        # Premise becomes refuted once the source is edited to add the marker —
        # proves there is no stale caching between calls.
        target.write_text("invalid_at filter added\n", encoding="utf-8")
        assert verify_premise_refuted(entry, tmp_path) is True

    def test_true_when_no_assertions_at_all(self, tmp_path):
        """(bonus) Vacuously True when source_assertions is an empty list (ALL of none holds)."""
        from fused_memory.middleware.recon_code_fix_premise_guard import verify_premise_refuted

        entry = self._make_entry([])

        assert verify_premise_refuted(entry, tmp_path) is True


# ──────────────────────────────────────────────────────────────────────────────
# task-1972 step-09 RED: TestPremiseRefutedEntry
# ──────────────────────────────────────────────────────────────────────────────


class TestPremiseRefutedEntry:
    """Tests for premise_refuted_entry() from
    fused_memory.middleware.recon_code_fix_premise_guard.

    premise_refuted_entry composes match_candidate + verify_premise_refuted:
    a candidate is only ever dropped when BOTH the textual match hits AND the
    live source still refutes the premise.
    """

    def _make_entry(self, source_assertions):
        from fused_memory.middleware.recon_code_fix_premise_guard import PremiseEntry
        return PremiseEntry(
            name="test_entry",
            reason="test reason",
            title_substrings=["entity-summary rebuild", "invalid_at"],
            description_substrings=["missing invalid_at filter"],
            source_assertions=source_assertions,
        )

    def _make_candidate(self, title: str, description: str = "", details: str = ""):
        return CandidateTask(title=title, description=description, details=details)

    def _matching_candidate(self):
        return self._make_candidate(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="Rebuild does not check missing invalid_at filter before writing.",
        )

    def test_returns_entry_when_match_and_refuted(self, tmp_path):
        """(a) Returns the entry when match_candidate hits AND verify_premise_refuted is True."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            premise_refuted_entry,
        )

        target = tmp_path / "memory_service.py"
        target.write_text("filter_by(invalid_at=None)\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="memory_service.py", must_contain=["invalid_at"], must_not_contain=[])
        ])

        result = premise_refuted_entry(self._matching_candidate(), [entry], tmp_path)
        assert result is entry

    def test_returns_none_when_match_but_source_no_longer_refutes(self, tmp_path):
        """(b) Self-correcting case: candidate matches textually, but the fixture no longer
        refutes the premise (e.g. the must_contain token has since been removed) -> None.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            premise_refuted_entry,
        )

        target = tmp_path / "memory_service.py"
        target.write_text("no marker in this version anymore\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="memory_service.py", must_contain=["invalid_at"], must_not_contain=[])
        ])

        result = premise_refuted_entry(self._matching_candidate(), [entry], tmp_path)
        assert result is None

    def test_returns_none_when_no_textual_match_even_if_source_would_hold(self, tmp_path):
        """(c) Returns None when there is no textual match, even though source_assertions
        would hold if checked (match_candidate short-circuits first).
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            SourceAssertion,
            premise_refuted_entry,
        )

        target = tmp_path / "memory_service.py"
        target.write_text("filter_by(invalid_at=None)\n", encoding="utf-8")

        entry = self._make_entry([
            SourceAssertion(file="memory_service.py", must_contain=["invalid_at"], must_not_contain=[])
        ])

        unrelated_candidate = self._make_candidate(
            title="Completely unrelated task about something else entirely",
            description="Nothing to do with entity summaries or invalid_at.",
        )

        result = premise_refuted_entry(unrelated_candidate, [entry], tmp_path)
        assert result is None

    def test_returns_none_for_empty_entries(self, tmp_path):
        """(d) Returns None when entries is empty."""
        from fused_memory.middleware.recon_code_fix_premise_guard import premise_refuted_entry

        result = premise_refuted_entry(self._matching_candidate(), [], tmp_path)
        assert result is None


# ──────────────────────────────────────────────────────────────────────────────
# task-1972 step-15 RED: TestSeedRegistryRealSource
# ──────────────────────────────────────────────────────────────────────────────


class TestSeedRegistryRealSource:
    """Loads the SHIPPED fused-memory/config/recon_code_fix_premise_registry.yaml
    and re-verifies its entries against the real source root the deployed
    curator verifies against (the repo root) — not a tmp_path fixture.

    The COUNT is deliberately not stated here: it lives in exactly one place,
    `test_shipped_registry_has_five_entries`, which reds when the registry grows
    rather than going quietly stale the way a prose count does.

    Confirmed base-branch facts (see task-1972 analysis):
    - fused-memory/src/fused_memory/services/memory_service.py contains "invalid_at".
    - fused-memory/tests/test_stages.py contains
      "test_stage1_flag_marker_fp_key_is_never_consumed_by_stage2".
    - fused-memory/src/fused_memory/server/recon_report.py does NOT contain "max_length".

    Confirmed facts for the fourth entry (task 3023):
    - escalation/src/escalation/queue.py contains "def get_by_task" and
      "_iter_archive_paths" — the archive-inclusive scan that refutes the
      "escalation record was never written" premise.
    - fused-memory/src/fused_memory/reconciliation/prompts/__init__.py contains
      "_GATE_CLOSURE_ARCHIVE_GUIDANCE" and "get_task_escalations" — the shared
      guidance prose naming the disconfirming tool. The literal tool name lives
      HERE, not in the stage modules, because the guidance is a constant
      interpolated into each stage's f-string.
    - fused-memory/src/fused_memory/reconciliation/prompts/stage2.py contains
      "render_escalation_boundary_note(can_escalate=True)" — the guidance is
      wired into the stage that files remediation tasks. It rides along with
      the shared escalation-store boundary note (rendered as a subsection of
      it), so that render call is the wiring token, not the constant name.

    Confirmed facts for the expired_at entry (task 4984):
    - fused-memory/src/fused_memory/backends/graphiti_client.py contains
      "_ALL_VALID_EDGES_MATCH", "def get_valid_edges_for_node" and
      "WHERE e.invalid_at IS NULL", and does NOT contain "e.expired_at IS NULL"
      — the absence being what makes the premise refuted AND self-correcting.
    - fused-memory/src/fused_memory/services/episode_identity.py contains
      "_restore_falsely_superseded_sibling_edges" and "clear_invalid_at=True" —
      the restore hooks an expired_at filter would re-hide the edges of.
    """

    # tests/ -> fused-memory/ -> repo root, the TaskCurator cwd in the deployed unit
    SOURCE_ROOT = Path(__file__).resolve().parents[2]
    REGISTRY_PATH = SOURCE_ROOT / "fused-memory" / "config" / "recon_code_fix_premise_registry.yaml"

    def _load_entries(self):
        from fused_memory.middleware.recon_code_fix_premise_guard import load_premise_registry
        return load_premise_registry(self.REGISTRY_PATH)

    def test_shipped_registry_has_five_entries(self):
        """The registry ships exactly the five confirmed incidents.

        RENAMED as well as retargeted: the old name asserted "four" in prose,
        which a later reader trusts as readily as the assertion itself.
        """
        entries = self._load_entries()
        names = {e.name for e in entries}
        assert len(entries) == 5
        assert names == {
            "entity_summary_rebuild_invalid_at_filter_already_present",
            "valid_edge_query_expired_at_filter_refuted",
            "stage2_flag_query_stage1_flag_marker_forbidden_regression",
            "add_finding_suggested_action_no_max_length_field",
            "deterministic_gate_escalation_record_archived_not_missing",
        }

    def test_esc_1946_15_entity_summary_rebuild_matches_and_is_refuted(self):
        """esc-1946-15: entity-summary rebuild missing invalid_at filter — refuted
        because memory_service.py already applies the filter.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            verify_premise_refuted,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Fix entity-summary rebuild missing invalid_at filter",
            description="Rebuild does not check missing invalid_at filter before writing.",
        )

        entry = match_candidate(candidate, entries)
        assert entry is not None
        assert entry.name == "entity_summary_rebuild_invalid_at_filter_already_present"
        assert verify_premise_refuted(entry, self.SOURCE_ROOT) is True

    def test_esc_1947_17_stage2_flag_query_matches_and_is_refuted(self):
        """esc-1947-17: Stage2 flag-query should also consume stage1_flag_marker —
        refuted because the two marker families are deliberately kept separate
        and pinned by test_stage1_flag_marker_fp_key_is_never_consumed_by_stage2.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            verify_premise_refuted,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Fix Stage2 flag-query missing stage1_flag_marker (schema drift)",
            description=(
                "Stage 2's flag-query does not also match stage1_flag_marker; "
                "treating this as a schema drift bug."
            ),
        )

        entry = match_candidate(candidate, entries)
        assert entry is not None
        assert entry.name == "stage2_flag_query_stage1_flag_marker_forbidden_regression"
        assert verify_premise_refuted(entry, self.SOURCE_ROOT) is True

    def test_esc_1971_34_add_finding_suggested_action_matches_and_is_refuted(self):
        """esc-1971-34: add_finding drops long suggested_action / length
        field-required bug — refuted because there is no Field(max_length=...)
        constraint on those fields in recon_report.py.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            verify_premise_refuted,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Fix add_finding drops long suggested_action values (length field-required bug)",
            description=(
                "add_finding truncates or rejects long suggested_action text due to an "
                "assumed length field-required constraint."
            ),
        )

        entry = match_candidate(candidate, entries)
        assert entry is not None
        assert entry.name == "add_finding_suggested_action_no_max_length_field"
        assert verify_premise_refuted(entry, self.SOURCE_ROOT) is True

    def test_deterministic_gate_escalation_absence_claim_matches_and_is_refuted(self):
        """task 3023: "gate task stamped gate_escalated_at but no escalation record
        exists" — refuted because the record IS written, then ARCHIVED on human
        resolve; the claim comes from a root-only get_pending_escalations probe
        against an archive-inclusive fact.

        This is the recurring false positive filed 16 times across dark_factory
        (2841/2842/2844/2846/2919/2954/2955/2958/2999/3005/3006) and reify
        (5330/5341/5349/5352/5353).
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
            verify_premise_refuted,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title=(
                "Fix DeterministicRunner escalation-write/closure gap for "
                "deterministic gate tasks"
            ),
            description=(
                "Task was marked done and stamped metadata.gate_escalated_at but no "
                "escalation record exists — get_pending_escalations(task_id) returns []."
            ),
        )

        entry = match_candidate(candidate, entries)
        assert entry is not None
        assert entry.name == "deterministic_gate_escalation_record_archived_not_missing"
        assert verify_premise_refuted(entry, self.SOURCE_ROOT) is True
        assert premise_refuted_entry(candidate, entries, self.SOURCE_ROOT) is not None

    # Candidate shared by the over-broad-anchoring guard and its inverse control.
    # The title carries EVERY title anchor ("deterministic", "escalation",
    # "gate") BY CONSTRUCTION — match_candidate requires ALL title_substrings,
    # so without them the candidate would die at the TITLE gate and the
    # description anchor these tests exist to pin would never be exercised.
    _LEGITIMATE_PROPOSAL_TITLE = (
        "Expose an archive-inclusive escalation lookup for deterministic gate tasks"
    )

    def test_legitimate_archive_inclusive_lookup_proposal_is_not_dropped(self):
        """Over-broad-anchoring guard: task 3023's OWN framing must still reach
        the architect.

        The title carries every title anchor by construction (see
        _LEGITIMATE_PROPOSAL_TITLE) — that is precisely what makes the
        DESCRIPTION anchor reachable, so this test rejects on the anchor it
        claims to pin rather than on the title gate. The description mentions
        get_task_escalations and gate_escalated_at but asserts no absence.

        The executable guards are (c) the dataclasses.replace mutation control
        below and (d) test_absence_phrasing_with_same_title_does_match — not
        this docstring. Widening description_substrings to a bare
        "gate_escalated_at" token now FAILS (c) instead of sliding through
        green, which is the regression that let the shipped bug through.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title=self._LEGITIMATE_PROPOSAL_TITLE,
            description=(
                "Add get_task_escalations to the escalation MCP server so an auditor "
                "of a deterministic gate task stamped metadata.gate_escalated_at can "
                "see resolved records that were archived, and point Stage 1 / Stage 2 "
                "at it."
            ),
        )

        # (b) match_candidate localises the rejection to the DESCRIPTION anchor;
        # premise_refuted_entry alone would also be satisfied by a title-gate
        # rejection, which is how the shipped version of this test passed
        # vacuously.
        assert match_candidate(candidate, entries) is None, (
            "A legitimate proposal to ADD the archive-inclusive lookup must not "
            "match any registry entry — only assertion-of-absence claims are refuted."
        )
        assert premise_refuted_entry(candidate, entries, self.SOURCE_ROOT) is None, (
            "A legitimate proposal to ADD the archive-inclusive lookup must not be "
            "dropped by the guard — only assertion-of-absence claims are refuted."
        )

        # (c) MUTATION CONTROL — the assertion whose absence let the shipped bug
        # through. PremiseEntry is a frozen dataclass, so widen ONLY the
        # description anchor in memory and prove the candidate then DOES match.
        # That proves the title gate PASSES for this candidate, i.e. the narrow
        # description anchor is the only thing protecting it.
        entry = next(
            e for e in entries
            if e.name == "deterministic_gate_escalation_record_archived_not_missing"
        )
        widened = dataclasses.replace(entry, description_substrings=["gate_escalated_at"])
        assert match_candidate(candidate, [widened]) is not None, (
            "The candidate must pass the TITLE gate — otherwise this test rejects "
            "on the title, not the description anchor, and the over-broad-anchoring "
            "property it claims to guard is untested."
        )

    def test_absence_phrasing_with_same_title_does_match(self):
        """INVERSE CONTROL — same title, only the absence phrasing flips the outcome.

        Pins the description anchor from the other side: with an identical
        title to the legitimate-proposal case above, adding
        "gate_escalated_at but no escalation record" is sufficient to match the
        entry. The pair together CHARACTERISES the anchor instead of sampling
        one side.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entries = self._load_entries()
        candidate = CandidateTask(
            title=self._LEGITIMATE_PROPOSAL_TITLE,
            description="task stamped gate_escalated_at but no escalation record exists",
        )

        entry = match_candidate(candidate, entries)
        assert entry is not None, (
            "An assertion-of-absence claim must match even when the title is the "
            "same as a legitimate proposal — the description anchor is what separates "
            "them."
        )
        assert entry.name == "deterministic_gate_escalation_record_archived_not_missing"

    _GATE_ESCALATION_ENTRY = "deterministic_gate_escalation_record_archived_not_missing"
    _TASK_8211_TITLE = (
        "Put the AgentFailureKind name into orchestrator agent-failure escalation "
        "reasons so the steward can match its failure-kind guide deterministically"
    )
    _FOLLOWUP_BOILERPLATE = (
        "Follow-up filed by task 6468's implementer during its review-amendment pass "
        "(reviewer_comprehensive suggestion 6, design-coherence). No escalation record "
        "exists for it."
    )

    def _gate_escalation_entry(self, entries):
        return next(e for e in entries if e.name == self._GATE_ESCALATION_ENTRY)

    def test_task_8211_followup_is_not_refuted_as_a_gate_absence_claim(self):
        """Task 8211 was a code task the live guard would have refused (task 10112,
        esc-task-curator-37's go-live watch list).

        "No escalation record exists for it." is agent-followup boilerplate meaning
        the follow-up carries no escalation id, not a claim that a gate's record is
        missing. "deterministic" matched the adverb "deterministically" in its title.
        So the bare "no escalation record exists" anchor became "that no escalation
        record exists"; that description anchor is the real protection. The added
        title anchor "gate" also rejects this title, but only as a weak secondary
        filter: as a substring it matches "investigate", "mitigate", "propagate",
        "delegate" and "aggregate", so it does not make a title name a gate.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title=self._TASK_8211_TITLE,
            description=(
                self._FOLLOWUP_BOILERPLATE
                + " Agent-failure escalations from the orchestrator carry "
                "AgentFailureClass.summary prose; kind.name never reaches the steward."
            ),
        )

        matched = match_candidate(candidate, entries)
        assert matched is None, f"8211 matched {matched.name if matched else None}"
        assert premise_refuted_entry(candidate, entries, self.SOURCE_ROOT) is None

    def test_followup_boilerplate_does_not_satisfy_the_description_anchor(self):
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entries = self._load_entries()
        candidate = CandidateTask(
            title=self._LEGITIMATE_PROPOSAL_TITLE,
            description=self._FOLLOWUP_BOILERPLATE,
        )

        matched = match_candidate(candidate, entries)
        assert matched is None, f"boilerplate matched {matched.name if matched else None}"

        widened = dataclasses.replace(
            self._gate_escalation_entry(entries),
            description_substrings=["no escalation record exists"],
        )
        assert match_candidate(candidate, [widened]) is not None, (
            "the candidate must pass the title gate, so the description anchor "
            "alone is what protects it"
        )

    def test_gate_absence_phrasing_under_a_non_gate_title_does_not_match(self):
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entries = self._load_entries()
        candidate = CandidateTask(
            title=self._TASK_8211_TITLE,
            description="task stamped gate_escalated_at but no escalation record exists",
        )

        matched = match_candidate(candidate, entries)
        assert matched is None, f"non-gate title matched {matched.name if matched else None}"

        widened = dataclasses.replace(
            self._gate_escalation_entry(entries),
            title_substrings=["deterministic", "escalation"],
        )
        assert match_candidate(candidate, [widened]) is not None, (
            "the description must satisfy an anchor, so the title gate alone is "
            "what protects the candidate"
        )

    def test_task_2807_absence_claim_still_matches(self):
        """Recall control: the real recurrence the old bare anchor covered."""
        from fused_memory.middleware.recon_code_fix_premise_guard import match_candidate

        entries = self._load_entries()
        candidate = CandidateTask(
            title=(
                "Investigate DeterministicRunner pure-gate escalation-filing silent "
                "failure — task 2799 stamped gate_escalated_at with no matching "
                "escalation record"
            ),
            description=(
                "get_pending_escalations(level=2) also returned empty. This is a live, "
                "authoritative confirmation (not a memory-search miss) that no "
                "escalation record exists anywhere in the queue for this task."
            ),
        )

        matched = match_candidate(candidate, entries)
        assert matched is not None
        assert matched.name == self._GATE_ESCALATION_ENTRY

    #: The name of the entry the four tests below are about, spelled once.
    _EXPIRED_AT_ENTRY = "valid_edge_query_expired_at_filter_refuted"

    def test_expired_at_validity_filter_claim_matches_and_is_refuted(self):
        """task 4984 / task 3673's 2026-08-29 retraction: a recurring claim asks
        the valid-edge queries to also filter `AND e.expired_at IS NULL`.

        REFUTED because `invalid_at` is the field the restore hooks CLEAR
        (`_restore_superseded_dependency_edges` and
        `_restore_falsely_superseded_sibling_edges` both pass
        `clear_invalid_at=True`), so an expired_at condition would re-hide
        exactly the edges those hooks restore.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
            verify_premise_refuted,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Add missing expired_at validity filter to the valid-edge queries",
            description=(
                "get_valid_edges_for_node returns edges graphiti_core has already "
                "expired; the query should read AND e.expired_at IS NULL alongside "
                "the invalid_at check."
            ),
        )

        entry = match_candidate(candidate, entries)
        assert entry is not None
        assert entry.name == self._EXPIRED_AT_ENTRY
        assert verify_premise_refuted(entry, self.SOURCE_ROOT) is True
        result = premise_refuted_entry(candidate, entries, self.SOURCE_ROOT)
        assert result is not None
        assert result.name == self._EXPIRED_AT_ENTRY

    def test_the_same_claim_phrased_against_the_shared_match_clause_also_matches(self):
        """REGARDLESS OF PHRASING — the task's own wording. The entry covers
        BOTH surfaces the claim is filed against, so it is not pinned to the one
        function name the first phrasing happened to use."""
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            premise_refuted_entry,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="_ALL_VALID_EDGES_MATCH is missing an expired_at condition",
            description=(
                "The shared valid-edge MATCH clause filters only invalid_at. "
                "Every query built on _ALL_VALID_EDGES_MATCH should also exclude "
                "expired edges."
            ),
        )

        result = premise_refuted_entry(candidate, entries, self.SOURCE_ROOT)
        assert result is not None
        assert result.name == self._EXPIRED_AT_ENTRY

    def test_a_proposal_about_the_same_queries_without_the_filter_is_not_dropped(self):
        """Over-broad-anchoring guard, TITLE half: the entry refutes ONE claim
        about these queries, not every proposal that names them.

        Rejected at the TITLE gate — `expired_at` is the single title anchor and
        this candidate carries none — which is exactly why the DESCRIPTION half
        below exists as a separate test rather than being folded in here.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Add paging to get_valid_edges_for_node",
            description=(
                "get_valid_edges_for_node materialises every valid edge of a "
                "high-degree node in one result set; add a LIMIT/OFFSET so the "
                "caller can page through them."
            ),
        )

        assert match_candidate(candidate, entries) is None
        assert premise_refuted_entry(candidate, entries, self.SOURCE_ROOT) is None

    def test_an_unrelated_expired_at_proposal_is_not_dropped(self):
        """Over-broad-anchoring guard, DESCRIPTION half, mirroring
        `test_legitimate_archive_inclusive_lookup_proposal_is_not_dropped`.

        The title carries the single anchor BY CONSTRUCTION, so the rejection is
        localised to the description anchors and cannot pass vacuously on the
        title gate.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Document the expired_at column in the graph schema reference",
            description=(
                "The schema reference lists invalid_at but never mentions the "
                "expired_at column graphiti_core writes; add a row for it."
            ),
        )

        assert match_candidate(candidate, entries) is None
        assert premise_refuted_entry(candidate, entries, self.SOURCE_ROOT) is None

        # MUTATION CONTROL — widen ONLY the description anchors in memory and
        # prove the candidate then DOES match, which proves the TITLE gate
        # passes for it and the description anchors are the only thing
        # protecting it.
        entry = next(e for e in entries if e.name == self._EXPIRED_AT_ENTRY)
        widened = dataclasses.replace(entry, description_substrings=["expired_at"])
        assert match_candidate(candidate, [widened]) is not None, (
            "The candidate must pass the TITLE gate — otherwise this test "
            "rejects on the title and the description anchors it claims to "
            "guard are untested."
        )

    def test_the_same_filter_proposed_for_a_different_query_is_not_dropped(self):
        """Over-broad-anchoring guard, the case a generic description anchor
        would have failed: the SAME claim — add `AND e.expired_at IS NULL` —
        against a query this premise was never refuted against.

        The architect refuted the filter for the VALID-EDGE queries, on evidence
        specific to them (the restore hooks clear `invalid_at`, so an expired_at
        condition would re-hide exactly the edges they restore). That evidence
        says nothing about any other query, so a proposal naming another one has
        to reach a human. An anchor like "expired_at IS NULL" would have dropped
        it — it appears verbatim in this candidate's description.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            match_candidate,
            premise_refuted_entry,
        )

        entries = self._load_entries()
        candidate = CandidateTask(
            title="Add expired_at IS NULL to the episode-fetch query",
            description=(
                "get_episodes returns episodes graphiti_core has expired; the "
                "query should read AND e.expired_at IS NULL. This is the same "
                "expired_at filter, on a different query."
            ),
        )

        assert match_candidate(candidate, entries) is None
        assert premise_refuted_entry(candidate, entries, self.SOURCE_ROOT) is None

    def test_the_entry_self_corrects_once_the_filter_genuinely_lands(self, tmp_path):
        """The registry header's own promise, made executable: a premise stops
        being refuted the moment its evidence changes, with no operator action.

        Mirrors `test_reads_file_fresh_not_cached`'s tmp_path-source technique,
        but over the REAL cited files, so the `must_contain` tokens exercised
        are the shipped ones rather than a fixture's.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import (
            verify_premise_refuted,
        )

        entries = self._load_entries()
        entry = next(e for e in entries if e.name == self._EXPIRED_AT_ENTRY)
        assert verify_premise_refuted(entry, self.SOURCE_ROOT) is True

        for assertion in entry.source_assertions:
            target = tmp_path / assertion.file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.SOURCE_ROOT / assertion.file, target)
        assert verify_premise_refuted(entry, tmp_path) is True, (
            "the copied tree must reproduce the live verdict before it is edited"
        )

        client = tmp_path / "fused-memory/src/fused_memory/backends/graphiti_client.py"
        client.write_text(
            client.read_text(encoding="utf-8")
            + "\n_FUTURE = 'WHERE e.invalid_at IS NULL AND e.expired_at IS NULL'\n",
            encoding="utf-8",
        )

        assert verify_premise_refuted(entry, tmp_path) is False, (
            "once the expired_at filter genuinely lands the claim must stop "
            "being dropped and reach a human again"
        )

    def test_all_five_incidents_via_premise_refuted_entry(self):
        """premise_refuted_entry composes match + verify for every shipped
        incident at once against the real source root — the end-to-end shape
        the curator actually calls.

        The coverage assertion below is derived from the registry rather than
        counted by hand, so a SIXTH entry reds this test until someone writes
        the candidate that proves it drops what it claims to. A count in a test
        name is trusted exactly as readily as the assertion under it.
        """
        from fused_memory.middleware.recon_code_fix_premise_guard import premise_refuted_entry

        entries = self._load_entries()
        cases = [
            (
                CandidateTask(
                    title="Fix entity-summary rebuild missing invalid_at filter",
                    description=(
                        "Rebuild does not check missing invalid_at filter before writing."
                    ),
                ),
                "entity_summary_rebuild_invalid_at_filter_already_present",
            ),
            (
                CandidateTask(
                    title="Fix Stage2 flag-query missing stage1_flag_marker (schema drift)",
                    description=(
                        "Stage 2's flag-query does not also match stage1_flag_marker; "
                        "treating this as a schema drift bug."
                    ),
                ),
                "stage2_flag_query_stage1_flag_marker_forbidden_regression",
            ),
            (
                CandidateTask(
                    title=(
                        "Fix add_finding drops long suggested_action values "
                        "(length field-required bug)"
                    ),
                    description=(
                        "add_finding truncates or rejects long suggested_action text due to "
                        "an assumed length field-required constraint."
                    ),
                ),
                "add_finding_suggested_action_no_max_length_field",
            ),
            (
                CandidateTask(
                    title=(
                        "Fix DeterministicRunner escalation-write/closure gap for "
                        "deterministic gate tasks"
                    ),
                    description=(
                        "Task was marked done and stamped metadata.gate_escalated_at but "
                        "no escalation record exists — get_pending_escalations(task_id) "
                        "returns []."
                    ),
                ),
                "deterministic_gate_escalation_record_archived_not_missing",
            ),
            (
                CandidateTask(
                    title=(
                        "Add missing expired_at validity filter to the "
                        "valid-edge queries"
                    ),
                    description=(
                        "get_valid_edges_for_node returns edges graphiti_core has "
                        "already expired; the query should also exclude them."
                    ),
                ),
                self._EXPIRED_AT_ENTRY,
            ),
        ]

        for candidate, expected_name in cases:
            result = premise_refuted_entry(candidate, entries, self.SOURCE_ROOT)
            assert result is not None, f"expected a premise-refuted drop for {expected_name!r}"
            assert result.name == expected_name

        assert {name for _, name in cases} == {e.name for e in entries}, (
            "every shipped registry entry needs a case here — add the candidate "
            "phrasing that entry is meant to drop rather than relaxing this"
        )
