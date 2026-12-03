"""Tests for :mod:`fused_memory.topic_slug` — the ONE topic namespace
(task 3198, leaf ε of ``docs/prds/memory-metadata-vocabulary.md``).

PRD D4 makes ``metadata.topic`` and ``ProceduralTopicCluster.topic_id`` a
single namespace with a single regex.  INV-5 says a shared rule gets ONE
home that both consumers import — never two copies kept in sync by prose.
These tests pin that mechanically: the leaf exists, it is import-light,
and both consumers validate through the *same objects*.
"""

import re
import subprocess
import sys

import pytest
from df_pytest_child_env import workspace_child_env

from fused_memory.config.schema import _default_topic_guard_clusters
from fused_memory.topic_slug import (
    TOPIC_SLUG_MAX_LEN,
    TOPIC_SLUG_RE,
    derive_topic_slug,
    is_valid_topic_slug,
)

pytestmark = pytest.mark.medium

#: Accept/reject table shared by the leaf-module tests and the
#: one-namespace-one-verdict closure test (D4).  Kept as a single table so
#: the two consumers are provably checked against the SAME cases rather
#: than against two tables that could drift apart.
_SLUG_CASES: list[tuple[str, bool, str]] = [
    ('a', True, 'single char'),
    ('a-good-slug', True, 'canonical shape'),
    ('x1-2y', True, 'digits are legal inside segments'),
    ('a' * TOPIC_SLUG_MAX_LEN, True, 'exactly at the cap'),
    ('bad_slug', False, 'snake_case — the shape 98 of 352 live topics have'),
    ('Bad-Slug', False, 'uppercase'),
    ('bad topic-slug', False, 'embedded space'),
    ('good-slug\nevil', False, r'trailing newline — the \Z-not-$ case'),
    ('-lead', False, 'leading separator'),
    ('trail-', False, 'trailing separator'),
    ('double--hyphen', False, 'doubled separator'),
    ('', False, 'empty'),
    ('a' * (TOPIC_SLUG_MAX_LEN + 1), False, 'over the length cap'),
]


class TestTopicSlugLeafModule:
    """The leaf module's surface: two constants and one predicate."""

    def test_exposes_the_regex_and_the_cap(self):
        assert isinstance(TOPIC_SLUG_RE, re.Pattern)
        assert TOPIC_SLUG_MAX_LEN == 100

    def test_accepts_every_seeded_topic_cluster_id(self):
        """PRD §10's one hard requirement, re-pinned on the config side.

        The seeded ids are IMPORTED, never hand-copied — D4 makes cluster
        ids and ``metadata.topic`` one namespace, so a predicate that
        rejected a seeded id would split the namespace it exists to unify
        (and, once step-4 lands, would make the shipped default config
        unloadable).
        """
        clusters = _default_topic_guard_clusters()
        # Was 4 after b536ae972c retired both eval-worktree clusters
        # (`eval-worktree-plan-tools-missing`, `eval-worktree-venv-shadowing`)
        # from the seed, their gate tasks 2841/2844 being done; 5 since task
        # 3862 seeded `npx-pyright-eacces-agent-sandbox`. The count is a
        # canary, not the contract — the slug check below is. Re-verified: all
        # five remaining ids are valid slugs.
        assert len(clusters) == 5, 'seeded cluster set changed — re-verify the slug rule'
        for cluster in clusters:
            assert is_valid_topic_slug(cluster.topic_id), (
                f'seeded cluster id {cluster.topic_id!r} must be a valid topic slug'
            )

    @pytest.mark.parametrize(('value', 'expected', 'why'), _SLUG_CASES)
    def test_predicate_verdicts(self, value, expected, why):
        assert is_valid_topic_slug(value) is expected, f'{value!r}: {why}'

    def test_predicate_returns_bool_not_a_match_object(self):
        """``is True``/``is False`` above only means anything if it is a bool.

        A naive ``return TOPIC_SLUG_RE.match(value)`` would be truthy and
        would satisfy an ``assert is_valid_topic_slug(x)`` — but it is a
        ``re.Match``, not a verdict, and pydantic/JSON consumers would
        choke on it.
        """
        assert is_valid_topic_slug('a-good-slug') is True
        assert is_valid_topic_slug('bad_slug') is False

    def test_predicate_rejects_non_strings_without_raising(self):
        """It takes ``object`` — a non-str value is a verdict, not a crash.

        The config-side validator and the metadata validator both hand it
        untrusted values; ``TOPIC_SLUG_RE.match(None)`` would raise
        ``TypeError`` and turn a rejection into a stack trace.
        """
        for value in (None, 1, 1.5, True, b'a-good-slug', ['a-good-slug']):
            assert is_valid_topic_slug(value) is False

    def test_cap_is_applied_by_length_not_by_the_regex(self):
        """The over-length case must prove the LENGTH check, not the regex.

        Mirrors the tautology note at ``test_memory_metadata.py:101``: the
        regex ACCEPTS the over-length value, so if the predicate only
        consulted the regex the ``'a' * (MAX + 1)`` case above would pass
        for the wrong reason and deleting the length clause would go
        unnoticed.
        """
        over = 'a' * (TOPIC_SLUG_MAX_LEN + 1)
        assert TOPIC_SLUG_RE.match(over), 'the regex alone must NOT reject it'
        assert is_valid_topic_slug(over) is False

    def test_module_is_import_light(self):
        """The whole point of the extraction: stdlib-only, no cycle, no mem0.

        Probed in a FRESH interpreter, because this test process has
        already imported ``fused_memory.memory_metadata`` (and therefore
        ``mem0``) via the module-level imports above — an in-process
        ``sys.modules`` check would pass vacuously.

        If this fails, someone re-inlined a ``fused_memory`` import into
        the leaf and the config side is back on the measured
        ``ImportError: cannot import name 'FusedMemoryConfig'`` cycle.
        """
        probe = (
            'import sys; import fused_memory.topic_slug as t; '
            "assert 'mem0' not in sys.modules, sorted(k for k in sys.modules if 'mem0' in k); "
            "assert 'fused_memory.config.schema' not in sys.modules; "
            "assert 'fused_memory.memory_metadata' not in sys.modules; "
            'assert t.TOPIC_SLUG_MAX_LEN == 100; '
            # The fold (task 4878) lives here too now, and must not have
            # dragged an import in with it: it needs nothing beyond ``re``.
            # Exercising it in the SAME fresh interpreter proves the
            # stdlib-only claim covers the whole surface, not just the
            # constants that predate it.
            "assert t.derive_topic_slug('mem0_tombstone_coverage') == 'mem0-tombstone-coverage'"
        )
        result = subprocess.run(
            [sys.executable, '-c', probe],
            capture_output=True, text=True, timeout=120, env=workspace_child_env(),
        )
        assert result.returncode == 0, result.stderr


class TestDeriveTopicSlugFold:
    """The FOLD — snake_case -> hyphen-case — promoted here by task 4878.

    It was defined in ``scripts/retro_stamp_topics.py`` when exactly one
    script needed it.  ``scripts/normalize_topic_slugs.py`` (the corpus-wide
    migration) needs the *same* fold, and INV-5 gives a shared rule one
    home — so it moved next to the predicate whose verdict it defers to,
    and both scripts import it.

    The load-bearing property under test is the REFUSAL: a value with no
    honest fold returns ``None``, never a repaired guess.  A migration that
    truncated an over-long topic to the cap, or substituted a placeholder
    for ``'!!!'``, would file records under a topic no human ever chose —
    and, because ``topic`` scopes canonical uniqueness, would do it at a
    key nobody is watching.
    """

    def test_folds_snake_case_to_hyphen_case(self):
        """The motivating case: the shape all 98 non-conforming values have."""
        assert derive_topic_slug('mem0_tombstone_coverage') == 'mem0-tombstone-coverage'

    @pytest.mark.parametrize(
        ('value', 'expected', 'why'),
        [
            ('Mem0_Tombstone_Coverage', 'mem0-tombstone-coverage', 'lowercases'),
            ('  padded_topic  ', 'padded-topic', 'strips surrounding whitespace'),
            ('a.b', 'a-b', 'a dot is a separator run'),
            ('a b', 'a-b', 'a space is a separator run'),
            ('a/b', 'a-b', 'a slash is a separator run'),
            ('a___b', 'a-b', 'a RUN collapses to ONE hyphen, not three'),
            ('a-_-b', 'a-b', 'mixed separators still collapse to one'),
            ('_lead_', 'lead', 'edge separators are stripped, not kept'),
            ('--lead--', 'lead', 'edge hyphens are stripped too'),
            ('a1_2b', 'a1-2b', 'digits survive inside segments'),
        ],
    )
    def test_fold_table(self, value, expected, why):
        assert derive_topic_slug(value) == expected, f'{value!r}: {why}'

    def test_conforming_value_is_returned_unchanged(self):
        """Idempotence: folding an already-good slug is a no-op.

        This is what makes a second migration run cost zero writes rather
        than zero net effect.
        """
        for value in ('a', 'a-good-slug', 'x1-2y'):
            assert derive_topic_slug(value) == value

    def test_fold_output_is_always_accepted_by_the_predicate(self):
        """Whatever comes back is a slug ε accepts — the two are wired.

        The fold does not get its own opinion about validity; it defers to
        :func:`is_valid_topic_slug`, which is where the cap lives.
        """
        for value, _expected, _why in _SLUG_CASES:
            folded = derive_topic_slug(value)
            if folded is not None:
                assert is_valid_topic_slug(folded) is True, value

    def test_non_str_is_none_not_a_crash(self):
        """Matches the predicate's "non-str is a verdict" convention.

        Both are handed untrusted values straight off live records.
        """
        for value in (None, 1, 1.5, True, b'a_slug', ['a_slug'], {'topic': 'a'}):
            assert derive_topic_slug(value) is None

    def test_unfoldable_value_is_none_not_a_placeholder(self):
        """``'!!!'`` folds to empty — report it, do not name it.

        Deliberately NOT ``memory_eval_retrieval_probe._slugify``, which
        falls back to ``'unnamed-topic'``.  That is right for naming
        derivation candidates for human review and wrong for writing a
        validated vocabulary key to the corpus.
        """
        for value in ('!!!', '', '   ', '---', '___'):
            assert derive_topic_slug(value) is None, value

    def test_over_long_value_is_none_not_truncated(self):
        """The cap refuses; it never repairs by truncation.

        Truncating would produce a slug that PASSES the predicate while
        naming a topic no human chose — the silent failure mode this
        function exists to make loud.
        """
        over = 'a' * (TOPIC_SLUG_MAX_LEN + 1)
        assert is_valid_topic_slug(over) is False
        assert derive_topic_slug(over) is None
        assert derive_topic_slug('a' * TOPIC_SLUG_MAX_LEN) == 'a' * TOPIC_SLUG_MAX_LEN

    def test_expansion_over_the_cap_is_refused(self):
        """A fold can GROW a value past the cap; that is still a refusal.

        ``'_' * 60`` interleaved with characters collapses, but a value at
        the cap whose fold adds nothing stays at the cap.  The case that
        matters is one that only exceeds the cap AFTER folding — proving
        the check runs on the RESULT, not on the input.
        """
        source = 'a' * TOPIC_SLUG_MAX_LEN
        assert derive_topic_slug(source) is not None
        assert derive_topic_slug(source + '_b') is None

    def test_is_exported(self):
        """In ``__all__`` — it is part of this leaf's advertised surface."""
        import fused_memory.topic_slug as _leaf

        assert 'derive_topic_slug' in _leaf.__all__


class TestOneNamespaceOneConstant:
    """INV-5: ONE home for the rule, both consumers importing the SAME objects.

    Every assertion here is ``is``, never ``==``. Equality would be
    satisfied by a re-typed copy of the pattern in either consumer — which
    is precisely the drift INV-5 forbids and which prose alone cannot
    prevent. Identity fails the moment someone inlines a second copy.
    """

    def test_memory_metadata_re_exports_the_same_objects(self):
        import fused_memory.memory_metadata as mm
        import fused_memory.topic_slug as ts

        assert mm.TOPIC_SLUG_RE is ts.TOPIC_SLUG_RE
        assert mm.TOPIC_SLUG_MAX_LEN is ts.TOPIC_SLUG_MAX_LEN
        assert mm.is_valid_topic_slug is ts.is_valid_topic_slug

    def test_registry_still_advertises_the_names(self):
        """The re-export is not a silent deprecation.

        ``memory_metadata`` remains the advertised vocabulary home, so the
        names must stay in its ``__all__`` — every existing importer keeps
        working through it.
        """
        import fused_memory.memory_metadata as mm

        for name in ('TOPIC_SLUG_RE', 'TOPIC_SLUG_MAX_LEN', 'is_valid_topic_slug'):
            assert name in mm.__all__

    def test_config_schema_validates_through_the_same_predicate(self):
        import fused_memory.config.schema as schema
        import fused_memory.topic_slug as ts

        assert schema.is_valid_topic_slug is ts.is_valid_topic_slug

    def test_every_seeded_cluster_id_satisfies_the_shared_predicate(self):
        for cluster in _default_topic_guard_clusters():
            assert is_valid_topic_slug(cluster.topic_id)

    @pytest.mark.parametrize(('value', 'expected', 'why'), _SLUG_CASES)
    def test_both_consumers_reach_the_same_verdict(self, value, expected, why):
        """D4's closure property: one namespace, one verdict.

        The memory side (``validate_memory_metadata``'s ``topic`` check) and
        the config side (``ProceduralTopicCluster.topic_id``) are driven
        over the SAME table. If they ever disagree on a single value, the
        namespace has split in two and 3135's auto-seed invariant
        (``cluster.topic_id == canonical.metadata.topic``) becomes
        unsatisfiable for that value.
        """
        import pydantic

        from fused_memory.config.schema import ProceduralTopicCluster
        from fused_memory.memory_metadata import validate_memory_metadata

        memory_codes = {
            v.code
            for v in validate_memory_metadata({'topic': value})
        }
        memory_accepts = 'invalid_topic_slug' not in memory_codes

        try:
            ProceduralTopicCluster(topic_id=value, phrases=['a', 'b'])
            config_accepts = True
        except pydantic.ValidationError:
            config_accepts = False

        assert memory_accepts is expected, f'memory side disagreed on {value!r}: {why}'
        assert config_accepts is expected, f'config side disagreed on {value!r}: {why}'


class TestConfigSchemaImportStaysMem0Free:
    """Regression guard for the measured import cycle (task 3198).

    Reproduced before the fix: a ``config/schema.py`` carrying
    ``from fused_memory.memory_metadata import TOPIC_SLUG_RE`` raises
    ``ImportError: cannot import name 'FusedMemoryConfig' from
    'fused_memory.config.schema'`` — because ``memory_metadata`` imports
    ``backends.mem0_client``, which imports ``config.schema`` at module
    scope.

    Without this guard a future refactor could re-inline that import and
    break config loading for every mem0-less consumer, including
    ``orchestrator/tests/test_reopen_sticks_e2e.py:58``, which imports
    ``FusedMemoryConfig`` with no mem0 SDK present.
    """

    def test_importing_config_schema_pulls_neither_mem0_nor_the_registry(self):
        probe = (
            'import sys; from fused_memory.config.schema import FusedMemoryConfig; '
            "assert 'mem0' not in sys.modules, sorted(k for k in sys.modules if 'mem0' in k); "
            "assert 'fused_memory.memory_metadata' not in sys.modules; "
            'from fused_memory.config.schema import ProceduralTopicCluster as C; '
            "C(topic_id='a-good-slug', phrases=['a', 'b'])"
        )
        result = subprocess.run(
            [sys.executable, '-c', probe],
            capture_output=True, text=True, timeout=120, env=workspace_child_env(),
        )
        assert result.returncode == 0, result.stderr
