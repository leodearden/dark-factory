"""Tests for the reviewer-verdict misattribution guard (task 4980).

A reviewer verdict produced for ANOTHER task's change can land in this
task's ``reviews/<role>.json`` slot (cross-task verdict misattachment, as
seen on reify task 5784).  Every existing guard compares a reviewer NAME
against a role NAME, so none can see it.  The guard decides from content
alone: a verdict whose findings cite no file the change under review
touches cannot be about that change.
"""

from __future__ import annotations


def _attr():
    from orchestrator.review_suggestions import attribution
    return attribution


_MODIFY = """\
diff --git a/src/mine.py b/src/mine.py
index 1111111..2222222 100644
--- a/src/mine.py
+++ b/src/mine.py
@@ -1,3 +1,4 @@
 a = 1
+b = 2
 c = 3
 d = 4
"""

_NEW_FILE = """\
diff --git a/src/new.py b/src/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/new.py
@@ -0,0 +1,2 @@
+x = 1
+y = 2
"""

_DELETE = """\
diff --git a/src/gone.py b/src/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/src/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
"""

_RENAME_WITH_EDIT = """\
diff --git a/old.py b/new.py
similarity index 80%
rename from old.py
rename to new.py
index 5555555..6666666 100644
--- a/old.py
+++ b/new.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
 y = 2
"""

_PURE_RENAME = """\
diff --git a/old.py b/new.py
similarity index 100%
rename from old.py
rename to new.py
"""

_NO_PREFIX = """\
diff --git src/x.py src/x.py
index 7777777..8888888 100644
--- src/x.py
+++ src/x.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


class TestChangedFilesFromDiff:
    """changed_files_from_diff(diff_text) — every path the change touches."""

    def test_empty_diff(self):
        """(a) an empty diff touches nothing."""
        assert _attr().changed_files_from_diff('') == frozenset()

    def test_modified_file(self):
        """(b) a modified file is changed."""
        assert _attr().changed_files_from_diff(_MODIFY) == {'src/mine.py'}

    def test_new_file(self):
        """(c) an added file is changed."""
        assert 'src/new.py' in _attr().changed_files_from_diff(_NEW_FILE)

    def test_deleted_file(self):
        """(d) a deleted file is changed, though it has no new side."""
        assert 'src/gone.py' in _attr().changed_files_from_diff(_DELETE)

    def test_rename_with_content_change(self):
        """(e) a rename with an edit changes both its old and new path."""
        changed = _attr().changed_files_from_diff(_RENAME_WITH_EDIT)
        assert {'old.py', 'new.py'} <= changed

    def test_pure_rename(self):
        """(f) a pure rename has no ``+++ b/`` line yet changes both paths."""
        changed = _attr().changed_files_from_diff(_PURE_RENAME)
        assert {'old.py', 'new.py'} <= changed

    def test_multi_file_diff(self):
        """(g) every file of a multi-file diff is present, as a frozenset."""
        changed = _attr().changed_files_from_diff(
            _MODIFY + _NEW_FILE + _DELETE + _PURE_RENAME,
        )
        assert isinstance(changed, frozenset)
        assert {
            'src/mine.py', 'src/new.py', 'src/gone.py', 'old.py', 'new.py',
        } <= changed

    def test_unprefixed_diff_yields_no_basis(self):
        """(h) a ``diff.noprefix`` diff yields NO basis rather than a wrong one."""
        assert _attr().changed_files_from_diff(_NO_PREFIX) == frozenset()
