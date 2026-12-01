"""The cadenced PTODO liveness sweep: the only automated consumer of reify-audit's task-DB lanes.

Every interval it runs ``reify-audit --pattern PTODO --require-tasks-db``
against the project's main checkout, the one that holds the task DB, and files
ONE deduplicated healing task for the findings no open task already carries.
It never edits the tree, and never cancels, blocks or halts anything. Why the
lanes need a consumer: ``/home/leo/src/reify/docs/prds/reify-audit-ptodo-detector.md``
§19. Operating it: ``OPERATIONS.md`` §"The PTODO liveness sweep (reify)".
"""

from __future__ import annotations

import json
from dataclasses import dataclass

# The ratchet-owned kinds: reify crates/reify-audit/src/ptodo.rs::Kind.  Every
# other PTodo kind depends on the task DB and is this sweep's to heal.
STRUCTURAL_KINDS: frozenset[str] = frozenset({'untracked', 'malformed-cite', 'phantom-tracking', 'bare-ignore'})

_PTODO_PATTERN = 'PTodo'
_ASCII_WHITESPACE = frozenset(' \t\n\x0c\r')


def _fold_whitespace(text: str) -> str:
    folded: list[str] = []
    in_whitespace = True
    for char in text:
        if char in _ASCII_WHITESPACE:
            if not in_whitespace:
                folded.append(' ')
                in_whitespace = True
        else:
            folded.append(char)
            in_whitespace = False
    return ''.join(folded).removesuffix(' ')


def fingerprint(path: str, summary: str) -> str:
    """A copy of reify crates/reify-audit/src/ptodo.rs::fingerprint, the rule's home."""
    kind, separator, after_kind = summary.partition(':')
    if not separator:
        return f'{path} :: {summary} :: '
    after_kind = after_kind.removeprefix(' ')
    if after_kind.startswith('line '):
        rest = after_kind.removeprefix('line ')
        digits = len(rest) - len(rest.lstrip('0123456789'))
        after_kind = rest[digits:].removeprefix(': ')
    return f'{path} :: {kind.strip()} :: {_fold_whitespace(after_kind)}'


@dataclass(frozen=True)
class PtodoFinding:
    """One task-DB-dependent PTodo finding; ``path`` is reify's ``task_id`` (a file, or a task id)."""

    path: str
    severity: str
    summary: str
    located_in_tree: bool

    @property
    def kind(self) -> str:
        return self.summary.partition(':')[0].strip()

    @property
    def fingerprint(self) -> str:
        return fingerprint(self.path, self.summary)


def _first_json_array(stderr: str) -> list | None:
    decoder = json.JSONDecoder()
    offset = 0
    for line in stderr.splitlines(keepends=True):
        if line.startswith('['):
            try:
                value, _ = decoder.raw_decode(stderr, offset)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, list):
                return value
        offset += len(line)
    return None


def _is_located_in_tree(entry: dict) -> bool:
    return any(
        isinstance(evidence, dict) and evidence.get('File', {}).get('path') == entry['task_id']
        for evidence in entry.get('evidence', ())
    )


def parse_audit_findings(stderr: str) -> tuple[PtodoFinding, ...] | None:
    """The DB-dependent PTodo findings on reify-audit's stderr, or None when it carries no findings array."""
    entries = _first_json_array(stderr)
    if entries is None:
        return None
    findings = (
        PtodoFinding(
            path=entry['task_id'],
            severity=entry['severity'],
            summary=entry['summary'],
            located_in_tree=_is_located_in_tree(entry),
        )
        for entry in entries
        if entry.get('pattern') == _PTODO_PATTERN
    )
    return tuple(finding for finding in findings if finding.kind not in STRUCTURAL_KINDS)
