"""The /review-all skill text names only program scripts that exist.

A bare ``<name>.py`` in a backticked span of the skill's three prose files is a
citation of a script under ``skills/review-all/scripts/program/``. Spans with a
``/`` are path-qualified citations of other scripts and are out of scope.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / 'skills' / 'review-all'
PROGRAM_SCRIPTS = SKILL_DIR / 'scripts' / 'program'
SKILL_TEXT_FILES = (
    SKILL_DIR / 'SKILL.md',
    SKILL_DIR / 'references' / 'deliberation.md',
    SKILL_DIR / 'references' / 'report-format.md',
)

_BACKTICKED_SPAN = re.compile(r'`([^`\n]+)`')
_SCRIPT_NAME = re.compile(r'(?<![\w.-])([A-Za-z0-9_]+\.py)\b')


def _bare_script_citations(text: str) -> set[str]:
    cited: set[str] = set()
    for span in _BACKTICKED_SPAN.findall(text):
        if '/' not in span:
            cited.update(_SCRIPT_NAME.findall(span))
    return cited


def test_the_walk_sees_the_files_and_the_scripts_it_judges() -> None:
    assert all(path.is_file() for path in SKILL_TEXT_FILES)
    assert (PROGRAM_SCRIPTS / 'state.py').is_file()
    assert _bare_script_citations('run `gate_check.py --run x` or `scripts/other.py`') == {'gate_check.py'}


def test_every_bare_script_citation_resolves_to_a_program_script() -> None:
    unresolved = {
        f'{path.relative_to(REPO_ROOT)}: {name}'
        for path in SKILL_TEXT_FILES
        for name in _bare_script_citations(path.read_text(encoding='utf-8'))
        if not (PROGRAM_SCRIPTS / name).is_file()
    }
    assert not unresolved, f'cited but not under {PROGRAM_SCRIPTS.relative_to(REPO_ROOT)}: {sorted(unresolved)}'
