"""The operator remedy for a project missing from the known-projects registry.

Every alarm that cannot resolve a ``project_id`` to a project root logs this
sentence, and so does ``MemoryService``'s construction line. It names the
registry ``models/scope.py::configured_known_projects_map`` derives.
"""

from shared.project_layout import KNOWN_PROJECT_ROOTS_ENV

KNOWN_PROJECTS_REMEDY = (
    'Register the project in the known_projects map MemoryService is '
    'constructed with (configured_known_projects_map: taskmaster.project_root '
    f'or {KNOWN_PROJECT_ROOTS_ENV})'
)
