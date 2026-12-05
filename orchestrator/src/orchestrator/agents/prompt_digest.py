"""The 64-hex digest of a role's constant prompt text, carried as routing_decision.data.prompt_digest.

A role's constant prompt text is the system prompt it is dispatched with plus
the string constants compiled into the briefing builders that assemble its task
prompt, into the orchestrator functions those builders name, transitively, and
into the module constants any of them name. Task values are excluded.

The digest errs toward moving: a log or error string inside a followed function
moves it as surely as template text does. It misses text a builder reaches only
through a function outside the orchestrator package. See
plans/quality-dashboard-prd.md decision 10.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
from collections.abc import Callable, Iterable, Iterator, Mapping
from types import CodeType, FunctionType, MappingProxyType

from orchestrator.agents.briefing import BriefingAssembler
from orchestrator.agents.triage import build_triage_prompt
from orchestrator.module_tagger_prompt import build_tagger_prompt
from orchestrator.review_suggestions.prior_round import build_resettled_adjudicator_prompt

logger = logging.getLogger(__name__)

_B = BriefingAssembler

ROLE_BRIEFINGS: Mapping[str, tuple[Callable[..., object], ...]] = MappingProxyType({
    'architect': (
        _B.build_architect_prompt,
        _B.build_revalidation_prompt,
        _B.build_plan_completion_prompt,
        _B.build_plan_tightening_prompt,
        _B.build_plan_schema_repair_prompt,
        _B.build_replan_prompt,
    ),
    'implementer': (
        _B.build_implementer_prompt,
        _B.build_amender_prompt,
        _B.build_resume_prompt,
        _B.build_scope_drift_followup_prompt,
    ),
    'debugger': (_B.build_debugger_prompt,),
    'reviewer_comprehensive': (
        _B.build_reviewer_prompt,
        _B.build_context_complete_reviewer_prompt,
    ),
    'judge': (_B.build_completion_judge_prompt,),
    'merger': (_B.build_merger_prompt,),
    'simple_task': (_B.build_simple_task_prompt,),
    'steward': (_B.build_steward_initial_prompt, _B.build_steward_continuation_prompt),
    'triage': (build_triage_prompt,),
    'module_tagger': (build_tagger_prompt,),
    'resettled_adjudicator': (build_resettled_adjudicator_prompt,),
})
"""Role name to the briefing builders that role is dispatched with.

deep_reviewer and unblock_auto are absent: their briefings are assembled in
modules that import routing_dispatch, which imports this one.
"""

_FOLLOWED_PACKAGE = 'orchestrator'


def prompt_digest(system_prompt: str, briefings: Iterable[Callable[..., object]]) -> str:
    payload = {
        'system_prompt': system_prompt,
        'briefing_templates': list(_template_text(tuple(briefings))),
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def digest_for_role(role_name: str, system_prompt: str) -> str:
    return prompt_digest(system_prompt, ROLE_BRIEFINGS.get(role_name, ()))


def digest_for_role_or_none(role_name: str, system_prompt: str) -> str | None:
    """:func:`digest_for_role`, or None when computing it raises.

    For the routing_decision writers: a digest failure must cost the record
    its digest, never the record itself.
    """
    try:
        return digest_for_role(role_name, system_prompt)
    except Exception:
        logger.warning('prompt_digest: cannot digest role %s', role_name, exc_info=True)
        return None


@functools.cache
def _template_text(builders: tuple[Callable[..., object], ...]) -> tuple[str, ...]:
    texts: list[str] = []
    visited: set[FunctionType] = set()
    for builder in builders:
        root = inspect.unwrap(builder)
        if not isinstance(root, FunctionType):
            raise TypeError(f'briefing builder {builder!r} is not a Python function')
        _walk(root, root.__module__, visited, texts)
    return tuple(texts)


def _walk(
    fn: FunctionType, root_module: str, visited: set[FunctionType], texts: list[str],
) -> None:
    if fn in visited:
        return
    visited.add(fn)
    for code in _code_objects(fn.__code__):
        texts.extend(
            text for const in code.co_consts for text in _str_leaves(const)
            if text != fn.__doc__
        )
        for name in code.co_names:
            resolved = _resolve(fn, name)
            if isinstance(resolved, FunctionType):
                if _is_followed(resolved, root_module):
                    _walk(resolved, root_module, visited, texts)
            else:
                texts.extend(_str_leaves(resolved))


def _code_objects(code: CodeType) -> Iterator[CodeType]:
    yield code
    for const in code.co_consts:
        if isinstance(const, CodeType):
            yield from _code_objects(const)


def _resolve(fn: FunctionType, name: str) -> object:
    owner_name, dot, _rest = fn.__qualname__.partition('.')
    owner = fn.__globals__.get(owner_name) if dot else None
    if isinstance(owner, type) and name in vars(owner):
        attribute = vars(owner)[name]
        if isinstance(attribute, staticmethod | classmethod):
            return attribute.__func__
        return attribute
    return fn.__globals__.get(name)


def _is_followed(fn: FunctionType, root_module: str) -> bool:
    module = fn.__module__ or ''
    return module == root_module or module.partition('.')[0] == _FOLLOWED_PACKAGE


def _str_leaves(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, tuple | list):
        for item in value:
            yield from _str_leaves(item)
    elif isinstance(value, dict | MappingProxyType):
        for key, item in value.items():
            yield from _str_leaves(key)
            yield from _str_leaves(item)
