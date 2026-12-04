"""Enumerations for the fused memory system."""

from enum import StrEnum


class MemoryCategory(StrEnum):
    """Six taxonomy categories from DESIGN.md."""

    entities_and_relations = 'entities_and_relations'
    temporal_facts = 'temporal_facts'
    decisions_and_rationale = 'decisions_and_rationale'
    preferences_and_norms = 'preferences_and_norms'
    procedural_knowledge = 'procedural_knowledge'
    observations_and_summaries = 'observations_and_summaries'


class SourceStore(StrEnum):
    """Which backend store a memory lives in."""

    graphiti = 'graphiti'
    mem0 = 'mem0'


class QueryType(StrEnum):
    """Read-router query classification."""

    entity_lookup = 'entity_lookup'
    temporal = 'temporal'
    relational = 'relational'
    preference = 'preference'
    procedural = 'procedural'
    broad = 'broad'


class ClassificationFallback(StrEnum):
    """Why a write classification is a default category rather than a classification."""

    llm_error = 'llm_error'  # the LLM call raised, or its answer did not parse
    llm_no_json = 'llm_no_json'  # the LLM answered with no JSON object
    no_confident_match = 'no_confident_match'  # heuristic-only mode matched nothing


class CategorySource(StrEnum):
    """Whether a stored memory's category was the caller's or the write classifier's."""

    explicit = 'explicit'
    auto = 'auto'


#: The Mem0 metadata key a stored memory's :class:`CategorySource` is stamped under.
CATEGORY_SOURCE_METADATA_KEY = 'category_source'


# The classifier's LLM tier failed, as opposed to the configured heuristic-only
# default; the storm alarm counts only these.
LLM_CLASSIFIER_FAILURES: frozenset[ClassificationFallback] = frozenset({
    ClassificationFallback.llm_error,
    ClassificationFallback.llm_no_json,
})


# Categories whose primary store is Graphiti
GRAPHITI_PRIMARY: frozenset[MemoryCategory] = frozenset({
    MemoryCategory.entities_and_relations,
    MemoryCategory.temporal_facts,
    MemoryCategory.decisions_and_rationale,
})

# Categories whose primary store is Mem0
MEM0_PRIMARY: frozenset[MemoryCategory] = frozenset({
    MemoryCategory.preferences_and_norms,
    MemoryCategory.procedural_knowledge,
    MemoryCategory.observations_and_summaries,
})


def routes_to_graphiti(category: MemoryCategory, *, dual_write: bool) -> bool:
    """Whether an add_memory write of this category reaches Graphiti."""
    return category in GRAPHITI_PRIMARY or dual_write


def routes_to_mem0(category: MemoryCategory, *, dual_write: bool) -> bool:
    """Whether an add_memory write of this category reaches Mem0."""
    return category in MEM0_PRIMARY or dual_write
