"""Retrieval and answer metrics. All are pure functions of their inputs.

Retrieval metrics work on ranked source ids (a section of a document), with
duplicates removed, because a long section split into several chunks is still
one piece of evidence.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from ..text import split_sentences, tokenize

_CITATION = re.compile(r"\[[^\]]*\]")


def unique_in_order(items: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


def precision_at_k(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    retrieved = unique_in_order(retrieved)
    if not retrieved:
        return 0.0
    return sum(1 for r in retrieved if r in set(relevant)) / len(retrieved)


def recall_at_k(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant sources")
    return len(set(retrieved) & set(relevant)) / len(set(relevant))


def reciprocal_rank(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    for rank, source_id in enumerate(unique_in_order(retrieved), start=1):
        if source_id in set(relevant):
            return 1.0 / rank
    return 0.0


def groundedness(answer: str, contexts: Sequence[str], support_threshold: float = 0.7) -> float:
    """Share of answer sentences whose terms appear in the retrieved contexts.

    This is a lexical check: cheap, deterministic, and good at catching an
    answer that introduces amounts, dates or terms the sources never mention.
    It does not catch a fluent contradiction built from the same words; that
    needs an entailment model or an LLM judge on top.
    """
    context_terms = set(tokenize(" ".join(contexts)))
    sentences = [s for s in split_sentences(_CITATION.sub("", answer)) if tokenize(s)]
    if not sentences:
        return 0.0
    supported = 0
    for sentence in sentences:
        terms = tokenize(sentence)
        if sum(1 for t in terms if t in context_terms) / len(terms) >= support_threshold:
            supported += 1
    return supported / len(sentences)


def fact_coverage(answer: str, expected_facts: Sequence[str]) -> float:
    """Share of expected facts (short strings such as '60 days') present in the answer."""
    if not expected_facts:
        raise ValueError("fact coverage is undefined without expected facts")
    normalised = " ".join(answer.lower().split())
    return sum(1 for fact in expected_facts if fact.lower() in normalised) / len(expected_facts)


def citation_validity(citations: Sequence[str], retrieved: Sequence[str]) -> float:
    """Share of cited sources that were actually retrieved. An uncited answer scores 0."""
    if not citations:
        return 0.0
    return sum(1 for c in citations if c in set(retrieved)) / len(citations)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in (0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil without importing math
    return ordered[int(rank) - 1]
