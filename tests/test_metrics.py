import pytest

from careassist.evals import metrics


def test_retrieval_metrics_ignore_duplicate_sources():
    retrieved = ["a#x", "a#x", "b#y"]
    assert metrics.precision_at_k(retrieved, ["b#y"]) == 0.5
    assert metrics.recall_at_k(retrieved, ["b#y", "c#z"]) == 0.5
    assert metrics.reciprocal_rank(retrieved, ["b#y"]) == 0.5


def test_reciprocal_rank_is_zero_when_nothing_relevant_is_retrieved():
    assert metrics.reciprocal_rank(["a#x"], ["b#y"]) == 0.0


def test_recall_requires_labels():
    with pytest.raises(ValueError):
        metrics.recall_at_k(["a#x"], [])


def test_groundedness_flags_a_sentence_the_context_does_not_support():
    context = ["A late fee of $7 is applied after the due date."]
    grounded = "A late fee of $7 is applied. [fees#amount]"
    invented = "A late fee of $7 is applied. Premium members get free headphones yearly."
    assert metrics.groundedness(grounded, context) == 1.0
    assert metrics.groundedness(invented, context) == 0.5


def test_fact_coverage_is_case_and_whitespace_insensitive():
    assert metrics.fact_coverage("Within  60 Days of the bill.", ["60 days", "$25"]) == 0.5


def test_citation_validity_penalises_uncited_and_unretrieved():
    assert metrics.citation_validity([], ["a#x"]) == 0.0
    assert metrics.citation_validity(["a#x", "z#q"], ["a#x"]) == 0.5


def test_percentile_is_nearest_rank():
    values = list(range(1, 21))
    assert metrics.percentile(values, 95) == 19
    assert metrics.percentile(values, 100) == 20
    assert metrics.percentile([7.0], 95) == 7.0
