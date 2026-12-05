from pathlib import Path

import numpy as np
import pytest

from careassist.embeddings import HashingEmbedder
from careassist.evals.runner import apply_gate, evaluate, load_golden, run_gate
from careassist.generator import ABSTAIN_TEXT, Answer
from careassist.pipeline import CareAssistant

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
GOLDEN = ROOT / "data" / "golden.jsonl"
THRESHOLDS = ROOT / "evals" / "thresholds.toml"


@pytest.fixture(scope="module")
def assistant():
    return CareAssistant.from_docs(DOCS)


def test_embeddings_are_deterministic_and_normalised():
    a = HashingEmbedder().embed(["late fee waiver", "travel pass"])
    b = HashingEmbedder().embed(["late fee waiver", "travel pass"])
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_each_mode_finds_the_obvious_section(assistant, mode):
    hits = assistant.index.search("restocking fee for an opened device return", k=3, mode=mode)
    assert hits[0].chunk.source_id == "device-returns#restocking-fee"
    assert [h.rank for h in hits] == [1, 2, 3]


def test_answer_quotes_policy_and_cites_a_retrieved_source(assistant):
    response = assistant.ask("How long does a customer have to dispute a charge?")
    assert "60 days" in response.answer.text
    assert response.answer.citations == ["billing-disputes#dispute-window"]
    assert set(response.answer.citations) <= {h.chunk.source_id for h in response.hits}


def test_out_of_scope_question_abstains(assistant):
    response = assistant.ask("Which streaming subscriptions are bundled with home internet?")
    assert response.answer.abstained
    assert response.answer.text == ABSTAIN_TEXT


def test_golden_set_passes_the_committed_gate(assistant, tmp_path):
    assert run_gate(assistant, GOLDEN, THRESHOLDS, tmp_path) == 0
    assert (tmp_path / "eval_report.json").exists()
    assert (tmp_path / "eval_report.md").exists()


def test_gate_fails_when_the_generator_stops_citing(tmp_path):
    class UncitedGenerator:
        def generate(self, question, hits):
            return Answer(hits[0].chunk.text)

    broken = CareAssistant.from_docs(DOCS, generator=UncitedGenerator())
    result = evaluate(broken, load_golden(GOLDEN))
    assert result["summary"]["citation_validity"] == 0.0
    assert run_gate(broken, GOLDEN, THRESHOLDS, tmp_path) == 1


def test_gate_reports_each_missed_bound():
    failures = apply_gate(
        {"recall_at_k": 0.5, "p95_latency_ms": 900.0},
        {"minimum": {"recall_at_k": 0.9, "mrr": 0.9}, "maximum": {"p95_latency_ms": 500}},
    )
    assert len(failures) == 3
    assert any("mrr" in f and "not computed" in f for f in failures)


def test_stale_relevance_label_is_rejected(assistant, tmp_path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id": "x", "question": "q", "relevant": ["nope#gone"], "expected_facts": ["a"]}\n')
    with pytest.raises(ValueError, match="unknown sources"):
        evaluate(assistant, load_golden(golden))
