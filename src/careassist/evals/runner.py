"""Run the golden set, write a report, and fail the build if a threshold is missed."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from ..pipeline import CareAssistant
from . import metrics


@dataclass(frozen=True)
class GoldenCase:
    id: str
    question: str
    relevant: list[str]
    expected_facts: list[str]
    expect_abstain: bool


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        case = GoldenCase(
            id=row["id"],
            question=row["question"],
            relevant=row.get("relevant", []),
            expected_facts=row.get("expected_facts", []),
            expect_abstain=row.get("expect_abstain", False),
        )
        if not case.expect_abstain and not (case.relevant and case.expected_facts):
            raise ValueError(f"{path}:{line_number}: answerable case needs 'relevant' and 'expected_facts'")
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} contains no cases")
    return cases


def validate_labels(cases: list[GoldenCase], assistant: CareAssistant) -> None:
    """A relevance label pointing at a section that no longer exists is a broken test, not a miss."""
    known = {chunk.source_id for chunk in assistant.index.chunks}
    for case in cases:
        missing = [r for r in case.relevant if r not in known]
        if missing:
            raise ValueError(f"golden case {case.id} references unknown sources: {missing}")


def evaluate(assistant: CareAssistant, cases: list[GoldenCase]) -> dict:
    validate_labels(cases, assistant)
    rows, latencies = [], []
    for case in cases:
        response = assistant.ask(case.question, conversation_id=f"eval-{case.id}")
        latencies.append(response.latency_ms)
        retrieved = [hit.chunk.source_id for hit in response.hits]
        row = {
            "id": case.id,
            "question": case.question,
            "answer": response.answer.text,
            "retrieved": metrics.unique_in_order(retrieved),
            "expect_abstain": case.expect_abstain,
            "abstained": response.answer.abstained,
            "abstain_correct": response.answer.abstained == case.expect_abstain,
        }
        if not case.expect_abstain:
            row["recall_at_k"] = metrics.recall_at_k(retrieved, case.relevant)
            row["precision_at_k"] = metrics.precision_at_k(retrieved, case.relevant)
            row["reciprocal_rank"] = metrics.reciprocal_rank(retrieved, case.relevant)
            # An answerable question that the assistant declined scores zero on answer quality.
            answered = not response.answer.abstained
            contexts = [hit.chunk.text for hit in response.hits]
            row["groundedness"] = metrics.groundedness(response.answer.text, contexts) if answered else 0.0
            row["fact_coverage"] = metrics.fact_coverage(response.answer.text, case.expected_facts) if answered else 0.0
            row["citation_validity"] = metrics.citation_validity(response.answer.citations, retrieved) if answered else 0.0
        rows.append(row)

    answerable = [r for r in rows if not r["expect_abstain"]]
    summary = {
        "cases": len(rows),
        "answerable_cases": len(answerable),
        "abstain_accuracy": mean(1.0 if r["abstain_correct"] else 0.0 for r in rows),
        "p95_latency_ms": metrics.percentile(latencies, 95),
    }
    if answerable:
        summary["recall_at_k"] = mean(r["recall_at_k"] for r in answerable)
        summary["precision_at_k"] = mean(r["precision_at_k"] for r in answerable)
        summary["mrr"] = mean(r["reciprocal_rank"] for r in answerable)
        for name in ("groundedness", "fact_coverage", "citation_validity"):
            summary[name] = mean(r[name] for r in answerable)
    return {"k": assistant.k, "mode": assistant.mode, "summary": summary, "cases": rows}


def apply_gate(summary: dict, thresholds: dict) -> list[str]:
    """Return one message per failed threshold. An empty list means the release may proceed."""
    failures = []
    for name, minimum in thresholds.get("minimum", {}).items():
        if name not in summary:
            failures.append(f"{name}: metric was not computed")
        elif summary[name] < minimum:
            failures.append(f"{name}: {summary[name]:.3f} is below the minimum {minimum}")
    for name, maximum in thresholds.get("maximum", {}).items():
        if name not in summary:
            failures.append(f"{name}: metric was not computed")
        elif summary[name] > maximum:
            failures.append(f"{name}: {summary[name]:.3f} is above the maximum {maximum}")
    return failures


def render_markdown(result: dict, failures: list[str]) -> str:
    summary = result["summary"]
    lines = [
        "# Eval report",
        "",
        f"Gate: **{'FAILED' if failures else 'PASSED'}** (mode `{result['mode']}`, k={result['k']}, "
        f"{summary['cases']} cases, {summary['answerable_cases']} answerable)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for name, value in summary.items():
        if name not in ("cases", "answerable_cases"):
            lines.append(f"| {name} | {value:.3f} |")
    if failures:
        lines += ["", "## Failed thresholds", ""] + [f"- {f}" for f in failures]
    misses = [
        r for r in result["cases"]
        if not r["abstain_correct"] or r.get("recall_at_k", 1.0) < 1.0 or r.get("fact_coverage", 1.0) < 1.0
    ]
    if misses:
        lines += ["", "## Cases to review", ""]
        for r in misses:
            lines.append(f"- `{r['id']}` {r['question']}")
            lines.append(f"  - retrieved: {', '.join(r['retrieved'])}")
            lines.append(f"  - answer: {r['answer']}")
    return "\n".join(lines) + "\n"


def run_gate(assistant: CareAssistant, golden: str, thresholds: str, report_dir: str, *, use_mlflow: bool = False) -> int:
    result = evaluate(assistant, load_golden(golden))
    failures = apply_gate(result["summary"], tomllib.loads(Path(thresholds).read_text(encoding="utf-8")))

    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_report.json").write_text(json.dumps({**result, "failures": failures}, indent=2), encoding="utf-8")
    report = render_markdown(result, failures)
    (out / "eval_report.md").write_text(report, encoding="utf-8")
    print(report)

    if use_mlflow:
        import mlflow  # optional dependency: pip install '.[mlflow]'

        with mlflow.start_run(run_name="eval-gate"):
            mlflow.log_params({"k": result["k"], "mode": result["mode"]})
            mlflow.log_metrics({k: float(v) for k, v in result["summary"].items()})
            mlflow.log_artifact(str(out / "eval_report.md"))

    return 1 if failures else 0
