"""Command line entry point: `careassist ask "..."` and `careassist eval`."""

from __future__ import annotations

import argparse
import sys

from .pipeline import CareAssistant


def build_assistant(args) -> CareAssistant:
    embedder = generator = None
    if args.backend == "bedrock":
        from .embeddings import BedrockEmbedder
        from .generator import BedrockGenerator

        embedder, generator = BedrockEmbedder(), BedrockGenerator()
    return CareAssistant.from_docs(args.docs, embedder=embedder, generator=generator, k=args.k, mode=args.mode)


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--docs", default="data/docs", help="directory of markdown policy documents")
    parser.add_argument("--backend", choices=["local", "bedrock"], default="local")
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("-k", type=int, default=3, help="number of chunks to retrieve")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="careassist")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    add_common(ask)

    evaluate = commands.add_parser("eval", help="run the golden set and apply the release gate")
    add_common(evaluate)
    evaluate.add_argument("--golden", default="data/golden.jsonl")
    evaluate.add_argument("--thresholds", default="evals/thresholds.toml")
    evaluate.add_argument("--report-dir", default="reports")
    evaluate.add_argument("--mlflow", action="store_true", help="also log metrics to MLflow")

    args = parser.parse_args(argv)
    assistant = build_assistant(args)

    if args.command == "ask":
        response = assistant.ask(args.question)
        print(response.answer.text)
        print("\nRetrieved:")
        for hit in response.hits:
            print(f"  {hit.rank}. {hit.chunk.chunk_id}")
        return 0

    from .evals.runner import run_gate

    return run_gate(assistant, args.golden, args.thresholds, args.report_dir, use_mlflow=args.mlflow)


if __name__ == "__main__":
    sys.exit(main())
