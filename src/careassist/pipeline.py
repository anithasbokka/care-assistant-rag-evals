"""The assistant: retrieve, generate, and record a trace for every question."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .chunking import load_corpus
from .embeddings import Embedder, HashingEmbedder
from .generator import Answer, ExtractiveGenerator, Generator
from .index import Hit, HybridIndex, Mode

log = logging.getLogger("careassist.trace")


@dataclass(frozen=True)
class Response:
    conversation_id: str
    question: str
    answer: Answer
    hits: list[Hit]
    latency_ms: float


class CareAssistant:
    def __init__(self, index: HybridIndex, generator: Generator, k: int = 3, mode: Mode = "hybrid"):
        self.index = index
        self.generator = generator
        self.k = k
        self.mode = mode

    @classmethod
    def from_docs(
        cls,
        docs_dir: str | Path,
        *,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        k: int = 3,
        mode: Mode = "hybrid",
    ) -> "CareAssistant":
        index = HybridIndex(load_corpus(docs_dir), embedder or HashingEmbedder())
        return cls(index, generator or ExtractiveGenerator(), k=k, mode=mode)

    def ask(self, question: str, conversation_id: str | None = None) -> Response:
        conversation_id = conversation_id or uuid.uuid4().hex
        started = time.perf_counter()
        hits = self.index.search(question, k=self.k, mode=self.mode)
        answer = self.generator.generate(question, hits)
        latency_ms = (time.perf_counter() - started) * 1000

        # One structured line per question. Shipped to a log service, these can be
        # filtered by conversation_id to replay what was retrieved and answered.
        log.info(
            json.dumps(
                {
                    "conversation_id": conversation_id,
                    "retrieved": [h.chunk.chunk_id for h in hits],
                    "citations": answer.citations,
                    "abstained": answer.abstained,
                    "latency_ms": round(latency_ms, 2),
                }
            )
        )
        return Response(conversation_id, question, answer, hits, latency_ms)
