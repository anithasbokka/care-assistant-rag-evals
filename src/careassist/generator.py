"""Answer generation with mandatory source citations and an explicit abstain path.

`ExtractiveGenerator` answers by quoting the best-matching policy sentences. It
needs no model, which keeps the eval gate runnable in CI. `BedrockGenerator`
calls a Bedrock chat model through the Converse API with the same contract:
every claim carries a `[source-id]` citation, and the assistant says it does not
know instead of guessing when the retrieved policy text does not cover the question.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .index import Hit
from .text import split_sentences, tokenize

ABSTAIN_TEXT = "I can't find that in the policy documents. Please escalate to a supervisor."
_CITATION = re.compile(r"\[([a-z0-9-]+#[a-z0-9-]+)\]")


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False


class Generator(Protocol):
    def generate(self, question: str, hits: Sequence[Hit]) -> Answer: ...


def extract_citations(text: str) -> list[str]:
    seen: list[str] = []
    for source_id in _CITATION.findall(text):
        if source_id not in seen:
            seen.append(source_id)
    return seen


class ExtractiveGenerator:
    """Quote the sentences that best cover the question's terms.

    A sentence is scored by the share of question terms it contains. If no
    sentence reaches `min_coverage`, the question is treated as out of scope.
    """

    def __init__(self, max_sentences: int = 2, min_coverage: float = 0.5):
        self.max_sentences = max_sentences
        self.min_coverage = min_coverage

    def generate(self, question: str, hits: Sequence[Hit]) -> Answer:
        terms = set(tokenize(question))
        if not terms or not hits:
            return Answer(ABSTAIN_TEXT, abstained=True)

        candidates = []
        for hit in hits:
            heading_terms = set(tokenize(f"{hit.chunk.title} {hit.chunk.section}"))
            for position, sentence in enumerate(split_sentences(hit.chunk.text)):
                sentence_terms = set(tokenize(sentence))
                # A sentence inherits its heading as context, at half weight.
                covered = len(terms & sentence_terms) + 0.5 * len((terms & heading_terms) - sentence_terms)
                candidates.append((covered / len(terms), -hit.rank, -position, sentence, hit.chunk.source_id))

        candidates.sort(reverse=True)
        best_coverage = candidates[0][0]
        if best_coverage < self.min_coverage:
            return Answer(ABSTAIN_TEXT, abstained=True)

        chosen = [c for c in candidates[: self.max_sentences] if c[0] >= max(self.min_coverage, 0.9 * best_coverage)]
        text = " ".join(f"{sentence} [{source_id}]" for _, _, _, sentence, source_id in chosen)
        return Answer(text, extract_citations(text))


SYSTEM_PROMPT = f"""You help customer-care agents answer policy questions.
Answer only from the policy excerpts provided. After every sentence, cite the
excerpt it came from using its id in square brackets, for example [billing-disputes#dispute-window].
If the excerpts do not answer the question, reply with exactly: {ABSTAIN_TEXT}
Never approve a credit, refund or adjustment yourself; state the policy and who approves it."""


class BedrockGenerator:
    """Bedrock chat model via the Converse API. Requires BEDROCK_MODEL_ID."""

    def __init__(self, model_id: str | None = None, client=None, max_tokens: int = 400):
        self.model_id = model_id or os.environ.get("BEDROCK_MODEL_ID")
        if not self.model_id:
            raise ValueError("set BEDROCK_MODEL_ID or pass model_id")
        if client is None:
            import boto3  # optional dependency: pip install '.[bedrock]'

            client = boto3.client("bedrock-runtime")
        self.client = client
        self.max_tokens = max_tokens

    def generate(self, question: str, hits: Sequence[Hit]) -> Answer:
        excerpts = "\n\n".join(f"[{h.chunk.source_id}]\n{h.chunk.text}" for h in hits)
        response = self.client.converse(
            modelId=self.model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": f"Policy excerpts:\n\n{excerpts}\n\nQuestion: {question}"}]}],
            inferenceConfig={"maxTokens": self.max_tokens, "temperature": 0.0},
        )
        text = response["output"]["message"]["content"][0]["text"].strip()
        if text == ABSTAIN_TEXT:
            return Answer(text, abstained=True)
        return Answer(text, extract_citations(text))
