"""Embedding backends behind one small interface.

`HashingEmbedder` is deterministic and dependency-free, so tests and the CI
eval gate run offline with no credentials. `BedrockEmbedder` is the production
backend. Both return L2-normalised rows, so a dot product is cosine similarity.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from typing import Protocol, Sequence

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Feature-hashed unigrams and bigrams with sublinear term frequency.

    This is a lexical embedding, not a semantic one: it will not match
    paraphrases the way a trained model does. It exists so the pipeline and
    its evals are reproducible anywhere.
    """

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = Counter(tokens)
            features.update(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
            for feature, count in features.items():
                index, sign = self._slot(feature)
                out[row, index] += sign * (1.0 + math.log(count))
        return _normalise(out)


class BedrockEmbedder:
    """Amazon Bedrock text embeddings (Titan Text Embeddings V2 request shape).

    The model id comes from BEDROCK_EMBED_MODEL_ID so it can be changed
    without a code release.
    """

    def __init__(self, model_id: str | None = None, client=None):
        self.model_id = model_id or os.environ.get("BEDROCK_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
        if client is None:
            import boto3  # optional dependency: pip install '.[bedrock]'

            client = boto3.client("bedrock-runtime")
        self.client = client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            response = self.client.invoke_model(modelId=self.model_id, body=json.dumps({"inputText": text}))
            rows.append(json.loads(response["body"].read())["embedding"])
        return _normalise(np.asarray(rows, dtype=np.float64))
