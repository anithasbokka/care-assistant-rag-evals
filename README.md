# care-assistant-rag-evals

A retrieval-augmented assistant that answers customer-care policy questions with source citations, plus the evaluation suite that decides whether a change is allowed to ship.

The policy documents belong to a fictional carrier, Meridian Wireless, and were written for this repository. Nothing here comes from a real company's systems or data.

## Why this exists

A care assistant that is right most of the time is a liability: an agent who quotes the wrong dispute window or credit limit creates a billing error. The useful engineering problem is less "build a RAG demo" and more "make it impossible to ship a regression without noticing". So the eval gate is the centre of this repo, and the assistant is deliberately small.

## How it works

```mermaid
flowchart LR
    D[Policy docs<br/>markdown] --> C[Section-aware<br/>chunking]
    C --> B[BM25 index]
    C --> V[Vector index]
    Q[Agent question] --> B
    Q --> V
    B --> F[Reciprocal<br/>rank fusion]
    V --> F
    F --> G[Generator<br/>cite or abstain]
    G --> A[Answer with<br/>source ids]
    G --> T[Trace log<br/>per conversation id]
    A --> E[Eval gate<br/>golden set + thresholds]
    E -->|pass| S[Ship]
    E -->|fail| X[Block the build]
```

| Stage | What it does | Where |
| --- | --- | --- |
| Chunking | Splits on headings so each policy rule stays whole and has a citable id such as `billing-disputes#dispute-window` | `chunking.py` |
| Retrieval | BM25 and cosine similarity, combined by reciprocal rank fusion | `index.py` |
| Generation | Every sentence carries a citation; out-of-scope questions get a fixed "escalate" reply | `generator.py` |
| Tracing | One JSON log line per question, keyed by conversation id | `pipeline.py` |
| Eval gate | Scores a golden set and exits non-zero when a threshold is missed | `evals/` |

## Quick start

Requires Python 3.11 or later. The default backend runs offline with no cloud account.

```bash
pip install -e ".[dev]"
careassist ask "How long does a customer have to dispute a charge?"
careassist eval
pytest -q
```

Example:

```text
$ careassist ask "What is the restocking fee on an opened device return?"
A restocking fee of $45 applies to every opened device return. [device-returns#restocking-fee]
```

## The eval gate

`data/golden.jsonl` holds 20 questions: 17 with a labelled source section and the facts the answer must contain, and 3 that the documents do not cover, where the correct behaviour is to decline.

| Metric | Question it answers |
| --- | --- |
| `recall_at_k` | Was the right section retrieved at all? |
| `precision_at_k` | How much of what was retrieved was relevant? |
| `mrr` | How high did the right section rank? |
| `groundedness` | Is every answer sentence supported by retrieved text? |
| `fact_coverage` | Does the answer contain the required amounts and terms? |
| `citation_validity` | Do the citations point at sources that were actually retrieved? |
| `abstain_accuracy` | Does it answer when it should and decline when it should? |
| `p95_latency_ms` | Is it still fast enough? |

Bounds live in `evals/thresholds.toml`. CI runs the gate on every pull request and uploads the report as a build artifact.

### Current results

Local backend, hybrid retrieval, k=3:

| Metric | Value | Gate |
| --- | --- | --- |
| recall_at_k | 1.000 | ≥ 0.95 |
| mrr | 0.971 | ≥ 0.90 |
| groundedness | 0.941 | ≥ 0.90 |
| fact_coverage | 0.941 | ≥ 0.90 |
| citation_validity | 0.941 | ≥ 0.90 |
| abstain_accuracy | 0.950 | ≥ 0.90 |
| precision_at_k | 0.333 | not gated |

`precision_at_k` is not gated because each question has one relevant section, so 1 in 3 is the ceiling at k=3.

### The one known miss

`dev-03` asks about a phone that "failed three weeks after purchase". The policy says "within 30 days". Retrieval ranks the right section first, but the local extractive generator matches on words, sees too little overlap, and declines. It is left in the golden set on purpose: it is the kind of paraphrase a language model handles and a lexical method does not, and it shows up in the report under "Cases to review" instead of being hidden.

## Design decisions

- **Chunk on headings, not on a fixed window.** Policy sections are short and self-contained. Splitting mid-rule separates a limit from its exception. A fixed window with overlap is only the fallback for sections over 120 words.
- **Hybrid retrieval.** Agents type exact tokens (fee amounts, plan names) and loose descriptions in the same question. Rank fusion avoids tuning a weight between two score scales that are not comparable.
- **Abstaining is a scored behaviour.** A confident answer to an uncovered question is the costliest failure, so declining correctly is measured alongside answering correctly.
- **The model is behind an interface.** `Embedder` and `Generator` are protocols. The offline implementations make the gate reproducible in CI, and swapping the model does not touch the evals.
- **The assistant never approves money.** The system prompt has it state the policy and who approves a credit. Approval stays with a person.

## Running on Amazon Bedrock

```bash
pip install -e ".[bedrock]"
export BEDROCK_MODEL_ID=<a chat model id enabled in your account>
careassist eval --backend bedrock
```

This uses Bedrock embeddings and the Converse API. Add `--mlflow` (with `pip install -e ".[mlflow]"`) to log each run's metrics and report to MLflow.

## Limitations

- The local embedder is feature hashing, so it is lexical. It is there for reproducibility, and it is not a substitute for a trained embedding model.
- `groundedness` is a term-overlap check. It catches invented amounts and terms, and it does not catch a contradiction written with the same words. An entailment model or LLM judge is the next layer.
- Twenty golden questions are enough to demonstrate the gate, and far too few for a production release decision.
- The Bedrock and MLflow code paths need an AWS account and an MLflow install, so CI does not exercise them.

## Layout

```text
src/careassist/      chunking, embeddings, index, generator, pipeline, cli
src/careassist/evals metrics and the gate runner
data/docs            fictional policy documents
data/golden.jsonl    golden questions
evals/thresholds.toml release gate bounds
tests/               unit and end-to-end tests
```
