# Lodestone

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Jeneidi/lodestone/actions/workflows/ci.yml/badge.svg)](https://github.com/Jeneidi/lodestone/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

The search step behind AI agents and assistants that answer from documents (RAG). It finds the right passage before a model writes anything.

Lodestone searches text by keyword (BM25) and by meaning (dense retrieval). Hybrid search combines both rankings. An optional reranker reads each candidate alongside the question.

## How often did it find the source paragraph?

We tested **1,000 SQuAD validation questions** on **1,000 distinct paragraphs** from **48 articles**. Each paragraph supplied one question. Recall@5 counts how often the source appeared in the first five results. nDCG@5 gives more credit for higher ranks. Brackets show 95% confidence intervals grouped by article.

| Pipeline | Recall@5 | nDCG@5 | Median latency |
| --- | --- | --- | --- |
| `hybrid_rrf_fixed_rerank` | 99.0% [98.3%, 99.6%] | 0.965 [0.956, 0.974] | 123.05 ms |
| `hybrid_rrf_fixed` | 97.1% [95.8%, 98.2%] | 0.901 [0.882, 0.919] | 8.94 ms |
| `hybrid_rrf_sentwin` | 96.4% [95.1%, 97.5%] | 0.894 [0.876, 0.911] | 9.04 ms |
| `bm25_fixed` | 94.8% [92.7%, 96.5%] | 0.885 [0.861, 0.906] | 0.10 ms |
| `dense_fixed` | 92.7% [90.9%, 94.3%] | 0.840 [0.817, 0.863] | 8.63 ms |
| `bm25_rm3_fixed` | 89.8% [87.5%, 92.0%] | 0.740 [0.714, 0.766] | 0.58 ms |

**Hybrid beat both simple methods** with fixed chunks. It found 971 source paragraphs in the top five, compared with 948 for BM25 and 927 for dense search. Reranking scored highest on both measures. It found 19 more sources than hybrid alone and took **13.76 times as long** at the median (about 14×).

**Limits.** Each question has one labeled source in a small corpus. We measured retrieval only. The reranked pipeline also searched a larger candidate pool. Timings come from one run on a busy Mac.

[Results and paired comparisons](evals/reports/RESULTS.md) · [12-way ablation](evals/reports/ABLATION.md) · [Saved ranks and timings](evals/reports/results.json)

> **Why the test changed.** The old 96.3% Recall@5 came from a search over 300 documents, but the questions covered just 15 paragraphs in one article. Treating them as independent could make the intervals too narrow. The new test samples one question per paragraph and groups the intervals by article.

---

## Architecture

```mermaid
flowchart LR
    Q["User query"] --> QE["Optional RM3 expansion"]

    QE --> BM25["BM25\n(from-scratch\ninverted index +\nOkapi BM25 formula)"]
    QE --> Dense["Dense retrieval\n(MiniLM bi-encoder\n+ numpy dot-product)"]

    BM25  --> Fusion["Fusion\n(RRF: score = 1/(k+rank)\nor weighted score)"]
    Dense --> Fusion

    Fusion --> Rerank["Optional cross-encoder\nreranking\n(ms-marco-MiniLM)"]

    Rerank --> Ranked["Ranked chunks"]
    Ranked --> Gen["Optional answer generation"]
    Gen -->|"default (free)"| Ext["Extractive\nanswer\n(Jaccard sentence\nscoring)"]
    Gen -->|"LODESTONE_GENERATION_ENABLED=true"| Claude["Claude\n(Anthropic API)"]

    Ext   --> Faith["Optional NLI faithfulness\nscoring\n(DeBERTa xsmall\nP(entailment))"]
    Claude --> Faith

    Faith --> Out["Answer +\nfaithfulness score"]
```

### Component summary

| Component | How it works |
|---|---|
| **BM25Retriever** | Indexes lowercase tokens after stopword removal. Both documents and queries use unstemmed tokens. Scores use Okapi BM25 (k1=1.5, b=0.75). |
| **DenseRetriever** | Stores normalized chunk vectors. Compares them with the query vector using a NumPy matrix product. |
| **HybridRetriever** | Fuses BM25 and dense results with Reciprocal Rank Fusion (score = 1/(rrf_k + rank)) or configurable weighted score interpolation. |
| **Rm3QueryExpander** | Expands the query with terms from the top results of a first search. |
| **CrossEncoderReranker** | Scores each candidate together with the query and returns the highest-ranked chunks. |
| **ExtractiveAnswerer** | Selects sentences by Jaccard overlap with the query. It makes no model calls. |
| **NliFaithfulnessScorer** | Builds a premise from top chunks, splits the answer into sentences, runs a DeBERTa NLI model, and returns mean P(entailment). |

---

## Quickstart

```bash
# 1. Create virtualenv and install all dependencies (Python 3.10+)
make install

# 2. Build a local sample and run the offline tests
make data
make test

# 3. Start the FastAPI server
make serve        # http://127.0.0.1:8000/docs

# 4. Start the Streamlit dashboard in a second terminal
make dashboard    # http://localhost:8501
```

The default answerer selects sentences from retrieved text. It needs no API key. To enable Claude generation:

```bash
cp .env.example .env
# edit .env: set LODESTONE_GENERATION_ENABLED=true and ANTHROPIC_API_KEY=sk-ant-...
```

### Match the published sample size and pipeline selection

The defaults use a smaller sample and fewer pipelines. These commands replace the local dataset and write reports to a separate directory. Check that the builder reports `squad-validation`. The built-in fallback is for smoke tests only.

```bash
.venv/bin/python scripts/build_dataset.py --docs 1000 --questions 1000 --force
.venv/bin/python -m evals.harness --out evals/reports/local \
  --pipelines hybrid_rrf_fixed,hybrid_rrf_fixed_rerank,bm25_fixed,dense_fixed,hybrid_rrf_sentwin,bm25_rm3_fixed
.venv/bin/python -m evals.ablation --max-questions 1000 --out evals/reports/local
```

The local commands report paragraph-level intervals. The published tables use the saved ranks to group questions by article. See [the calculation](evals/reports/RESULTS.md#how-to-read-the-numbers).

### CLI examples

Activate the environment with `source .venv/bin/activate` first.

```bash
# Display settings and data file status
lodestone info

# Retrieve top-3 chunks for a question (with cross-encoder reranking)
lodestone search "Which NFL team represented the AFC at Super Bowl 50?" --k 3

# Full RAG pipeline: retrieve + extractive generation
lodestone ask "Which NFL team represented the AFC at Super Bowl 50?"

# Disable reranking for faster retrieval
lodestone search "What is photosynthesis?" --k 5 --no-rerank
```

### API examples

```bash
# Health check
curl http://127.0.0.1:8000/health
# {"status": "ok", "corpus_loaded": true}

# Retrieve chunks
curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Which NFL team won Super Bowl 50?", "k": 3}'

# Full RAG answer with faithfulness scoring
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Which NFL team won Super Bowl 50?", "k": 5, "faithfulness": true}'
```

If NLI scoring fails, `/ask` returns the answer with `"faithfulness": null` and `"faithfulness_error": "NLI scoring failed"`. Both fields are null when scoring is off. A score of zero is a valid result.

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

---

## Project layout

```
lodestone/
├── src/lodestone/
│   ├── schemas.py          # Core Pydantic v2 data models (Document, Chunk, ScoredChunk, ...)
│   ├── config.py           # Runtime settings (pydantic-settings, LODESTONE_ prefix)
│   ├── data.py             # load_corpus / load_qa helpers
│   ├── engine.py           # High-level LodestoneEngine facade (load/search/ask)
│   ├── retrieval/
│   │   ├── base.py         # Retriever ABC
│   │   ├── bm25.py         # BM25 with an inverted index
│   │   ├── dense.py        # Dense bi-encoder retrieval (sentence-transformers + numpy)
│   │   ├── fusion.py       # RRF + weighted score fusion
│   │   ├── expansion.py    # RM3 query expansion + ExpandingRetriever wrapper
│   │   ├── rerank.py       # CrossEncoderReranker (ms-marco-MiniLM)
│   │   └── tokenize.py     # Tokeniser with optional Porter-lite stemming
│   ├── chunking/
│   │   └── strategies.py   # FixedSizeChunker + SentenceWindowChunker
│   ├── generation/
│   │   ├── extractive.py   # Extractive answer via Jaccard sentence scoring
│   │   ├── claude.py       # Claude-powered generation (optional, gated by env var)
│   │   └── faithfulness.py # NLI faithfulness scorer (DeBERTa xsmall)
│   ├── api/
│   │   └── server.py       # FastAPI application (GET /health, POST /search, POST /ask)
│   └── cli.py              # Typer CLI (info / search / ask)
├── evals/
│   ├── metrics.py          # Recall@k, MRR, nDCG@k, Precision@k, MAP
│   ├── stats.py            # bootstrap_ci + paired_permutation_test
│   ├── aggregate.py        # evaluate_run + compare_runs
│   ├── runner.py           # PipelineSpec, build_chunks, run_retrieval, default_pipelines
│   ├── harness.py          # Main eval entry point (python -m evals.harness)
│   ├── ablation.py         # Ablation sweep (python -m evals.ablation)
│   └── reports/            # Generated artefacts (tracked in git)
│       ├── RESULTS.md      # Harness markdown table
│       ├── results.json    # Pipeline summaries, comparisons and saved ranks
│       ├── ABLATION.md     # Ablation markdown table
│       ├── ablation.csv    # Raw ablation data
│       ├── ablation_ndcg.png
│       └── latency_quality.png
├── data/                   # SQuAD-derived corpus + QA (built by make data, git-ignored)
├── scripts/
│   └── build_dataset.py    # SQuAD download + preprocessing
├── dashboard/
│   └── app.py              # Streamlit exploration UI
├── tests/                  # Offline pytest suite
├── pyproject.toml
├── Makefile
└── .env.example
```

---

## Design decisions

**Paragraph-level scoring**
Each question links to a source paragraph by `doc_id`. When several chunks come from the same paragraph, only the first counts toward its rank.

**Lazy model loading for offline tests**
The DenseRetriever and CrossEncoderReranker accept an injectable `encoder` / `scorer` callable. Tests use local encoders, scorers and a fake Anthropic client. They do not exercise the live API or model weights.

**Model instance caching**
After the first load, the `SentenceTransformer` and `CrossEncoder` instances are stored on `self._st_model` / `self._ce_model`. Subsequent `search()` / `rerank()` calls reuse the cached instance, avoiding multi-second reload overhead on every query.

**Optional Claude generation behind env flag**
`LODESTONE_GENERATION_ENABLED=false` (default). When false, `get_answerer()` returns the free `ExtractiveAnswerer`. Set it to `true` with a valid `ANTHROPIC_API_KEY` to use Claude for answers.

---

## Limitations and future work

- **SQuAD-derived labels are single-document**: each question has exactly one relevant document. Real-world queries often have multiple valid sources, which would require multi-label evaluation (e.g. nDCG with graded relevance).
- **Linear scan for dense retrieval**: the numpy dot-product search is O(n) in corpus size. For corpora beyond ~100k chunks, an approximate nearest-neighbour index (HNSW via hnswlib or FAISS) would be necessary.
- **Learned fusion weights**: RRF uses fixed weights. Training a small linear model or BM25+dense interpolation weight on a held-out validation set could improve fusion quality.
- **Answer-level evaluation at scale**: the harness measures retrieval metrics; answer quality is evaluated only via NLI faithfulness on individual queries. Large-scale answer evaluation (exact match, F1, answer-in-context) would require a more complete QA pipeline.
- **Semantic chunking**: the chunkers use word counts or sentence windows. A semantic chunker that splits on topic boundaries (e.g. using sentence embedding similarity) might improve chunk quality for long documents.

---

## Tech stack

| Layer | Library |
|---|---|
| Data models | pydantic v2 |
| Retrieval models | sentence-transformers (MiniLM, ms-marco-MiniLM, DeBERTa) |
| Numerical ops | numpy, scipy |
| Evaluation metrics | metrics.py, stats.py and NumPy |
| API server | FastAPI + uvicorn |
| CLI | Typer + Rich |
| Dashboard | Streamlit |
| Dataset | HuggingFace datasets (rajpurkar/squad) |
| Optional generation | Anthropic SDK (claude-sonnet-4-6) |
| Code quality | ruff, mypy, pytest |

---

## License

MIT. See [LICENSE](LICENSE).

Copyright 2026 Mohammad Jeneidi.
