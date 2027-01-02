<div align="center">

# 🔎 Hybrid Search RAG Pipeline

**BM25 + sparse character-vector retrieval · RRF · exact citations · explicit abstention — 13 tests passing, fully offline**

![Python](https://img.shields.io/badge/Python-111827?style=for-the-badge) ![RAG](https://img.shields.io/badge/RAG-111827?style=for-the-badge) ![BM25](https://img.shields.io/badge/BM25-111827?style=for-the-badge) ![Sparse TF-IDF](https://img.shields.io/badge/Sparse%20TF--IDF-111827?style=for-the-badge) ![13 tests](https://img.shields.io/badge/13%20tests-111827?style=for-the-badge)

</div>

---

# Hybrid Search RAG Pipeline

A working **local retrieval and extractive question-answering pipeline** implemented with the Python 3.11+ standard library. No API keys, paid services, external model calls, vector database or download required. The example corpus is original and fictional.

## Run

```sh
python -m unittest -v
python rag.py --corpus examples/corpus --query "battery voltage"
python rag.py --corpus examples/corpus --query "batterry"
```

The second spelling demonstrates character-vector retrieval when exact token matching fails.

Point `--corpus` to your own directory of UTF-8 `.txt` and `.md` documents. The program only reads the selected directory (100 documents, 100 KB per file, 2 MB total); skips symlinks and unsupported extensions. Queries are limited to 2,000 characters. Input is processed in memory and not transmitted anywhere.

## Architecture

1. Split documents into overlapping, bounded chunks with source names and exact character offsets.
2. Index word tokens using **BM25** lexical relevance.
3. Generate actual sparse **TF-IDF character-trigram feature vectors**, normalize them, and score cosine similarity. Character vectors can find spelling variants and partial lexical overlap. They are **not dense semantic embeddings**.
4. Rank nonzero lexical/vector results independently; fuse with **reciprocal rank fusion** (RRF: sum of 1/(60 + rank) across lists).
5. Select relevant, verbatim extractive snippets from ranked chunks. Return JSON with citation IDs, source path, character offsets, and evidence. No evidence yields an explicit `insufficient_evidence` status.

## Library use

```python
from rag import HybridIndex, load_corpus
from pathlib import Path

index = HybridIndex(load_corpus(Path("examples/corpus")))
result = index.answer("water reservoir", top_k=3, max_quotes=2)
print(result["quotes"])
```

Each quote is guaranteed to be a substring of its cited source. Offsets are zero-based Python Unicode character indices, end-exclusive. Retrieval output also exposes lexical scores, cosine scores, ranks and RRF scores for inspection. The word and character features are deterministic, and results resolve ties by source and position.

## Scope and limitations

This is a dependency-free, hybrid lexical/feature-vector retrieval core. It does not implement a dense model, generative LLM, semantic paraphrasing, hosted API, external document ingestion, persistent production index, or factual verification. Extracted snippets may be partial at chunk boundaries; overlapping words or character grams alone do not prove relevance or truth. The result is evidence, not a model-generated answer. Query and corpus stay local; optional real model integration is not included.

The CI matrix tests Python 3.11 and 3.12, including deterministic BM25/RRF math, typo-oriented vector retrieval, citation offsets, abstention, bounded ingestion, symlink handling and the documented CLI.


## Notes for myself

- Explore optional dense embeddings, reranking and a hosted API as future work
- Try a bigger corpus and note the eval change

Found a bug? Open an issue, I'll look into it.

## Verified offline walkthrough

This image is a formatted capture of actual local command output. The capture below was taken when **12 tests passed**; the suite now has **13 tests**. A misspelled keyword yields zero BM25 score but retrieves evidence using sparse character-trigram TF-IDF cosine similarity. RRF combines rankings; the answer is extractive with exact citations. No dense semantic embeddings, reranker model, generative LLM, or hosted API was run or implemented in this core.

![Actual typo retrieval result with sparse-vector scores and citation offsets](docs/media/typo-retrieval.jpg)
