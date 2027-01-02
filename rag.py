"""Local lexical + feature-vector retrieval with cited extractive answers."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Mapping

MAX_DOCUMENTS = 100
MAX_FILE_BYTES = 100_000
MAX_CORPUS_BYTES = 2_000_000
MAX_QUERY_CHARS = 2_000
TOKEN = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    source: str
    number: int
    start: int
    end: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}#{self.number}"


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


def grams(text: str) -> Counter:
    """Character trigrams within words provide typo/partial-word matching."""
    out = Counter()
    for word in tokens(text):
        marked = "^" + word + "$"
        out.update(marked[i:i + 3] for i in range(len(marked) - 2))
    return out


def load_corpus(directory: Path) -> dict[str, str]:
    """Only UTF-8 .txt/.md files, no symlinks, within a caller-selected directory."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("corpus must be a real directory")
    documents = {}
    total = 0
    root = directory.resolve()
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
            continue
        # Explicitly skip symlinked ancestors even on platforms whose rglob
        # behavior differs about following directory junctions.
        if any(parent.is_symlink() for parent in path.parents if parent != root):
            continue
        if not path.resolve().is_relative_to(root):
            continue
        if len(documents) >= MAX_DOCUMENTS:
            raise ValueError("corpus document limit exceeded")
        with path.open("rb") as file:
            raw = file.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError("corpus file limit exceeded")
        total += len(raw)
        if total > MAX_CORPUS_BYTES:
            raise ValueError("corpus byte limit exceeded")
        name = path.relative_to(root).as_posix()
        documents[name] = raw.decode("utf-8")
    if not documents:
        raise ValueError("no UTF-8 .txt or .md files found")
    return documents


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def chunk_documents(documents: Mapping[str, str], size: int = 700, overlap: int = 100) -> list[Chunk]:
    if not _is_int(size) or not _is_int(overlap) or not 100 <= size <= 2000 or not 0 <= overlap < size // 2:
        raise ValueError("chunk size must be 100–2000; overlap less than half")
    if len(documents) > MAX_DOCUMENTS:
        raise ValueError("corpus document limit exceeded")
    result = []
    total = 0
    for name, text in sorted(documents.items()):
        if not name or not isinstance(text, str):
            raise ValueError("each document needs a source name and text")
        if len(text.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError("corpus file limit exceeded")
        total += len(text.encode("utf-8"))
        if total > MAX_CORPUS_BYTES:
            raise ValueError("corpus byte limit exceeded")
        start = 0
        number = 1
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                boundary = max(text.rfind(" ", start + size // 2, end),
                               text.rfind("\n", start + size // 2, end))
                if boundary > start:
                    end = boundary
            part = text[start:end]
            if part.strip():
                result.append(Chunk(name, number, start, end, part))
                number += 1
            if end == len(text):
                break
            start = end - overlap
            if start and not text[start - 1].isspace():
                match = re.search(r"\s", text[start:min(end, start + overlap)])
                if match:
                    start += match.start() + 1
    if not result:
        raise ValueError("corpus contains no searchable text")
    return result


def normalize_vector(counts: Counter, idf: dict[str, float]) -> dict[str, float]:
    vector = {g: (1 + math.log(count)) * idf[g] for g, count in counts.items() if g in idf}
    norm = math.sqrt(sum(v * v for v in vector.values()))
    return {g: v / norm for g, v in vector.items()} if norm else {}


def cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())


class HybridIndex:
    def __init__(self, documents: Mapping[str, str], chunk_size: int = 700, overlap: int = 100):
        self.chunks = chunk_documents(documents, chunk_size, overlap)
        self.term_counts = [Counter(tokens(chunk.text)) for chunk in self.chunks]
        self.lengths = [sum(c.values()) for c in self.term_counts]
        self.avg_length = max(1.0, sum(self.lengths) / len(self.chunks))
        self.word_df = Counter(term for counts in self.term_counts for term in counts)
        feature_counts = [grams(chunk.text) for chunk in self.chunks]
        feature_df = Counter(term for counts in feature_counts for term in counts)
        n = len(self.chunks)
        self.idf = {g: 1 + math.log((1 + n) / (1 + df)) for g, df in feature_df.items()}
        self.vectors = [normalize_vector(c, self.idf) for c in feature_counts]

    def bm25(self, query_tokens: list[str], i: int) -> float:
        n = len(self.chunks)
        score = 0.0
        for term in sorted(set(query_tokens)):
            df = self.word_df.get(term, 0)
            tf = self.term_counts[i].get(term, 0)
            if tf:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * self.lengths[i] / self.avg_length))
        return score

    def _query(self, query: str):
        if not isinstance(query, str) or not 1 <= len(query) <= MAX_QUERY_CHARS:
            raise ValueError("query length must be 1–2000 characters")
        query_tokens = tokens(query)
        if not query_tokens:
            raise ValueError("query must contain a word or number")
        return query_tokens, normalize_vector(grams(query), self.idf)

    def _rank(self, scores: list[float], minimum: float) -> list[int]:
        return sorted((i for i, score in enumerate(scores) if score > minimum),
                      key=lambda i: (-scores[i], self.chunks[i].source, self.chunks[i].start))

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict]:
        if not _is_int(top_k) or not _is_int(rrf_k) or not 1 <= top_k <= 20 or not 1 <= rrf_k <= 1000:
            raise ValueError("top_k must be 1–20; rrf_k 1–1000")
        word_query, vector_query = self._query(query)
        lexical = [self.bm25(word_query, i) for i in range(len(self.chunks))]
        vectors = [cosine(vector_query, v) for v in self.vectors]
        # No zero-score entries are promoted into either ranking. A conservative
        # character overlap threshold excludes tiny incidental matches.
        word_rank = self._rank(lexical, 0.0)
        vector_rank = self._rank(vectors, 0.08)
        rank_maps = [{i: rank for rank, i in enumerate(seq, 1)} for seq in (word_rank, vector_rank)]
        fused = {i: sum(1 / (rrf_k + ranks[i]) for ranks in rank_maps if i in ranks)
                 for i in set(word_rank) | set(vector_rank)}
        best = sorted(fused, key=lambda i: (-fused[i], self.chunks[i].source, self.chunks[i].start))[:top_k]
        return [{"citation": self.chunks[i].citation, "source": self.chunks[i].source,
                 "start": self.chunks[i].start, "end": self.chunks[i].end,
                 "text": self.chunks[i].text, "bm25": lexical[i], "cosine": vectors[i],
                 "lexical_rank": rank_maps[0].get(i), "vector_rank": rank_maps[1].get(i),
                 "rrf": fused[i]} for i in best]

    def answer(self, query: str, top_k: int = 5, max_quotes: int = 3) -> dict:
        if not _is_int(max_quotes) or not 1 <= max_quotes <= 5:
            raise ValueError("max_quotes must be 1–5")
        words, vector = self._query(query)
        retrieved = self.search(query, top_k)
        snippets = []
        for rank, hit in enumerate(retrieved):
            # Exact substrings, no rewritten or invented claims.
            for line in re.finditer(r"[^.!?\n]+(?:[.!?]+|(?=\n|$))", hit["text"]):
                raw = line.group()
                snippet = raw.strip()
                if not snippet:
                    continue
                offset = line.start() + len(raw) - len(raw.lstrip())
                lexical = len(set(words) & set(tokens(snippet)))
                similarity = cosine(vector, normalize_vector(grams(snippet), self.idf))
                if not lexical and similarity <= 0.12:
                    continue
                start = hit["start"] + offset
                snippets.append((lexical, similarity, rank, hit["source"], start, snippet, hit["citation"]))
        snippets.sort(key=lambda x: (-x[0], -x[1], x[2], x[3], x[4]))
        quotes = []
        seen = set()
        for _, _, _, source, start, quote, citation in snippets:
            normalized = " ".join(quote.casefold().split())
            if normalized in seen:
                continue
            seen.add(normalized)
            quotes.append({"quote": quote, "citation": citation, "source": source,
                           "start": start, "end": start + len(quote)})
            if len(quotes) == max_quotes:
                break
        return {"status": "extractive" if quotes else "insufficient_evidence",
                "quotes": quotes, "retrieved": retrieved}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-quotes", type=int, default=3)
    args = parser.parse_args(argv)
    try:
        index = HybridIndex(load_corpus(args.corpus))
        print(json.dumps(index.answer(args.query, args.top_k, args.max_quotes), ensure_ascii=False, indent=2))
        return 0
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
