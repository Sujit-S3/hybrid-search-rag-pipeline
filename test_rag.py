import math
import unittest

from rag import HybridIndex, chunk_documents, cosine, normalize_vector
from collections import Counter


DOCS = {
    "energy.txt": "The fictional Aurora field station uses a battery array to store solar power. Technicians inspect the battery voltage each morning. When power is scarce, the station prioritizes its communication beacon.",
    "water.md": "# Water system\nA sealed reservoir supplies water to the Aurora field station. A mesh filter removes sediment before water reaches the laboratory. Staff inspect the reservoir once per week.",
    "comms.txt": "The Aurora field station transmits a telemetry packet every ten minutes. Its communication beacon uses an antenna mounted on the northern observation tower. The packet contains air temperature and equipment status."
}


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = HybridIndex(DOCS)

    def test_lexical_rank(self):
        hits = self.index.search("reservoir", top_k=3)
        self.assertEqual(hits[0]["source"], "water.md")
        self.assertEqual(hits[0]["lexical_rank"], 1)
        self.assertGreater(hits[0]["bm25"], 0)

    def test_typo_hits_actual_vector_rank(self):
        hits = self.index.search("batterry", top_k=3)
        self.assertEqual(hits[0]["source"], "energy.txt")
        self.assertEqual(hits[0]["bm25"], 0)
        self.assertIsNone(hits[0]["lexical_rank"])
        self.assertEqual(hits[0]["vector_rank"], 1)
        self.assertGreater(hits[0]["cosine"], 0.08)

    def test_rrf_is_mathematically_exact(self):
        for hit in self.index.search("communication beacon", top_k=5, rrf_k=10):
            expected = sum(1 / (10 + rank) for rank in
                           (hit["lexical_rank"], hit["vector_rank"]) if rank is not None)
            self.assertAlmostEqual(hit["rrf"], expected)

    def test_stable_tie_order(self):
        docs = {"z": "the same packet", "a": "the same packet"}
        forward = HybridIndex(docs).search("packet")
        reversed_input = HybridIndex(dict(reversed(list(docs.items())))).search("packet")
        self.assertEqual(forward, reversed_input)
        self.assertEqual([h["source"] for h in forward], ["a", "z"])

    def test_quotes_are_exactly_cited(self):
        result = self.index.answer("battery voltage")
        self.assertEqual(result["status"], "extractive")
        self.assertTrue(result["quotes"])
        for q in result["quotes"]:
            self.assertEqual(DOCS[q["source"]][q["start"]:q["end"]], q["quote"])
            self.assertTrue(q["citation"].startswith(q["source"] + "#"))
        for hit in result["retrieved"]:
            self.assertEqual(DOCS[hit["source"]][hit["start"]:hit["end"]], hit["text"])

    def test_unsupportable_query_abstains(self):
        result = self.index.answer("zzzzzzzzzzzz")
        self.assertEqual(result, {"status": "insufficient_evidence", "quotes": [], "retrieved": []})

    def test_query_and_corpus_limits(self):
        with self.assertRaises(ValueError):
            self.index.search("")
        with self.assertRaises(ValueError):
            self.index.search("abc", top_k=0)
        with self.assertRaises(ValueError):
            self.index.answer("abc", max_quotes=9)
        with self.assertRaises(ValueError):
            HybridIndex({"x": " "})
        with self.assertRaises(ValueError):
            chunk_documents({"x": "a"}, size=100, overlap=50)

    def test_rejects_non_integer_limits(self):
        # Floats/bools used to slip past range checks and fail later
        # (or silently act as 1), instead of raising a clear ValueError.
        for call in (
            lambda: self.index.search("battery", top_k=5.0),
            lambda: self.index.search("battery", top_k=True),
            lambda: self.index.search("battery", rrf_k=60.0),
            lambda: self.index.answer("battery", max_quotes=2.0),
            lambda: chunk_documents({"x": "hello"}, size=700.0),
            lambda: chunk_documents({"x": "hello"}, overlap=False),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_multi_chunk_offsets(self):
        text = ("Alpha beta gamma. Delta epsilon. " * 70).strip()
        chunks = chunk_documents({"long": text}, size=100, overlap=20)
        self.assertGreater(len(chunks), 10)
        for i, chunk in enumerate(chunks):
            self.assertEqual(text[chunk.start:chunk.end], chunk.text)
            self.assertEqual(chunk.number, i + 1)
            if i:
                self.assertGreater(chunk.start, chunks[i - 1].start)
                self.assertLessEqual(chunk.start, chunks[i - 1].end)
        self.assertEqual(chunks[-1].end, len(text))

    def test_tfidf_cosine_math(self):
        v = normalize_vector(Counter({"a": 2, "b": 1}), {"a": 1.0, "b": 2.0})
        self.assertAlmostEqual(sum(x*x for x in v.values()), 1)
        self.assertAlmostEqual(cosine(v, v), 1)
        self.assertAlmostEqual(cosine(v, {"x": 1}), 0)


if __name__ == "__main__":
    unittest.main()
