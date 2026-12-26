import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rag import load_corpus, MAX_FILE_BYTES


class CorpusTests(unittest.TestCase):
    def test_reads_only_document_files_and_skips_symlinks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "source.txt").write_text("test text", encoding="utf-8")
            (corpus / "ignored.json").write_text("ignore", encoding="utf-8")
            hidden = root / "not-in-corpus.txt"
            hidden.write_text("outside corpus", encoding="utf-8")
            try:
                (corpus / "linked.txt").symlink_to(hidden)
                (corpus / "linked-dir").symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                pass
            self.assertEqual(load_corpus(corpus), {"source.txt": "test text"})

    def test_rejects_oversize_and_bad_encoding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "doc.txt"
            file.write_bytes(b"x" * (MAX_FILE_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "file limit"):
                load_corpus(root)
            file.write_bytes(b"\xff")
            with self.assertRaises(UnicodeError):
                load_corpus(root)

    def test_documented_cli_against_checked_in_corpus(self):
        root = Path(__file__).resolve().parent
        completed = subprocess.run([sys.executable, str(root / "rag.py"),
                                    "--corpus", str(root / "examples" / "corpus"),
                                    "--query", "battery voltage"],
                                   check=True, capture_output=True, text=True, timeout=10)
        result = json.loads(completed.stdout)
        self.assertEqual(result["status"], "extractive")
        self.assertEqual(result["retrieved"][0]["source"], "energy.txt")
        for quote in result["quotes"]:
            source = (root / "examples" / "corpus" / quote["source"]).read_text(encoding="utf-8")
            self.assertEqual(source[quote["start"]:quote["end"]], quote["quote"])


if __name__ == "__main__":
    unittest.main()
