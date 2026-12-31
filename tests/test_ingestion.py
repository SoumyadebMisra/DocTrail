import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from askmydocs.ingestion import load_chunks


class LoadChunksTests(unittest.TestCase):
    def test_loads_both_files_with_relative_sources(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "shipping.txt").write_text("Five days.", encoding="utf-8")
            (folder / "policies").mkdir()
            (folder / "policies" / "returns.md").write_text(
                "International orders can be returned within 30 days.",
                encoding="utf-8",
            )

            records = load_chunks(folder, max_words=4, overlap_words=0)

        self.assertEqual(
            [(record["source"], record["chunk_index"]) for record in records],
            [("policies/returns.md", 0), ("policies/returns.md", 1), ("shipping.txt", 0)],
        )

class TokenPassageTests(unittest.TestCase):
    def test_windows_cross_tokenizer_blocks_and_keep_line_locations(self):
        import re
        from unittest.mock import patch
        from askmydocs.ingestion import token_passages

        def tokenize(text, **_):
            self.assertLessEqual(len(text), 16)
            return {"offset_mapping": [word.span() for word in re.finditer(r"\S+", text)]}

        with patch("askmydocs.ingestion.TOKENIZER_BLOCK_CHARS", 8):
            chunks = list(token_passages("One two\r\nthree four\nfive six seven", tokenizer=tokenize,
                                         max_tokens=4, overlap_tokens=1))

        self.assertEqual(chunks, [
            {"text": "One two\r\nthree four", "start_line": 1, "end_line": 2},
            {"text": "four\nfive six seven", "start_line": 2, "end_line": 3},
        ])

    def test_unbroken_text_is_rejected_before_tokenizer_allocation(self):
        from unittest.mock import Mock, patch
        from askmydocs.ingestion import PassageLimit, token_passages

        tokenizer = Mock()
        with patch("askmydocs.ingestion.TOKENIZER_BLOCK_CHARS", 8):
            with self.assertRaises(PassageLimit):
                list(token_passages("a" * 20, tokenizer=tokenizer, max_tokens=4, overlap_tokens=1))
        tokenizer.assert_not_called()
