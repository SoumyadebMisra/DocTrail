"""Read documents and preserve source locations for workspace passages."""

from bisect import bisect_right
from itertools import islice
from functools import partial
from pathlib import Path
import re

from askmydocs.chunking import chunk_text
from askmydocs.pdf import pdf_pages
from askmydocs.recursive import recursive_ranges
from askmydocs.tables import TABLE_EXTENSIONS, is_table, table_passages

TEXT_EXTENSIONS = (".md", ".txt")
BINARY_EXTENSIONS = (".pdf", *TABLE_EXTENSIONS)
SUPPORTED_EXTENSIONS = (*TEXT_EXTENSIONS, *BINARY_EXTENSIONS)


MAX_PASSAGES = 2_000
DEFAULT_MAX_WORDS = 100
DEFAULT_OVERLAP_WORDS = 20


def fixed_ranges(_text, words, *, max_words, overlap_words):
    for start in range(0, len(words), max_words - overlap_words):
        end = min(start + max_words, len(words))
        yield start, end
        if end == len(words):
            break


def page_passages(text, *, recursive=False, split=None, max_words=DEFAULT_MAX_WORDS, overlap_words=DEFAULT_OVERLAP_WORDS):
    if max_words <= 0 or not 0 <= overlap_words < max_words:
        raise ValueError("Require word chunk size > 0 and 0 <= overlap < chunk size.")
    splitter = split or (recursive_ranges if recursive else fixed_ranges)
    words = list(re.finditer(r"\S+", text))
    line_ends = [match.start() for match in re.finditer(r"\r\n|\r|\n", text)]
    for start, end in splitter(text, words, max_words=max_words, overlap_words=overlap_words):
        yield {
            "text": " ".join(word.group() for word in words[start:end]),
            "start_line": bisect_right(line_ends, words[start].start()) + 1,
            "end_line": bisect_right(line_ends, words[end - 1].start()) + 1,
        }


def token_windows(offsets, max_tokens, overlap_tokens):
    """Yield source character ranges and token counts for overlapping token windows."""
    yield from stream_windows(iter(offsets), max_tokens, overlap_tokens)


# Whitespace is a boundary for both supported MiniLM BERT tokenizers.
TOKENIZER_BLOCK_CHARS = 16_384
_ASCII_WHITESPACE = re.compile(r"[ \t\r\n]")
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def token_offsets(text, tokenizer):
    start = 0
    while start < len(text):
        end = min(start + TOKENIZER_BLOCK_CHARS, len(text))
        if end < len(text):
            # Prefer the next word boundary. Bound the search for minified or malformed text.
            boundary = _ASCII_WHITESPACE.search(text, end, min(end + TOKENIZER_BLOCK_CHARS, len(text)))
            if boundary is None:
                if len(text) - start > 2 * TOKENIZER_BLOCK_CHARS:
                    raise PassageLimit(
                        "This text contains a span too long to tokenize safely. Add whitespace or line breaks."
                    )
                end = len(text)
            else:
                end = boundary.end()
        result = tokenizer(
            text[start:end], add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False,
        )
        for left, right in result["offset_mapping"]:
            yield start + left, start + right
        start = end


def stream_windows(offsets, max_tokens, overlap_tokens):
    if max_tokens <= 0 or not 0 <= overlap_tokens < max_tokens:
        raise ValueError("Require token chunk size > 0 and 0 <= overlap < chunk size.")
    pending = list(islice(offsets, max_tokens))
    while pending:
        yield pending[0][0], pending[-1][1], len(pending)
        # Read a new token before emitting an overlapping tail.
        new_tokens = list(islice(offsets, max_tokens - overlap_tokens))
        if not new_tokens:
            break
        pending = pending[max_tokens - overlap_tokens:] + new_tokens


def line_lookup(text):
    line = 1
    breaks = _LINE_BREAK.finditer(text)
    current = next(breaks, None)

    def line_at(position):
        nonlocal line, current
        while current is not None and current.start() <= position:
            line += 1
            current = next(breaks, None)
        return line

    return line_at


def token_passages(text, *, tokenizer, max_tokens, overlap_tokens):
    start_line, end_line = line_lookup(text), line_lookup(text)
    for start, end, _ in token_windows(token_offsets(text, tokenizer), max_tokens, overlap_tokens):
        yield {"text": text[start:end], "start_line": start_line(start), "end_line": end_line(end - 1)}


recursive_page_passages = partial(page_passages, recursive=True)


def document_passages(path: str, content: str | bytes, *, text_chunks=page_passages,
                      pdf_chunks=recursive_page_passages, read_pdf=pdf_pages):
    if is_table(path):
        for index, chunk in enumerate(table_passages(content, path)):
            yield {**chunk, "source": path, "chunk_index": index}
        return
    is_pdf = isinstance(content, bytes)
    pages = read_pdf(content, path) if is_pdf else (content,)
    split = pdf_chunks if is_pdf else text_chunks
    index = 0
    for page, text in enumerate(pages, start=1):
        for chunk in split(text):
            if is_pdf:
                chunk["page"] = page
            yield {**chunk, "source": path, "chunk_index": index}
            index += 1


class PassageLimit(ValueError):
    pass


def snapshot_passages(documents, *, text_chunks=page_passages, pdf_chunks=recursive_page_passages, read_pdf=pdf_pages):
    chunks = []
    for path, content in documents.items():
        for chunk in document_passages(path, content, text_chunks=text_chunks, pdf_chunks=pdf_chunks, read_pdf=read_pdf):
            if len(chunks) == MAX_PASSAGES:
                raise PassageLimit(f"The snapshot exceeds the {MAX_PASSAGES:,}-passage indexing limit.")
            chunks.append(chunk)
    return chunks


def load_chunks(folder: Path, max_words: int, overlap_words: int) -> list[dict]:
    """Apply configurable windows to text and the workspace's recursive policy to PDFs."""
    chunks = []
    for file in sorted(folder.rglob("*")):
        suffix = file.suffix.lower()
        if not file.is_file() or suffix not in SUPPORTED_EXTENSIONS:
            continue
        source = file.relative_to(folder).as_posix()
        if suffix in BINARY_EXTENSIONS:
            chunks.extend(document_passages(source, file.read_bytes()))
        else:
            text = file.read_text(encoding="utf-8")
            chunks.extend({"text": chunk, "source": source, "chunk_index": index}
                          for index, chunk in enumerate(chunk_text(text, max_words, overlap_words)))
    return chunks
