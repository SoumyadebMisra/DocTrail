"""Bounded word ranges that prefer paragraph and sentence boundaries."""

from bisect import bisect_left, bisect_right
import re

PARAGRAPH = re.compile(r"\n[ \t]*\n")
SENTENCE_END = re.compile(r"""[.!?]["'’”)\]]*$""")


def _split(start, end, levels, max_words):
    if end - start <= max_words:
        yield start, end
    elif levels:
        boundaries, *finer = levels
        interior = boundaries[bisect_right(boundaries, start):bisect_left(boundaries, end)]
        for left, right in zip([start, *interior], [*interior, end], strict=True):
            yield from _split(left, right, finer, max_words)
    else:
        for left in range(start, end, max_words):
            yield left, min(left + max_words, end)


def recursive_ranges(text, words, *, max_words=100, overlap_words=20):
    if not words:
        return
    paragraphs, sentences = [], []
    for index, (left, right) in enumerate(zip(words, words[1:]), start=1):
        if PARAGRAPH.search(text[left.end():right.start()]):
            paragraphs.append(index)
        if SENTENCE_END.search(left.group()):
            sentences.append(index)

    start = end = 0
    for left, right in _split(0, len(words), (paragraphs, sentences), max_words):
        if right - start > max_words:
            yield start, end
            start = max(left - overlap_words, right - max_words)
        end = right
    yield start, end
