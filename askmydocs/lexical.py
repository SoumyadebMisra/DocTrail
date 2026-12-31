"""Per-snapshot SQLite BM25 search and reciprocal rank fusion."""

from collections import defaultdict
from contextlib import closing
import re
import sqlite3

STOP_WORDS = frozenset(
    "a an and are as at be but by can do does for from had has have how i if in is it "
    "me my of on or our should so that the their them they this to us was were what "
    "when where which who will with you your".split()
)


def build_lexical(rows):
    # Callers serialize access. Allow the connection to move between I/O workers.
    db = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(chunk_id UNINDEXED, body, source UNINDEXED, tokenize='porter unicode61')")
        db.executemany("INSERT INTO passages VALUES (?, ?, ?)", (
            (identifier, text, identifier.rpartition("#")[0]) for identifier, text in rows
        ))
    except BaseException:
        db.close()
        raise
    return db


def lexical_rank(db, question, *, limit=-1, sources=None):
    words = dict.fromkeys(re.findall(r"[^\W_]+", question.casefold()))
    match = " OR ".join(f'"{word}"' for word in words if word not in STOP_WORDS)
    if not match or (sources is not None and not sources):
        return []
    filters = ""
    parameters = [match]
    if sources is not None:
        filters = " AND source IN (" + ", ".join("?" for _ in sources) + ")"
        parameters.extend(sources)
    parameters.append(limit)
    with closing(db.execute(
        f"SELECT chunk_id FROM passages WHERE passages MATCH ?{filters} ORDER BY bm25(passages), rowid LIMIT ?",
        parameters,
    )) as rows:
        return [row[0] for row in rows]


def reciprocal_rank_fusion(dense_ids, lexical_ids):
    scores = defaultdict(float)
    for ranking in (dense_ids, lexical_ids):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (60 + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)
