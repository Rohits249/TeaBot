"""Incrementally ingest newly scraped Tieba aged-tea threads into Chroma.

Diffs the current `tieba_tea_bulk_clean.csv` against the pre-scrape snapshot
(`tieba_tea_bulk_clean.pre_aged.csv`) by tid, then chunks + embeds + upserts
only the new rows into the `tea_chat_history_v2` collection.

Avoids re-embedding the existing ~145k Tieba chunks (which would take hours).

Usage:
  # 1. Run fetch_tieba_aged.py until satisfied; stop with Ctrl+C.
  # 2. python clean_bulk.py            (rebuilds tieba_tea_bulk_clean.csv)
  # 3. python append_tieba_aged.py     (this script)
  # 4. rm bm25_cache.pkl               (so teabot rebuilds BM25 next start)
"""
import csv
import os
import re
import sys
import time
from typing import Iterable

import chromadb
from chromadb.utils import embedding_functions

csv.field_size_limit(sys.maxsize)

DB_PATH = "./tea_database"
COLLECTION = "tea_chat_history_v2"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
BATCH_SIZE = 256

NEW_CLEAN = "tieba_tea_bulk_clean.csv"
SNAPSHOT  = "tieba_tea_bulk_clean.pre_aged.csv"

# Chunking config — must match build_db_v2.py
MAX_DOC_CHARS = 1200
TARGET_CHARS = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 120

PARA_SPLIT_RE = re.compile(r"\n{2,}|\n")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?\.])\s+|(?<=[。！？])")


def chunk_text(text: str) -> list[str]:
    text = text.strip()
    if len(text) <= MAX_DOC_CHARS:
        return [text]
    paras = [p.strip() for p in PARA_SPLIT_RE.split(text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > TARGET_CHARS:
            if buf:
                chunks.append(buf.strip())
                buf = buf[-CHUNK_OVERLAP:] if len(buf) > CHUNK_OVERLAP else ""
            sents = [s for s in SENT_SPLIT_RE.split(p) if s and s.strip()]
            for s in sents:
                if len(buf) + len(s) + 1 > TARGET_CHARS and buf:
                    chunks.append(buf.strip())
                    buf = buf[-CHUNK_OVERLAP:] if len(buf) > CHUNK_OVERLAP else ""
                buf = (buf + " " + s).strip() if buf else s
            continue
        if len(buf) + len(p) + 1 > TARGET_CHARS and buf:
            chunks.append(buf.strip())
            buf = buf[-CHUNK_OVERLAP:] if len(buf) > CHUNK_OVERLAP else ""
        buf = (buf + "\n" + p).strip() if buf else p
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def load_tids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    tids: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t = (row.get("tid") or "").strip()
            if t:
                tids.add(t)
    return tids


def iter_new_rows(seen_tids: set[str]) -> Iterable[tuple[str, str, dict]]:
    if not os.path.exists(NEW_CLEAN):
        print(f"[fatal] missing {NEW_CLEAN}")
        return
    with open(NEW_CLEAN, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = (row.get("tid") or "").strip()
            if not tid or tid in seen_tids:
                continue
            desc = (row.get("desc") or "").strip()
            if not desc:
                continue
            title = (row.get("title") or "").strip()
            author = (row.get("author/nickname") or "").strip()
            ts = (row.get("timestamp") or "").strip()
            source = (row.get("source") or "Tieba").strip()
            forum = (row.get("forum") or "").strip()
            header_bits = []
            if author:
                header_bits.append(f"Author: {author}")
            if ts:
                header_bits.append(f"Date: {ts}")
            if source:
                header_bits.append(f"Source: {source}")
            header = " | ".join(header_bits)
            full = f"{header}\nTitle: {title}\n\n{desc}" if title else f"{header}\n\n{desc}"
            chunks = chunk_text(full)
            for j, chunk in enumerate(chunks):
                doc_id = f"tieba_aged_{tid}_{j}"
                meta = {
                    "source": source,
                    "author": author or "",
                    "date": ts or "",
                    "forum": forum or "",
                    "tid": tid,
                    "chunk": j,
                    "n_chunks": len(chunks),
                }
                yield (doc_id, chunk, meta)


def main() -> None:
    print(f"Loading pre-scrape tid snapshot from {SNAPSHOT}...")
    seen = load_tids(SNAPSHOT)
    print(f"  pre-scrape tids: {len(seen):,}")

    print(f"Diffing against {NEW_CLEAN}...")
    new_total = sum(1 for _ in iter_new_rows(seen))  # count first for ETA
    print(f"  new rows to ingest: {new_total:,}")
    if not new_total:
        print("Nothing to ingest. Exiting.")
        return

    print(f"Opening collection {COLLECTION!r} (cuda embedder)...")
    client = chromadb.PersistentClient(path=DB_PATH)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME, device="cuda",
    )
    coll = client.get_or_create_collection(name=COLLECTION, embedding_function=ef)
    print(f"  current count: {coll.count():,}")

    docs_buf: list[str] = []
    ids_buf:  list[str] = []
    metas_buf: list[dict] = []
    added = 0
    t0 = time.time()

    def flush():
        nonlocal docs_buf, ids_buf, metas_buf, added
        if not docs_buf:
            return
        coll.upsert(documents=docs_buf, ids=ids_buf, metadatas=metas_buf)
        added += len(docs_buf)
        dt = time.time() - t0
        print(f"  +{len(docs_buf):>4}  added={added:>7,}  "
              f"elapsed={dt/60:.1f}min  rate={added/max(dt,1):.1f}/s",
              flush=True)
        docs_buf, ids_buf, metas_buf = [], [], []

    for doc_id, doc, meta in iter_new_rows(seen):
        docs_buf.append(doc)
        ids_buf.append(doc_id)
        metas_buf.append(meta)
        if len(docs_buf) >= BATCH_SIZE:
            flush()
    flush()

    print(f"\nDone. Added {added:,} new chunks.")
    print(f"  new collection count: {coll.count():,}")
    print("Remember: rm bm25_cache.pkl so teabot rebuilds the lexical index.")


if __name__ == "__main__":
    main()
