"""Rebuild the Chroma vector DB from all clean sources, with smart chunking
for long-form articles and a multilingual embedding model.

Sources ingested (in order):
  1. puerh_data_clean.csv         — Discord messages (one message = one doc)
  2. *_bulk_clean.csv             — long-form articles (chunked)

Chunking strategy:
  - Short docs (<MAX_DOC_CHARS) embed whole.
  - Long docs split into windows of ~TARGET_CHARS with CHUNK_OVERLAP overlap,
    breaking on paragraph/sentence boundaries when possible.

Output collection: tea_chat_history_v2
Embedding model:   paraphrase-multilingual-MiniLM-L12-v2 (handles EN + ZH)

Usage:
  python build_db_v2.py                  # full rebuild
  python build_db_v2.py --limit 200      # smoke test (200 rows per source)
  python build_db_v2.py --skip discord   # skip a source (comma list)
  python build_db_v2.py --reset          # drop collection first
"""
import argparse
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

# Chunking config
MAX_DOC_CHARS = 1200      # if <= this, no chunking
TARGET_CHARS = 900        # ideal chunk size
CHUNK_OVERLAP = 150       # overlap between consecutive chunks
MIN_CHUNK_CHARS = 120     # discard fragments smaller than this

PARA_SPLIT_RE = re.compile(r"\n{2,}|\n")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?\.])\s+|(?<=[。！？])")


def chunk_text(text: str) -> list[str]:
    """Sentence/paragraph-aware sliding window chunker."""
    text = text.strip()
    if len(text) <= MAX_DOC_CHARS:
        return [text]
    # First split into paragraphs, then accumulate
    paras = [p.strip() for p in PARA_SPLIT_RE.split(text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > TARGET_CHARS:
            # paragraph itself too big — split on sentences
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
    # Drop chunks that ended up too small (last chunk often tiny)
    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


# ---------- per-source readers (yield (doc_id, document, metadata)) ----------

def read_discord(path: str, limit: int | None) -> Iterable[tuple[str, str, dict]]:
    if not os.path.exists(path):
        print(f"  [skip] {path}")
        return
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if limit and i >= limit:
                break
            author = (row.get("Author") or "").strip()
            date = (row.get("Date") or "").strip()
            content = (row.get("Content") or "").strip()
            if not content:
                continue
            doc = f"[{date}] {author}: {content}"
            meta = {"source": "Discord", "author": author, "date": date,
                    "forum": "discord", "tid": ""}
            yield (f"discord_{i}", doc, meta)


def read_bulk(path: str, source_prefix: str, limit: int | None) -> Iterable[tuple[str, str, dict]]:
    if not os.path.exists(path):
        print(f"  [skip] {path}")
        return
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if limit and i >= limit:
                break
            title = (row.get("title") or "").strip()
            desc = (row.get("desc") or "").strip()
            if not desc:
                continue
            author = (row.get("author/nickname") or "").strip()
            ts = (row.get("timestamp") or "").strip()
            source = (row.get("source") or source_prefix).strip()
            forum = (row.get("forum") or "").strip()
            tid = (row.get("tid") or "").strip()
            # Build doc body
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
                doc_id = f"{source_prefix}_{i}_{j}"
                meta = {
                    "source": source,
                    "author": author or "",
                    "date": ts or "",
                    "forum": forum or "",
                    "tid": tid or "",
                    "chunk": j,
                    "n_chunks": len(chunks),
                }
                yield (doc_id, chunk, meta)


SOURCES = [
    ("discord",   "puerh_data_clean.csv",          read_discord, None),
    ("marshaln",  "marshaln_bulk_clean.csv",       read_bulk,    "MarshalN"),
    ("teadb",     "teadb_bulk_clean.csv",          read_bulk,    "TeaDB"),
    ("puercn",    "puercn_tea_bulk_clean.csv",     read_bulk,    "Puercn"),
    ("tieba",     "tieba_tea_bulk_clean.csv",      read_bulk,    "Tieba"),
    ("reddit",    "reddit_tea_bulk_clean.csv",     read_bulk,    "Reddit"),
    ("zisha",     "zisha_bulk_clean.csv",          read_bulk,    "Zisha"),
    ("manual",    "manual_bulk_clean.csv",         read_bulk,    "Manual"),
    ("wechat",    "wechat_bulk_clean.csv",         read_bulk,    "WeChat"),
]


def ingest(args: argparse.Namespace) -> None:
    chroma_client = chromadb.PersistentClient(path=DB_PATH)
    if args.reset:
        try:
            chroma_client.delete_collection(name=COLLECTION)
            print(f"Deleted existing collection {COLLECTION!r}.")
        except Exception:
            pass
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME,
        device="cuda",
    )
    collection = chroma_client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=ef,
    )

    skip = set(s.strip() for s in (args.skip or "").split(",") if s.strip())

    docs_buf: list[str] = []
    ids_buf: list[str] = []
    metas_buf: list[dict] = []
    total = 0
    t0 = time.time()

    def flush():
        nonlocal docs_buf, ids_buf, metas_buf, total
        if not docs_buf:
            return
        collection.upsert(documents=docs_buf, ids=ids_buf, metadatas=metas_buf)
        total += len(docs_buf)
        dt = time.time() - t0
        print(f"  +{len(docs_buf):>4}  total={total:>7,}  "
              f"elapsed={dt/60:.1f}min  rate={total/max(dt,1):.1f}/s",
              flush=True)
        docs_buf, ids_buf, metas_buf = [], [], []

    for name, path, reader_fn, prefix in SOURCES:
        if name in skip:
            print(f"[skip] {name}")
            continue
        print(f"\n=== {name}  ({path}) ===", flush=True)
        if reader_fn is read_discord:
            iterator = read_discord(path, args.limit)
        else:
            iterator = read_bulk(path, prefix, args.limit)
        n_src = 0
        for doc_id, doc, meta in iterator:
            docs_buf.append(doc)
            ids_buf.append(doc_id)
            metas_buf.append(meta)
            n_src += 1
            if len(docs_buf) >= BATCH_SIZE:
                flush()
        print(f"  {name}: {n_src} docs queued")
    flush()
    print(f"\nDone. total upserted: {total:,}  "
          f"time: {(time.time()-t0)/60:.1f}min")
    print(f"Collection: {COLLECTION}  at {DB_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="cap rows per source (smoke test)")
    ap.add_argument("--skip", type=str, default="",
                    help="comma list of source names to skip")
    ap.add_argument("--reset", action="store_true",
                    help="drop collection before rebuilding")
    args = ap.parse_args()
    ingest(args)


if __name__ == "__main__":
    main()
