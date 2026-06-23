"""Scrape multiple tea-related subreddits via the PullPush archive.

No API keys, no Reddit login. Resumable (tracks seen IDs across runs).
Pulls both posts AND comments because comments are where the gold is.

Usage:
  python fetch_reddit.py                # default subs, deep history
  python fetch_reddit.py puerh tea      # specific subs
"""
import csv
import os
import sys
import time

import requests

SUBREDDITS = [
    "puerh",          # core
    "puer",           # alt spelling
    "YixingTeapots",  # core
    "tea",            # broad; we filter to puerh/yixing keywords
    "ChineseTea",     # broad; filtered
    "GongFuCha",      # broad; filtered
]

# For broad subs we only keep posts/comments that mention puerh or yixing.
FOCUSED_SUBS = {"puerh", "puer", "yixingteapots"}
KEYWORDS = (
    "puerh", "pu-erh", "pu erh", "puer", "sheng", "shou", "shu",
    "yixing", "zisha", "zhuni", "duanni", "hongni",
    "7542", "8582", "7572", "taetea", "menghai", "xiaguan",
    "dayi", "yunnan sourcing", "white2tea", "crimson lotus",
)

OUTPUT_FILE = "reddit_tea_bulk.csv"
STATE_FILE = "reddit_seen_ids.txt"
BATCH_SIZE = 100
PAGES_PER_KIND = 300         # up to 30k items per sub per kind
SLEEP = 1.5
MIN_LEN = 20

FIELDNAMES = [
    "author/nickname",
    "title",
    "desc",
    "timestamp",
    "engagement/liked_count",
    "source",
    "forum",
    "tid",
    "kind",
]


def load_seen() -> set:
    if not os.path.exists(STATE_FILE):
        return set()
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def append_seen(item_id: str) -> None:
    with open(STATE_FILE, "a", encoding="utf-8") as f:
        f.write(f"{item_id}\n")


def fetch(kind: str, sub: str, before):
    """kind = 'submission' or 'comment'."""
    url = (
        f"https://api.pullpush.io/reddit/search/{kind}/"
        f"?subreddit={sub}&size={BATCH_SIZE}&sort=desc&sort_type=created_utc"
    )
    if before:
        url += f"&before={before}"
    r = requests.get(url, headers={"User-Agent": "TeaBot Ingest"}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    return r.json().get("data", [])


def scrape_sub_kind(sub, kind, writer, writer_file, seen):
    saved = 0
    before = None
    consecutive_errors = 0
    for page in range(1, PAGES_PER_KIND + 1):
        try:
            items = fetch(kind, sub, before)
            consecutive_errors = 0
        except Exception as e:
            consecutive_errors += 1
            print(f"  [{sub}/{kind}] page {page} error: {e}; sleeping 15s (err #{consecutive_errors})", flush=True)
            time.sleep(15)
            if consecutive_errors >= 5:
                print(f"  [{sub}/{kind}] too many consecutive errors; moving on.", flush=True)
                break
            continue
        if not items:
            print(f"  [{sub}/{kind}] no more items at page {page}.")
            break

        for it in items:
            iid = it.get("id")
            if not iid or iid in seen:
                continue
            author = it.get("author") or "anonymous"
            score = it.get("score", 0) or 0
            created = it.get("created_utc", "")
            if kind == "submission":
                title = it.get("title", "") or ""
                body = it.get("selftext", "") or ""
            else:
                title = ""
                body = it.get("body", "") or ""
            if body in ("[removed]", "[deleted]"):
                body = ""
            if len(body.strip()) < MIN_LEN:
                seen.add(iid)
                append_seen(iid)
                continue
            if sub.lower() not in FOCUSED_SUBS:
                blob = f"{title}\n{body}".lower()
                if not any(k in blob for k in KEYWORDS):
                    seen.add(iid)
                    append_seen(iid)
                    continue
            writer.writerow({
                "author/nickname": f"u/{author}",
                "title": title,
                "desc": body,
                "timestamp": created,
                "engagement/liked_count": score,
                "source": f"Reddit_{sub}",
                "forum": sub,
                "tid": iid,
                "kind": kind,
            })
            seen.add(iid)
            append_seen(iid)
            saved += 1

        before = items[-1].get("created_utc")
        if not before:
            break
        # Ensure rows hit disk so we can `wc -l` progress externally.
        try:
            writer_file.flush()
        except Exception:
            pass
        # Always log progress so we can see it's alive (nohup-friendly).
        if page == 1 or page % 5 == 0:
            print(f"  [{sub}/{kind}] page {page}/{PAGES_PER_KIND}, +{saved} total, before={before}", flush=True)
        time.sleep(SLEEP)
    return saved


def main():
    subs = [s.lstrip("r/").lower() for s in sys.argv[1:]] or SUBREDDITS
    print(f"Subreddits: {subs}")
    seen = load_seen()
    print(f"Resume: {len(seen):,} IDs already processed.")

    new_file = not os.path.exists(OUTPUT_FILE)
    f = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    start = time.time()
    grand = 0
    try:
        for sub in subs:
            for kind in ("submission", "comment"):
                print(f"\n=== r/{sub} :: {kind} ===")
                got = scrape_sub_kind(sub, kind, writer, f, seen)
                grand += got
                print(f"=== r/{sub}/{kind}: +{got} ===")
    finally:
        f.close()
    print(f"\nALL DONE. +{grand:,} rows in {time.time()-start:.0f}s -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()