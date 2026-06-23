"""Mine the Internet Archive (Wayback Machine) for historical Tieba thread IDs,
then fetch each thread live via aiotieba.

Why: aiotieba's get_threads only returns the current front-page rotation
(~30 threads/page, capped well before the deep archive). The Wayback Machine
has captured Tieba forum index pages every few months since 2011, each one
listing different threads. Mining those snapshots gives us thousands of
historical tids that the live API no longer exposes.

Pipeline:
  1. For each forum, query Wayback CDX for every archived snapshot of
     `tieba.baidu.com/f?kw=<forum>` (and its &pn= pagination variants).
  2. Fetch each archived page in raw mode (`id_/`) and regex out /p/<tid> links.
  3. Dedupe against the existing `tieba_seen_tids.txt` so we never refetch.
  4. For each new tid, use aiotieba.get_posts to pull title/author/body.
  5. Append rows to `tieba_tea_bulk.csv` with the same schema as fetch_tieba.py.

Usage:
  python fetch_tieba_wayback.py                  # all forums
  python fetch_tieba_wayback.py 普洱茶 紫砂壶    # subset
"""
import asyncio
import csv
import json
import os
import re
import sys
import time
import urllib.parse
from typing import Iterable

import aiotieba
import requests

FORUMS = [
    "普洱茶",
    "普洱",
    "紫砂壶",
    "宜兴紫砂",
    "古树茶",
    "老茶",
]

OUTPUT_FILE = "tieba_tea_bulk.csv"
SEEN_FILE = "tieba_seen_tids.txt"

# CDX is rate-limited; one query per forum-url is the sweet spot.
CDX_URL = "https://web.archive.org/cdx/search/cdx"
WAYBACK_RAW = "https://web.archive.org/web/{ts}id_/{url}"

# Pagination offsets to discover via prefix match (catches /f?kw=X&pn=50 etc.).
PAGE_OFFSETS = [0, 50, 100, 150, 200, 300, 500, 1000]

MIN_BODY_LEN = 20
REPLIES_PER_THREAD = 30
FETCH_DELAY = 0.4              # between aiotieba calls
WAYBACK_DELAY = 0.5            # between Wayback fetches
WAYBACK_TIMEOUT = 60

FIELDNAMES = [
    "author/nickname",
    "title",
    "desc",
    "timestamp",
    "engagement/liked_count",
    "source",
    "forum",
    "tid",
]

UA = "Mozilla/5.0 (compatible; TeaBot-Wayback/1.0)"
TID_RE = re.compile(r"/p/(\d{8,12})")


def load_seen() -> set[int]:
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        return {int(line.strip()) for line in f if line.strip().isdigit()}


def append_seen(tid: int) -> None:
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(f"{tid}\n")


def cdx_snapshots(forum: str) -> list[tuple[str, str]]:
    """Return [(timestamp, original_url), ...] for archived forum pages."""
    forum_q = urllib.parse.quote(forum)
    # Prefix match catches /f?kw=X, /f?kw=X&pn=50, etc.
    params = {
        "url": f"tieba.baidu.com/f?kw={forum_q}",
        "matchType": "prefix",
        "output": "json",
        "filter": "statuscode:200",
        "filter:": "mimetype:text/html",
        "collapse": "timestamp:6",   # one snapshot per ~year per URL
    }
    try:
        r = requests.get(CDX_URL, params=params, timeout=120,
                         headers={"User-Agent": UA})
        r.raise_for_status()
        rows = json.loads(r.text)
    except Exception as e:
        print(f"  CDX error for {forum}: {e}")
        return []

    if not rows or len(rows) < 2:
        return []

    out = []
    for row in rows[1:]:
        ts, original = row[1], row[2]
        # Keep only URLs that look like forum-index pages for OUR forum.
        if f"kw={forum_q}" not in original.lower().replace("%e", "%E"):
            # Case-insensitive contains
            if forum_q.lower() not in original.lower():
                continue
        out.append((ts, original))
    return out


def fetch_archived(ts: str, url: str) -> str:
    raw = WAYBACK_RAW.format(ts=ts, url=url)
    try:
        r = requests.get(raw, timeout=WAYBACK_TIMEOUT,
                         headers={"User-Agent": UA})
        if r.status_code == 200:
            return r.text
    except Exception as e:
        print(f"    fetch error {ts}: {e}")
    return ""


def extract_tids(html: str) -> set[int]:
    return {int(m) for m in TID_RE.findall(html)}


def discover_tids(forum: str) -> set[int]:
    snapshots = cdx_snapshots(forum)
    print(f"  CDX returned {len(snapshots)} snapshots for {forum}")
    found: set[int] = set()
    for i, (ts, url) in enumerate(snapshots, 1):
        html = fetch_archived(ts, url)
        if not html:
            continue
        new_tids = extract_tids(html)
        found |= new_tids
        if i % 10 == 0 or i == len(snapshots):
            print(f"    [{forum}] snapshot {i}/{len(snapshots)}, "
                  f"unique tids so far: {len(found)}")
        time.sleep(WAYBACK_DELAY)
    return found


async def fetch_threads(client: aiotieba.Client, tids: Iterable[int],
                        forum: str, writer: csv.DictWriter,
                        writer_file, seen: set[int]) -> int:
    saved = 0
    skipped = 0
    failed = 0
    tids_list = [t for t in tids if t not in seen]
    print(f"  [{forum}] {len(tids_list)} new tids to fetch")

    for i, tid in enumerate(tids_list, 1):
        try:
            posts = await client.get_posts(tid, pn=1, rn=REPLIES_PER_THREAD)
        except Exception as e:
            print(f"    tid {tid} exception: {e}")
            failed += 1
            await asyncio.sleep(1.0)
            continue

        if posts.err:
            # Deleted / private / locked — mark seen so we never retry.
            append_seen(tid)
            seen.add(tid)
            skipped += 1
            continue

        body_parts = []
        author = ""
        for p in posts.objs:
            txt = (p.text or "").strip()
            if txt:
                body_parts.append(txt)
            if not author and getattr(p, "user", None):
                author = p.user.show_name or p.user.user_name or ""
        desc = "\n".join(body_parts)

        if not author:
            author = "anonymous"
        if len(desc) < MIN_BODY_LEN:
            append_seen(tid)
            seen.add(tid)
            skipped += 1
            continue

        real_forum = posts.forum.fname if posts.forum else forum
        title = posts.thread.title if posts.thread else ""
        created = getattr(posts.thread, "create_time", "") if posts.thread else ""
        reply_n = getattr(posts.thread, "reply_num", 0) if posts.thread else 0

        writer.writerow({
            "author/nickname": author,
            "title": title or "",
            "desc": desc,
            "timestamp": created or "",
            "engagement/liked_count": reply_n or 0,
            "source": f"Tieba_{real_forum}",
            "forum": real_forum,
            "tid": tid,
        })
        writer_file.flush()
        append_seen(tid)
        seen.add(tid)
        saved += 1

        if i % 25 == 0:
            print(f"    [{forum}] {i}/{len(tids_list)}  saved={saved} "
                  f"skipped={skipped} failed={failed}", flush=True)
        await asyncio.sleep(FETCH_DELAY)

    print(f"  [{forum}] done. saved={saved} skipped={skipped} failed={failed}")
    return saved


async def main(forums: list[str]) -> None:
    seen = load_seen()
    print(f"Resume: {len(seen):,} tids already processed.")
    print(f"Forums to mine: {forums}")

    new_file = not os.path.exists(OUTPUT_FILE)
    writer_file = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(writer_file, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    start = time.time()
    try:
        async with aiotieba.Client() as client:
            grand_total = 0
            for forum in forums:
                print(f"\n=== Mining Wayback for forum: {forum} ===")
                tids = discover_tids(forum)
                print(f"  discovered {len(tids)} unique tids from Wayback")
                if not tids:
                    continue
                got = await fetch_threads(client, tids, forum,
                                          writer, writer_file, seen)
                grand_total += got
                print(f"=== {forum}: +{got} new threads ===")
        print(f"\nDone. {grand_total} new threads in {time.time()-start:.0f}s.")
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    selected = sys.argv[1:] if len(sys.argv) > 1 else FORUMS
    asyncio.run(main(selected))
