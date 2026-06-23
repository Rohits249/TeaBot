"""Scrape Baidu Tieba forums for tea-related content.

No login required. Outputs CSV in the same schema as fetch_reddit.py so the
existing append_db.py pipeline can ingest it.

Usage: python fetch_tieba.py [pages_per_forum]
"""
import asyncio
import csv
import os
import sys
import time

import aiotieba

FORUMS = [
    "普洱茶",     # Puerh tea (core)
    "普洱",       # Puerh (alt)
    "紫砂壶",     # Yixing teapots (core)
    "宜兴紫砂",   # Yixing zisha
    "古树茶",     # Old-tree tea (puerh-adjacent)
    "老茶",       # Aged tea (puerh-adjacent)
]
OUTPUT_FILE = "tieba_tea_bulk.csv"
SEEN_FILE = "tieba_seen_tids.txt"
DEFAULT_PAGES = 200          # ~30 threads/page => ~6k threads/forum
REPLIES_PER_THREAD = 30      # top N replies appended to thread body
MIN_BODY_LEN = 20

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


def load_seen() -> set[int]:
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        return {int(line.strip()) for line in f if line.strip().isdigit()}


def append_seen(tid: int) -> None:
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(f"{tid}\n")


async def scrape_forum(client: aiotieba.Client, forum: str, max_pages: int,
                       writer: csv.DictWriter, seen: set[int]) -> int:
    saved = 0
    for pn in range(1, max_pages + 1):
        try:
            threads = await client.get_threads(forum, pn=pn)
        except Exception as e:
            print(f"[{forum}] page {pn} list error: {e}; sleeping 10s")
            await asyncio.sleep(10)
            continue

        if not threads.objs:
            print(f"[{forum}] no more threads at page {pn}.")
            break

        for th in threads.objs:
            if th.tid in seen:
                continue

            # Fetch first page of replies to enrich the body.
            try:
                posts = await client.get_posts(th.tid, pn=1, rn=REPLIES_PER_THREAD)
                body_parts = []
                author = ""
                for p in posts.objs:
                    txt = (p.text or "").strip()
                    if txt:
                        body_parts.append(txt)
                    if not author and getattr(p, "user", None):
                        author = p.user.show_name or p.user.user_name or ""
                desc = "\n".join(body_parts)
            except Exception as e:
                print(f"  tid {th.tid} posts error: {e}")
                desc = ""
                author = ""

            if not author:
                author = getattr(th.user, "show_name", "") or getattr(th.user, "user_name", "") or "anonymous"
            if len(desc) < MIN_BODY_LEN:
                append_seen(th.tid)
                seen.add(th.tid)
                continue

            writer.writerow({
                "author/nickname": author,
                "title": th.title or "",
                "desc": desc,
                "timestamp": getattr(th, "create_time", "") or "",
                "engagement/liked_count": getattr(th, "reply_num", 0) or 0,
                "source": f"Tieba_{forum}",
                "forum": forum,
                "tid": th.tid,
            })
            append_seen(th.tid)
            seen.add(th.tid)
            saved += 1

            # Politeness delay so Baidu doesn't throttle us.
            await asyncio.sleep(0.4)

        if pn % 10 == 0:
            print(f"[{forum}] page {pn}/{max_pages}, saved so far: {saved}")
        await asyncio.sleep(1.0)

    return saved


async def main(max_pages: int) -> None:
    seen = load_seen()
    print(f"Resume mode: {len(seen):,} thread IDs already processed.")

    new_file = not os.path.exists(OUTPUT_FILE)
    f = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    start = time.time()
    try:
        async with aiotieba.Client() as client:
            total = 0
            for forum in FORUMS:
                print(f"\n=== Scraping forum: {forum} (up to {max_pages} pages) ===")
                got = await scrape_forum(client, forum, max_pages, writer, seen)
                total += got
                print(f"=== {forum}: +{got} threads ===")
            print(f"\nDone. {total} new threads saved in {time.time()-start:.0f}s.")
            print(f"Output: {OUTPUT_FILE}")
    finally:
        f.close()


if __name__ == "__main__":
    pages = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PAGES
    asyncio.run(main(pages))
