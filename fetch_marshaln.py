"""Scrape marshaln.com — 'A Tea Addict's Journal', the most respected
English-language puerh + gongfu tea blog (~1350 posts, 2006-2025).

Strategy: pull the WordPress sitemap, then fetch each post URL and extract
content with trafilatura. Resumable via marshaln_seen_urls.txt.
Output schema matches the other fetchers so rebuild_db.py can ingest.

Usage: python fetch_marshaln.py
"""
import csv
import os
import re
import sys
import time

import requests
import trafilatura

SITEMAP_INDEX = "https://marshaln.com/wp-sitemap.xml"
OUTPUT_FILE = "marshaln_bulk.csv"
SEEN_FILE = "marshaln_seen_urls.txt"
MIN_BODY_LEN = 80
DELAY = 0.5
TIMEOUT = 30
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")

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


def load_seen() -> set[str]:
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def append_seen(url: str) -> None:
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(url + "\n")


def http_get(url: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.text
            if r.status_code in (404, 410):
                return ""
        except Exception as e:
            wait = 2 ** attempt
            print(f"  GET {url} attempt {attempt+1} failed: {e}; sleep {wait}s",
                  flush=True)
            time.sleep(wait)
    return ""


def collect_post_urls() -> list[str]:
    """Walk wp-sitemap index and return every post URL."""
    index_xml = http_get(SITEMAP_INDEX)
    sub_sitemaps = re.findall(r"<loc>([^<]+)</loc>", index_xml)
    post_sitemaps = [s for s in sub_sitemaps
                     if "posts-post" in s or "posts-page" in s]
    urls: list[str] = []
    for sm in post_sitemaps:
        xml = http_get(sm)
        urls.extend(re.findall(r"<loc>([^<]+)</loc>", xml))
    # The sitemap index itself appears in some sub-sitemap files — drop it.
    return [u for u in urls if u.startswith("https://marshaln.com/")
            and "sitemap" not in u]


def fetch_post(url: str) -> dict | None:
    html = http_get(url)
    if not html:
        return None
    body = trafilatura.extract(html, include_comments=False,
                               include_tables=False, no_fallback=False)
    if not body or len(body) < MIN_BODY_LEN:
        return None
    meta = trafilatura.extract_metadata(html)
    return {
        "title": (meta.title if meta else "") or "",
        "date": (meta.date if meta else "") or "",
        "author": (meta.author if meta else "") or "MarshalN",
        "body": body,
    }


def main() -> None:
    seen = load_seen()
    print(f"Resume: {len(seen):,} URLs already processed.", flush=True)

    urls = collect_post_urls()
    print(f"Sitemap discovered {len(urls)} post URLs.", flush=True)

    todo = [u for u in urls if u not in seen]
    print(f"{len(todo)} new posts to fetch.", flush=True)

    new_file = not os.path.exists(OUTPUT_FILE)
    writer_file = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(writer_file, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    start = time.time()
    saved = 0
    try:
        for i, url in enumerate(todo, 1):
            post = fetch_post(url)
            if not post:
                append_seen(url)
                seen.add(url)
                continue
            writer.writerow({
                "author/nickname": post["author"][:60],
                "title": post["title"],
                "desc": post["body"],
                "timestamp": post["date"],
                "engagement/liked_count": 0,
                "source": "MarshalN",
                "forum": "marshaln",
                "tid": url,
            })
            writer_file.flush()
            append_seen(url)
            seen.add(url)
            saved += 1
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  saved={saved}", flush=True)
            time.sleep(DELAY)
        print(f"\nDone. {saved} new posts in {time.time()-start:.0f}s.")
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    main()
