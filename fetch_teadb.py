"""Scrape teadb.org — long-form English puerh/oolong reviews & essays.

teadb.org has no working sitemap (missing SimpleXML on their WP install)
so we walk each /category/<slug>/ archive paginated via /page/N/ to collect
flat post slugs at /<slug>/, then fetch each with trafilatura.

Output schema matches the other fetchers so rebuild_db.py can ingest.

Usage: python fetch_teadb.py
"""
import csv
import os
import re
import sys
import time

import requests
import trafilatura

BASE = "https://teadb.org"
CATEGORIES = [
    "article", "raw-puerh", "ripe-puerh", "oolong", "tea-learning",
    "dancong", "white", "black", "yixing", "tea-vendor-spotlight",
    "tea-reviews",
]
OUTPUT_FILE = "teadb_bulk.csv"
SEEN_FILE = "teadb_seen_urls.txt"
MIN_BODY_LEN = 80
LIST_DELAY = 0.6
POST_DELAY = 0.4
TIMEOUT = 30
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")

# Slugs to ignore (nav, category names, taxonomy, infrastructure)
SKIP_SLUGS = {
    "category", "feed", "comments", "wp-content", "wp-includes",
    "wp-json", "wp-admin", "tag", "author", "page",
    "about", "contact", "privacy", "puerh", "oolong",
}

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

POST_HREF_RE = re.compile(
    r"href=[\"']https?://teadb\.org/([a-z0-9][a-z0-9\-]+)/[\"']",
    re.IGNORECASE,
)
LAST_PAGE_RE = re.compile(r"/page/(\d+)/")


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


def slugs_from_listing(html: str) -> set[str]:
    found = set()
    for m in POST_HREF_RE.finditer(html):
        slug = m.group(1).lower()
        if slug in SKIP_SLUGS:
            continue
        found.add(slug)
    return found


def collect_post_urls() -> list[str]:
    """Walk every category, every page, dedup post slugs."""
    slugs: set[str] = set()
    for cat in CATEGORIES:
        cat_url = f"{BASE}/category/{cat}/"
        html = http_get(cat_url)
        if not html:
            print(f"  [skip] category {cat} not found", flush=True)
            continue
        cat_slugs = slugs_from_listing(html)
        pages = LAST_PAGE_RE.findall(html)
        last = max(int(p) for p in pages) if pages else 1
        print(f"  category {cat}: page 1 → {len(cat_slugs)} slugs, last={last}",
              flush=True)
        for p in range(2, last + 1):
            page_url = f"{BASE}/category/{cat}/page/{p}/"
            page_html = http_get(page_url)
            if not page_html:
                continue
            page_slugs = slugs_from_listing(page_html)
            cat_slugs |= page_slugs
            time.sleep(LIST_DELAY)
        print(f"  category {cat}: total {len(cat_slugs)} slugs", flush=True)
        slugs |= cat_slugs
    print(f"Total unique slugs across categories: {len(slugs)}", flush=True)
    return [f"{BASE}/{s}/" for s in sorted(slugs)]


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
        "author": (meta.author if meta else "") or "TeaDB",
        "body": body,
    }


def main() -> None:
    seen = load_seen()
    print(f"Resume: {len(seen):,} URLs already processed.", flush=True)

    urls = collect_post_urls()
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
                "source": "TeaDB",
                "forum": "teadb",
                "tid": url,
            })
            writer_file.flush()
            append_seen(url)
            seen.add(url)
            saved += 1
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}  saved={saved}", flush=True)
            time.sleep(POST_DELAY)
        print(f"\nDone. {saved} new posts in {time.time()-start:.0f}s.")
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    main()
