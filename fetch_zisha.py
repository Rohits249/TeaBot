"""Scrape zisha.com (紫砂之家) — large Chinese yixing teapot / clay /
artist knowledge base. ~37k /knowledge/ articles, ~22k /news/ articles
with sequential integer IDs at /<section>/<N>.shtml.

Strategy: brute-force sweep ID ranges per section, extract with trafilatura.
404s and short pages are skipped and recorded in the seen file so reruns
don't re-probe them. Resume-safe.

Usage:
    python fetch_zisha.py                     # default ranges, both sections
    python fetch_zisha.py knowledge 30000 38000
    python fetch_zisha.py news 20000 22500
"""
import csv
import os
import sys
import time

import requests
import trafilatura

OUTPUT_FILE = "zisha_bulk.csv"
SEEN_FILE = "zisha_seen_urls.txt"
MIN_BODY_LEN = 120
DELAY = 0.4
TIMEOUT = 25
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")

# section -> (low_id, high_id). Latest IDs probed 2026-06-02.
SECTIONS = {
    "knowledge": (1, 37700),
    "news":      (1, 22200),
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


def load_seen() -> set[str]:
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def append_seen(url: str) -> None:
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(url + "\n")


def http_get(url: str, retries: int = 2):
    """Return (status, text). Status -1 means connection error."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=TIMEOUT)
            return r.status_code, r.text
        except Exception as e:
            if attempt == retries - 1:
                print(f"  GET {url} failed: {e}", flush=True)
                return -1, ""
            time.sleep(1.5 * (attempt + 1))
    return -1, ""


def fetch_post(url: str) -> dict | None:
    status, html = http_get(url)
    if status != 200 or not html:
        return None
    body = trafilatura.extract(html, include_comments=False,
                               include_tables=False, no_fallback=False)
    if not body or len(body) < MIN_BODY_LEN:
        return None
    meta = trafilatura.extract_metadata(html)
    return {
        "title": (meta.title if meta else "") or "",
        "date": (meta.date if meta else "") or "",
        "author": (meta.author if meta else "") or "紫砂之家",
        "body": body,
    }


def section_urls(section: str, lo: int, hi: int) -> list[str]:
    return [f"https://www.zisha.com/{section}/{i}.shtml" for i in range(lo, hi + 1)]


def main() -> None:
    args = sys.argv[1:]
    if args:
        if len(args) != 3:
            print("usage: python fetch_zisha.py [section lo hi]")
            sys.exit(1)
        section, lo, hi = args[0], int(args[1]), int(args[2])
        plan = {section: (lo, hi)}
    else:
        plan = SECTIONS

    seen = load_seen()
    print(f"Resume: {len(seen):,} URLs already processed.", flush=True)

    urls: list[str] = []
    for section, (lo, hi) in plan.items():
        urls.extend(section_urls(section, lo, hi))
    todo = [u for u in urls if u not in seen]
    print(f"{len(todo):,} URLs to probe.", flush=True)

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
            if post:
                section = url.split("/")[-2]
                writer.writerow({
                    "author/nickname": post["author"][:60],
                    "title": post["title"],
                    "desc": post["body"],
                    "timestamp": post["date"],
                    "engagement/liked_count": 0,
                    "source": f"Zisha_{section}",
                    "forum": f"zisha_{section}",
                    "tid": url,
                })
                writer_file.flush()
                saved += 1
            append_seen(url)
            seen.add(url)
            if i % 100 == 0:
                rate = i / max(time.time() - start, 1)
                eta = (len(todo) - i) / max(rate, 0.01) / 60
                print(f"  {i}/{len(todo)}  saved={saved}  "
                      f"rate={rate:.1f}/s  eta={eta:.0f}min", flush=True)
            time.sleep(DELAY)
        print(f"\nDone. {saved} new articles in {time.time()-start:.0f}s.")
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    main()
