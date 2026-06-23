"""Scrape puercn.com (茶友网) — a long-running Chinese puerh + teaware portal
with ~150k+ articles indexed sequentially.

Why this site: anti-bot is essentially nil (200 OK with a normal UA), robots.txt
permissive, sitemap-free but every category paginates via ?page=N, and article
bodies extract cleanly with trafilatura. Coverage spans puerh products,
yixing/teaware, knowledge guides, reviews, market news — exactly our domain.

Schema matches fetch_tieba.py / fetch_reddit.py so rebuild_db.py can ingest
without changes (extra columns are ignored by DictReader-based loaders).

Usage:
  python fetch_puercn.py                  # all categories, 50 pages each
  python fetch_puercn.py 100              # all categories, 100 pages each
  python fetch_puercn.py 50 zhishi        # only categories matching 'zhishi'
"""
import csv
import os
import re
import sys
import time
import requests
import trafilatura

# (path, human-readable category tag used in the `source` column)
CATEGORIES = [
    ("/chanpin/puercha/",       "puercha"),       # puerh products / varieties
    ("/chanpin/chaju/",         "chaju"),         # tea ware / yixing
    ("/chanpin/heicha/",        "heicha"),        # dark tea (puerh-adjacent)
    ("/zhishi/",                "zhishi"),        # knowledge base (root)
    ("/zhishi/xuangou/",        "zhishi_xuangou"),# how to choose
    ("/zhishi/chongpao/",       "zhishi_chongpao"),# brewing
    ("/zhishi/cunchu/",         "zhishi_cunchu"), # storage
    ("/zhishi/pinjian/",        "zhishi_pinjian"),# tasting
    ("/ceping/puerchapingce/",  "ceping_puer"),   # puerh reviews
    ("/ceping/heichapingce/",   "ceping_heicha"),
    ("/news/toutiao/",          "news_toutiao"),  # headlines
    ("/news/zixun/",            "news_zixun"),    # news
    ("/news/redian/",           "news_redian"),   # hot topics
    ("/hangqing/",              "hangqing"),      # market info
]

BASE = "https://www.puercn.com"
OUTPUT_FILE = "puercn_tea_bulk.csv"
SEEN_FILE = "puercn_seen_urls.txt"
DEFAULT_PAGES = 50
MIN_BODY_LEN = 80           # filter sales blurbs / index stubs
LIST_DELAY = 0.6
ARTICLE_DELAY = 0.4
TIMEOUT = 45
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
    "tid",        # we put article URL here so the existing schema still works
]

# Article URLs look like /news/<cat>/<digits>.html or /zhishi/<cat>/<digits>.html
ARTICLE_RE = re.compile(r'href=["\'](/(?:news|zhishi|ceping|chanpin|hangqing)/[a-z0-9_]+/\d{4,8}\.html)["\']')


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
                # site declares utf-8 but requests sometimes guesses gbk
                r.encoding = "utf-8"
                return r.text
            if r.status_code == 404:
                return ""
        except Exception as e:
            wait = 2 ** attempt
            print(f"    GET {url} attempt {attempt+1} failed: {e}; sleep {wait}s",
                  flush=True)
            time.sleep(wait)
    return ""


def list_articles(path: str, max_pages: int) -> list[str]:
    """Return absolute article URLs found across paginated category pages."""
    found: list[str] = []
    seen_in_cat: set[str] = set()
    empty_pages = 0
    for page in range(1, max_pages + 1):
        # puercn pagination is /<cat>/pN/ (NOT ?page=N — that is ignored)
        url = f"{BASE}{path}" if page == 1 else f"{BASE}{path}p{page}/"
        html = http_get(url)
        if not html:
            empty_pages += 1
            if empty_pages >= 2:
                break
            continue
        empty_pages = 0
        page_urls = []
        for rel in ARTICLE_RE.findall(html):
            full = BASE + rel
            if full not in seen_in_cat:
                seen_in_cat.add(full)
                page_urls.append(full)
        if not page_urls:
            # likely past the end of pagination
            print(f"    {path}?page={page}: no new articles; stopping",
                  flush=True)
            break
        found.extend(page_urls)
        if page % 10 == 0:
            print(f"    {path} page {page}: cumulative={len(found)}",
                  flush=True)
        time.sleep(LIST_DELAY)
    return found


def fetch_article(url: str) -> dict | None:
    html = http_get(url)
    if not html:
        return None
    body = trafilatura.extract(html, include_comments=False,
                               include_tables=False, no_fallback=False)
    if not body or len(body) < MIN_BODY_LEN:
        return None
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta else "") or ""
    date = (meta.date if meta else "") or ""
    author = (meta.author if meta else "") or "puercn"
    return {"title": title, "body": body, "date": date, "author": author}


def main(max_pages: int, filter_substr: str | None) -> None:
    seen = load_seen()
    print(f"Resume: {len(seen):,} article URLs already processed.", flush=True)

    cats = CATEGORIES
    if filter_substr:
        cats = [c for c in cats if filter_substr in c[0] or filter_substr in c[1]]
        print(f"Filter '{filter_substr}' -> {len(cats)} categories", flush=True)

    new_file = not os.path.exists(OUTPUT_FILE)
    writer_file = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(writer_file, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    start = time.time()
    grand_total = 0
    try:
        for path, tag in cats:
            print(f"\n=== Category: {tag}  ({path}) ===", flush=True)
            urls = list_articles(path, max_pages)
            urls = [u for u in urls if u not in seen]
            print(f"  {len(urls)} new articles to fetch", flush=True)
            saved = 0
            for i, url in enumerate(urls, 1):
                article = fetch_article(url)
                if not article:
                    append_seen(url)
                    seen.add(url)
                    continue
                writer.writerow({
                    "author/nickname": article["author"][:60],
                    "title": article["title"],
                    "desc": article["body"],
                    "timestamp": article["date"],
                    "engagement/liked_count": 0,
                    "source": f"Puercn_{tag}",
                    "forum": tag,
                    "tid": url,
                })
                writer_file.flush()
                append_seen(url)
                seen.add(url)
                saved += 1
                if i % 25 == 0:
                    print(f"    {tag}: {i}/{len(urls)}  saved={saved}",
                          flush=True)
                time.sleep(ARTICLE_DELAY)
            print(f"=== {tag}: +{saved} new articles ===", flush=True)
            grand_total += saved
        print(f"\nDone. {grand_total} new articles in {time.time()-start:.0f}s.",
              flush=True)
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    pages = DEFAULT_PAGES
    flt = None
    args = sys.argv[1:]
    if args and args[0].isdigit():
        pages = int(args[0])
        args = args[1:]
    if args:
        flt = args[0]
    main(pages, flt)
