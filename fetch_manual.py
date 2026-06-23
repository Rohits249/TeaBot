"""Ingest arbitrary URLs into the knowledge base.

Use case: your friend (or you) finds a great WeChat 公众号 article, a Xiaohongshu
share link, a blog post, etc. Paste the URL into urls.txt (one per line, lines
starting with # are comments) and run this script. trafilatura extracts the
main body, schema matches the other fetchers so rebuild_db.py ingests it.

Usage:
  python fetch_manual.py                  # reads from urls.txt
  python fetch_manual.py my_links.txt     # custom file
  python fetch_manual.py - <<< "https://..."   # stdin
"""
import csv
import os
import sys
import time
import urllib.parse

import requests
import trafilatura

OUTPUT_FILE = "manual_bulk.csv"
SEEN_FILE = "manual_seen_urls.txt"
MIN_BODY_LEN = 80
TIMEOUT = 30
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")

FIELDNAMES = [
    "author/nickname", "title", "desc", "timestamp",
    "engagement/liked_count", "source", "forum", "tid",
]


def load_seen() -> set[str]:
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def append_seen(url: str) -> None:
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(url + "\n")


def domain_tag(url: str) -> str:
    host = urllib.parse.urlparse(url).netloc.lower()
    if "weixin.qq.com" in host or "mp.weixin" in host:
        return "WeChat"
    if "xiaohongshu" in host or "xhslink" in host:
        return "Xiaohongshu"
    if "zhihu.com" in host:
        return "Zhihu"
    if "douban.com" in host:
        return "Douban"
    if "tieba.baidu.com" in host:
        return "Tieba"
    return "Manual_" + host.replace(".", "_")


def read_urls(path: str) -> list[str]:
    if path == "-":
        lines = sys.stdin.read().splitlines()
    else:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    urls = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def main(path: str) -> None:
    urls = read_urls(path)
    print(f"Loaded {len(urls)} URLs from {path}", flush=True)

    seen = load_seen()
    todo = [u for u in urls if u not in seen]
    print(f"{len(todo)} new URLs to ingest "
          f"({len(urls) - len(todo)} already done).", flush=True)

    new_file = not os.path.exists(OUTPUT_FILE)
    writer_file = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(writer_file, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    saved = 0
    failed = 0
    try:
        for i, url in enumerate(todo, 1):
            try:
                r = requests.get(url, headers={"User-Agent": UA},
                                 timeout=TIMEOUT, allow_redirects=True)
            except Exception as e:
                print(f"  [{i}/{len(todo)}] FAIL fetch: {e}  {url}",
                      flush=True)
                failed += 1
                continue
            if r.status_code != 200:
                print(f"  [{i}/{len(todo)}] HTTP {r.status_code}  {url}",
                      flush=True)
                append_seen(url)
                seen.add(url)
                failed += 1
                continue
            body = trafilatura.extract(r.text, include_comments=False,
                                       include_tables=False, no_fallback=False)
            if not body or len(body) < MIN_BODY_LEN:
                print(f"  [{i}/{len(todo)}] body too short ({len(body or '')} chars)  {url}",
                      flush=True)
                append_seen(url)
                seen.add(url)
                failed += 1
                continue
            meta = trafilatura.extract_metadata(r.text)
            title = (meta.title if meta else "") or url
            date = (meta.date if meta else "") or ""
            author = (meta.author if meta else "") or "manual"
            tag = domain_tag(r.url)
            writer.writerow({
                "author/nickname": author[:60],
                "title": title,
                "desc": body,
                "timestamp": date,
                "engagement/liked_count": 0,
                "source": tag,
                "forum": tag.lower(),
                "tid": r.url,
            })
            writer_file.flush()
            append_seen(url)
            seen.add(url)
            saved += 1
            print(f"  [{i}/{len(todo)}] OK ({len(body)} chars) {tag}: {title[:60]}",
                  flush=True)
            time.sleep(0.5)
        print(f"\nDone. saved={saved}  failed={failed}")
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "urls.txt"
    if src != "-" and not os.path.exists(src):
        print(f"No input file at {src}. Create one with one URL per line.")
        print("Example:")
        print("  echo 'https://mp.weixin.qq.com/s/abc123' > urls.txt")
        sys.exit(1)
    main(src)
