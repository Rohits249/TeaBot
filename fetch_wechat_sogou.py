"""Scrape WeChat 公众号 (official account) articles via Sogou's WeChat search
index — the only public surface that lists mp.weixin.qq.com articles.

How it works:
  1. For each query, GET weixin.sogou.com/weixin?type=2&query=...&page=N
  2. Parse result cards: extract title + the /link?url=... redirect token
  3. Follow the redirect — Sogou returns an HTML stub with a JS-built
     mp.weixin.qq.com signed URL (valid ~10 minutes). Reconstruct it.
  4. Fetch the article, extract with trafilatura, write CSV row.

Caveats:
  - Sogou rate-limits after ~5-10 pages per query / few hundred requests.
    On 429/302-to-antispider, sleep and continue with next query.
  - Some signed URLs expire by the time we fetch — skip silently.

Usage:
  python fetch_wechat_sogou.py                 # all default queries
  python fetch_wechat_sogou.py 普洱茶 紫砂壶   # custom queries
"""
import csv
import html
import os
import re
import sys
import time
import urllib.parse

import requests
import trafilatura

QUERIES = [
    # Puerh fundamentals
    "普洱茶", "普洱生茶", "普洱熟茶", "古树普洱", "古树茶",
    "老班章", "冰岛普洱", "易武茶", "勐海茶", "下关沱茶", "大益普洱",
    "山头茶", "新茶老茶", "普洱茶仓储", "干仓湿仓",
    # Yixing / teaware
    "紫砂壶", "宜兴紫砂", "朱泥", "段泥", "底槽清", "本山绿泥",
    "顾景舟", "紫砂壶开壶", "紫砂泥料",
    # Tasting / brewing
    "普洱茶冲泡", "盖碗冲泡", "工夫茶",
]

OUTPUT_FILE = "wechat_bulk.csv"
SEEN_FILE = "wechat_seen_urls.txt"
MAX_PAGES = 10           # Sogou caps at ~10 pages per query
MIN_BODY_LEN = 120
LIST_DELAY = 4.0         # Sogou is sensitive — be slow
ARTICLE_DELAY = 2.5      # spacing between redirect resolutions
RESOLVE_TIMEOUT = 20
TIMEOUT = 30
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")

FIELDNAMES = [
    "author/nickname", "title", "desc", "timestamp",
    "engagement/liked_count", "source", "forum", "tid",
]

LINK_RE = re.compile(r'href="(/link\?url=[^"]+)"')
TITLE_RE = re.compile(
    r'<a[^>]*uigs="article_title[^"]*"[^>]*>(.*?)</a>', re.S)
ACCOUNT_RE = re.compile(
    r'<a[^>]*uigs="article_account[^"]*"[^>]*>(.*?)</a>', re.S)
JS_URL_RE = re.compile(r"url\s*\+=\s*'([^']+)'")


def load_seen() -> set[str]:
    if not os.path.exists(SEEN_FILE):
        return set()
    with open(SEEN_FILE, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def append_seen(key: str) -> None:
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(key + "\n")


def strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def search_page(session: requests.Session, query: str, page: int):
    q = urllib.parse.quote(query)
    url = f"https://weixin.sogou.com/weixin?type=2&query={q}&page={page}"
    r = session.get(url, timeout=TIMEOUT)
    if r.status_code != 200 or "antispider" in r.url:
        return None
    return r.text


def parse_results(html_text: str) -> list[dict]:
    """Return [{'title':..., 'account':..., 'redir':...}, ...]"""
    links = LINK_RE.findall(html_text)
    titles = TITLE_RE.findall(html_text)
    accounts = ACCOUNT_RE.findall(html_text)
    out = []
    for i, redir in enumerate(links):
        out.append({
            "redir": html.unescape(redir),
            "title": strip_tags(titles[i]) if i < len(titles) else "",
            "account": strip_tags(accounts[i]) if i < len(accounts) else "",
        })
    return out


def resolve_mp_url(session: requests.Session, redir: str) -> str:
    """Sogou redirect -> real mp.weixin.qq.com signed URL."""
    try:
        r = session.get("https://weixin.sogou.com" + redir,
                        timeout=RESOLVE_TIMEOUT)
    except Exception:
        return ""
    if r.status_code != 200:
        return ""
    parts = JS_URL_RE.findall(r.text)
    if not parts:
        return ""
    candidate = "".join(parts)
    # When Sogou throttles, the JS template degrades to just
    # "src='3'" / "new='1'" snippets with no host — reject those.
    if not candidate.startswith("http") or "mp.weixin.qq.com" not in candidate:
        return ""
    return candidate


def fetch_article(session: requests.Session, mp_url: str) -> dict | None:
    try:
        r = session.get(mp_url, timeout=TIMEOUT)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    body = trafilatura.extract(r.text, include_comments=False,
                               include_tables=False)
    if not body or len(body) < MIN_BODY_LEN:
        return None
    meta = trafilatura.extract_metadata(r.text)
    return {
        "title": (meta.title if meta else "") or "",
        "date": (meta.date if meta else "") or "",
        "author": (meta.author if meta else "") or "",
        "body": body,
    }


def article_key(mp_url: str) -> str:
    """Stable key — strip volatile timestamp/signature params."""
    # signed URLs differ each fetch; use the 'src=3&...' minus timestamp/signature
    parsed = urllib.parse.urlparse(mp_url)
    qs = urllib.parse.parse_qs(parsed.query)
    for k in ("timestamp", "signature", "ver"):
        qs.pop(k, None)
    return parsed.path + "?" + urllib.parse.urlencode(sorted(qs.items()))


def main(queries: list[str]) -> None:
    seen = load_seen()
    print(f"Resume: {len(seen):,} article keys already processed.",
          flush=True)

    new_file = not os.path.exists(OUTPUT_FILE)
    writer_file = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(writer_file, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    session = requests.Session()
    session.headers.update({"User-Agent": UA})

    grand = 0
    try:
        for query in queries:
            print(f"\n=== query: {query} ===", flush=True)
            blocked = False
            for page in range(1, MAX_PAGES + 1):
                html_text = search_page(session, query, page)
                if html_text is None:
                    print(f"  [{query}] page {page}: blocked / no result; "
                          "moving to next query", flush=True)
                    blocked = True
                    break
                results = parse_results(html_text)
                if not results:
                    print(f"  [{query}] page {page}: empty, stopping",
                          flush=True)
                    break
                print(f"  [{query}] page {page}: {len(results)} results",
                      flush=True)
                for item in results:
                    mp_url = resolve_mp_url(session, item["redir"])
                    if not mp_url:
                        # Sogou throttled this resolve — back off, do NOT
                        # mark as seen so we can retry on a later run.
                        time.sleep(ARTICLE_DELAY)
                        continue
                    key = article_key(mp_url)
                    if key in seen:
                        time.sleep(0.3)
                        continue
                    article = fetch_article(session, mp_url)
                    if not article:
                        append_seen(key)
                        seen.add(key)
                        time.sleep(ARTICLE_DELAY)
                        continue
                    title = article["title"] or item["title"]
                    author = article["author"] or item["account"] or "wechat"
                    writer.writerow({
                        "author/nickname": author[:60],
                        "title": title,
                        "desc": article["body"],
                        "timestamp": article["date"],
                        "engagement/liked_count": 0,
                        "source": "WeChat",
                        "forum": item["account"][:40],
                        "tid": key,
                    })
                    writer_file.flush()
                    append_seen(key)
                    seen.add(key)
                    grand += 1
                    time.sleep(ARTICLE_DELAY)
                time.sleep(LIST_DELAY)
            if blocked:
                # cool-down before next query
                time.sleep(30)
        print(f"\nDone. {grand} new articles saved.", flush=True)
        print(f"Output: {OUTPUT_FILE}")
    finally:
        writer_file.close()


if __name__ == "__main__":
    qs = sys.argv[1:] if len(sys.argv) > 1 else QUERIES
    main(qs)
