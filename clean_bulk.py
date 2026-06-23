"""Clean all *_bulk.csv files into *_bulk_clean.csv with the same schema.

Per-source rules target boilerplate found by audit_data.py:
  - zisha:  strip "时间：... 来源：..." header + "展开剩余全文 / 相关学院 / 相关新闻 /
           精品推荐 / 关于我们 ..." footer. Drop pure-nav rows (1970-01-01 timestamp,
           empty body after stripping).
  - puercn: drop pages that start with site-nav header (茶友网首页...). Strip
           trailing service ad blocks ("客服微信", "茶友网15年专注...").
  - reddit: drop AutoModerator/reminder bot posts. Drop user-quote bot wrappers.
  - teadb:  drop leaked WP comment form ("Written by\nin\nYour email address ...").
  - tieba:  drop short bot/admin messages + obvious vendor spam openers. Drop
           rows < MIN_BODY_LEN_TIEBA chars after strip.
  - marshaln / manual / wechat: passthrough (already clean per audit).

After cleaning, dedup by exact body within each file.

Usage: python clean_bulk.py
"""
import csv
import os
import re
import sys

csv.field_size_limit(sys.maxsize)

MIN_BODY_LEN = 80         # universal floor after cleaning
MIN_BODY_LEN_TIEBA = 50   # tieba allowed to be a bit shorter (forum nature)

# Promotional / vendor-spam markers. A row with >= PROMO_DROP_THRESHOLD hits
# in a publisher source is dropped as advertising rather than content.
# A row with PROMO_TAG_THRESHOLD hits is kept but flagged (handled later).
PROMO_MARKERS_ZH = [
    "客服微信", "微信号", "加微信", "扫码", "扫一扫",
    "长按二维码", "二维码", "联系电话", "咨询电话",
    "购买请", "立即购买", "下单", "包邮", "正品保证",
    "厂家直销", "批发", "代理", "招商", "加盟",
    "促销", "限时", "优惠券", "折扣", "特价",
    "淘宝店", "天猫店", "京东", "商城下单",
    "小程序", "公众号", "关注我们",
    "原价", "现价", "￥", "元/",
]
PROMO_MARKERS_EN = [
    "buy now", "shop now", "use code", "promo code", "discount code",
    "link in bio", "visit our store", "affiliate link", "sponsored by",
    "limited time", "free shipping", "add to cart",
]
PROMO_DROP_THRESHOLD = 4   # >=4 promo phrases in one doc -> drop as ad
PROMO_TAG_THRESHOLD = 2    # >=2 promo phrases -> mark suspicious (logged)


def promo_score(body: str) -> int:
    body_lower = body.lower()
    score = 0
    for m in PROMO_MARKERS_ZH:
        if m in body:
            score += 1
    for m in PROMO_MARKERS_EN:
        if m in body_lower:
            score += 1
    return score

# ---------- zisha ----------
# Header like:  "时间：2026-05-28 来源：紫砂之家\n<article>..."
ZISHA_HEADER_RE = re.compile(r"^时间：[\d\-]+\s*来源：[^\n]*\n?")
# Footer markers — content from this marker onwards is junk
ZISHA_FOOTER_MARKERS = [
    "展开剩余全文",
    "相关学院",
    "相关新闻",
    "精品推荐",
    "关于我们",
    "猜你喜欢",
    "查看全部",
]


def clean_zisha(body: str, timestamp: str) -> str:
    if timestamp.startswith("1970"):
        # pages whose only "content" is site chrome — drop
        return ""
    body = ZISHA_HEADER_RE.sub("", body, count=1).strip()
    cut = len(body)
    for m in ZISHA_FOOTER_MARKERS:
        i = body.find(m)
        if 0 <= i < cut:
            cut = i
    body = body[:cut].strip()
    return body


# ---------- puercn ----------
PUERCN_NAV_HEADER = "茶友网首页"
PUERCN_AD_MARKERS = [
    "茶友网15年专注",
    "客服微信",
    "购买大益茶品上茶友网",
]


def clean_puercn(body: str) -> str:
    if body.startswith(PUERCN_NAV_HEADER):
        # entire body is nav scrape — drop
        return ""
    cut = len(body)
    for m in PUERCN_AD_MARKERS:
        i = body.find(m)
        if 0 <= i < cut:
            cut = i
    return body[:cut].strip()


# ---------- reddit ----------
REDDIT_BOT_PATTERNS = [
    re.compile(r"^Hello,\s*/u/\S+!\s+This is a friendly reminder", re.IGNORECASE),
    re.compile(r"^We realize there are lots of people involved in the tea industry",
               re.IGNORECASE),
    re.compile(r"^\*?I am a bot", re.IGNORECASE),
    re.compile(r"^Your (?:post|submission) has been removed", re.IGNORECASE),
]

# Confirmed vendor / spam / bot accounts found by audit.
# - TuhouWukong: PuerhJunky.com link spammer
# - gowiden:     ProteanOrigin marketing copy
# - subredditsummarybot: automated subreddit summary bot (not human discussion)
# - AutoModerator: subreddit automoderator notices
REDDIT_SPAM_AUTHORS = {
    "u/TuhouWukong",
    "u/gowiden",
    "u/subredditsummarybot",
    "u/AutoModerator",
}


def clean_reddit(body: str, author: str = "") -> str:
    if author in REDDIT_SPAM_AUTHORS:
        return ""
    for pat in REDDIT_BOT_PATTERNS:
        if pat.search(body):
            return ""
    return body.strip()


# ---------- teadb ----------
TEADB_DROP_HEAD = "Written by"
TEADB_FORM_MARKER = "Your email address will not be published"


def clean_teadb(body: str) -> str:
    if body.startswith(TEADB_DROP_HEAD) and TEADB_FORM_MARKER in body[:300]:
        return ""
    # Some posts include the comment form as a trailing block
    i = body.find(TEADB_FORM_MARKER)
    if i > 200:
        body = body[:i].rstrip()
    return body.strip()


# ---------- tieba ----------
TIEBA_DROP_HEADS = [
    "【千年普洱情",
    "经核实吧主",
    "本吧吧主",
]


def clean_tieba(body: str) -> str:
    for h in TIEBA_DROP_HEADS:
        if body.startswith(h):
            return ""
    return body.strip()


# ---------- generic passthrough ----------
def passthrough(body: str) -> str:
    return body.strip()


CLEANERS = {
    "zisha_bulk.csv":       ("zisha",   lambda r: clean_zisha(r["desc"], r["timestamp"])),
    "puercn_tea_bulk.csv":  ("puercn",  lambda r: clean_puercn(r["desc"])),
    "reddit_tea_bulk.csv":  ("reddit",  lambda r: clean_reddit(r["desc"], r.get("author/nickname", ""))),
    "teadb_bulk.csv":       ("teadb",   lambda r: clean_teadb(r["desc"])),
    "tieba_tea_bulk.csv":   ("tieba",   lambda r: clean_tieba(r["desc"])),
    "marshaln_bulk.csv":    ("marshaln", lambda r: passthrough(r["desc"])),
    "manual_bulk.csv":      ("manual",  lambda r: passthrough(r["desc"])),
    "wechat_bulk.csv":      ("wechat",  lambda r: passthrough(r["desc"])),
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


def clean_file(path: str, name: str, fn) -> None:
    if not os.path.exists(path):
        print(f"  [skip] {path} missing")
        return
    out_path = path.replace("_bulk.csv", "_bulk_clean.csv")
    floor = MIN_BODY_LEN_TIEBA if name == "tieba" else MIN_BODY_LEN
    in_n = kept = dropped_empty = dropped_short = dropped_dup = dropped_promo = 0
    seen_bodies: set[str] = set()
    with open(path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in reader:
            in_n += 1
            # Normalize the row to ensure all fields exist
            row = {k: (row.get(k) or "") for k in FIELDNAMES}
            cleaned = fn(row)
            if not cleaned:
                dropped_empty += 1
                continue
            if len(cleaned) < floor:
                dropped_short += 1
                continue
            # Promo filter: high-density advertising gets dropped.
            # Community sources (reddit/tieba/discord/manual) trusted; only
            # publisher sources (puercn/zisha/wechat/teadb) get this filter.
            if name in ("puercn", "zisha", "wechat", "teadb"):
                score = promo_score(cleaned)
                if score >= PROMO_DROP_THRESHOLD:
                    dropped_promo += 1
                    continue
            # Dedup on exact cleaned body
            key = cleaned[:500]  # near-dup signature
            if key in seen_bodies:
                dropped_dup += 1
                continue
            seen_bodies.add(key)
            row["desc"] = cleaned
            writer.writerow(row)
            kept += 1
    drop_pct = (in_n - kept) / max(in_n, 1) * 100
    print(f"  {name:9s}  in={in_n:>7,}  kept={kept:>7,}  "
          f"empty={dropped_empty:>5,}  short={dropped_short:>5,}  "
          f"dup={dropped_dup:>5,}  promo={dropped_promo:>5,}  "
          f"({drop_pct:.1f}% dropped)")
    print(f"             -> {out_path}")


def main() -> None:
    print("Cleaning bulk CSVs...")
    for path, (name, fn) in CLEANERS.items():
        clean_file(path, name, fn)


if __name__ == "__main__":
    main()
