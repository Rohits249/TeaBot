"""Targeted scrape of aged-tea Tieba content.

Fills the gap left by fetch_tieba.py:
  - Deepens 老茶 / 古树茶 / 普洱茶 forums by scanning later pages.
  - Title-filters 普洱茶吧 down to aged-tea-relevant threads (the big forum
    is dominated by current-pricing/factory-cake posts; we want the aged
    subset that sits buried inside it).
  - Writes to the same tieba_tea_bulk.csv with the same source labels so
    no downstream code (build_db_v2 / teabot SOURCE_GROUPS) needs to change.

Usage:
  python fetch_tieba_aged.py                 # default: ~400 pages range
  python fetch_tieba_aged.py 200 500         # custom start/end page
"""
import asyncio
import csv
import os
import sys
import time

import aiotieba

# Title keywords used to keep aged-tea threads from the big 普洱茶 forum.
AGED_TITLE_KEYWORDS = [
    "20年", "30年", "25年", "15年", "十年", "二十年", "三十年",
    "老茶", "老生", "老熟", "老沱", "老砖", "老饼",
    "干仓", "湿仓", "港仓", "昆明仓", "纯干仓",
    "年份茶", "陈年", "陈期", "陈化", "转化",
    "90年代", "00年代", "80年代", "99年", "98年", "03年", "05年", "08年",
    "7542", "7572", "8582", "8653", "7581",
    "下关老", "易武老", "中茶老", "勐海老",
    "现在还能喝", "还能喝吗", "还能不能喝",
    "性价比 老", "便宜 老", "口粮 老", "捡漏",
    "开盘", "试饼", "撬开", "撬饼",
    "古董", "印级", "号级", "孔雀", "雪印", "无纸",
    "茶虫", "茶蛀虫", "白霜", "金花",
]

# Forum scan plan: (forum_name, start_page, end_page, title_filter_required)
# title_filter_required=True means we only save threads whose title hits
# at least one AGED_TITLE_KEYWORDS entry. False means save everything
# (used for aged-skewed forums where the whole forum is on-topic).
#
# Notes from probe runs:
#  - 老茶 / 古树茶 forums are tiny and were exhausted by fetch_tieba.py.
#  - 普洱 (city forum) drifts off-topic at depth.
#  - 普洱茶 has thousands of scrapable pages and is where aged-tea content
#    is buried. fetch_tieba.py already covered ~pages 1-320; we start at 321.
DEFAULT_PLAN = [
    ("普洱茶", 321, 3000, True),
]

OUTPUT_FILE = "tieba_tea_bulk.csv"
SEEN_FILE = "tieba_seen_tids.txt"
REPLIES_PER_THREAD = 30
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


def title_is_aged(title: str) -> bool:
    if not title:
        return False
    return any(k in title for k in AGED_TITLE_KEYWORDS)


async def scrape_forum_pages(
    client: aiotieba.Client,
    forum: str,
    start_page: int,
    end_page: int,
    title_filter: bool,
    writer: csv.DictWriter,
    seen: set[int],
    fp,
) -> int:
    saved = 0
    consec_empty = 0
    for pn in range(start_page, end_page + 1):
        try:
            threads = await client.get_threads(forum, pn=pn)
        except Exception as e:
            print(f"[{forum}] page {pn} list error: {e}; sleeping 10s")
            await asyncio.sleep(10)
            continue

        if not threads.objs:
            consec_empty += 1
            print(f"[{forum}] no threads at page {pn} (consec_empty={consec_empty}).")
            if consec_empty >= 3:
                print(f"[{forum}] stopping early — forum exhausted.")
                break
            await asyncio.sleep(2)
            continue
        consec_empty = 0

        page_kept = 0
        page_skipped_filter = 0
        page_skipped_seen = 0
        for th in threads.objs:
            if th.tid in seen:
                page_skipped_seen += 1
                continue
            title = th.title or ""
            if title_filter and not title_is_aged(title):
                # Mark as seen so we don't re-evaluate next run, but don't save.
                append_seen(th.tid)
                seen.add(th.tid)
                page_skipped_filter += 1
                continue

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
                author = (
                    getattr(th.user, "show_name", "")
                    or getattr(th.user, "user_name", "")
                    or "anonymous"
                )
            if len(desc) < MIN_BODY_LEN:
                append_seen(th.tid)
                seen.add(th.tid)
                continue

            writer.writerow({
                "author/nickname": author,
                "title": title,
                "desc": desc,
                "timestamp": getattr(th, "create_time", "") or "",
                "engagement/liked_count": getattr(th, "reply_num", 0) or 0,
                "source": f"Tieba_{forum}",
                "forum": forum,
                "tid": th.tid,
            })
            fp.flush()
            append_seen(th.tid)
            seen.add(th.tid)
            saved += 1
            page_kept += 1
            await asyncio.sleep(0.4)

        if pn % 5 == 0 or page_kept:
            print(
                f"[{forum}] page {pn}/{end_page}  kept={page_kept}  "
                f"skip_filter={page_skipped_filter}  skip_seen={page_skipped_seen}  "
                f"total_saved={saved}",
                flush=True,
            )
        await asyncio.sleep(1.0)

    return saved


async def main(start_override: int | None, end_override: int | None) -> None:
    seen = load_seen()
    print(f"Resume mode: {len(seen):,} thread IDs already processed.")

    new_file = not os.path.exists(OUTPUT_FILE)
    fp = open(OUTPUT_FILE, "a", encoding="utf-8", newline="")
    writer = csv.DictWriter(fp, fieldnames=FIELDNAMES)
    if new_file:
        writer.writeheader()

    plan = []
    for forum, sp, ep, tf in DEFAULT_PLAN:
        plan.append((
            forum,
            start_override if start_override is not None else sp,
            end_override if end_override is not None else ep,
            tf,
        ))

    start = time.time()
    try:
        async with aiotieba.Client() as client:
            total = 0
            for forum, sp, ep, tf in plan:
                tag = "title-filter" if tf else "full"
                print(f"\n=== {forum}  pages {sp}-{ep}  ({tag}) ===")
                got = await scrape_forum_pages(
                    client, forum, sp, ep, tf, writer, seen, fp
                )
                total += got
                print(f"=== {forum}: +{got} threads ===")
            print(f"\nDone. {total} new aged-tea threads in {time.time()-start:.0f}s.")
            print(f"Output: {OUTPUT_FILE}")
    finally:
        fp.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    sp = int(args[0]) if len(args) > 0 else None
    ep = int(args[1]) if len(args) > 1 else None
    asyncio.run(main(sp, ep))
