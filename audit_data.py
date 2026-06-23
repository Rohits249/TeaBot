"""Quick quality audit of all *_bulk.csv files. Read-only.

Reports per-file:
  - row count, body-length distribution (min/median/p90/max)
  - empty-body / short-body counts
  - duplicate detection: exact body, near-dup by leading 200 chars
  - language guess (CJK ratio)
  - top boilerplate phrases (most common 30-char windows)
  - sample of shortest + a random middle row
"""
import csv
import os
import random
import re
import sys
from collections import Counter

csv.field_size_limit(sys.maxsize)

FILES = [
    "marshaln_bulk.csv",
    "teadb_bulk.csv",
    "puercn_tea_bulk.csv",
    "tieba_tea_bulk.csv",
    "reddit_tea_bulk.csv",
    "zisha_bulk.csv",
    "manual_bulk.csv",
    "wechat_bulk.csv",
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def cjk_ratio(s: str) -> float:
    if not s:
        return 0.0
    return len(CJK_RE.findall(s)) / max(len(s), 1)


def pct(values: list[int], p: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    k = int(len(values) * p)
    return values[min(k, len(values) - 1)]


def audit(path: str) -> None:
    if not os.path.exists(path):
        print(f"\n## {path}  (missing)")
        return
    print(f"\n## {path}")
    sizes: list[int] = []
    empty = 0
    short = 0  # <100 chars
    bodies_seen: dict[str, int] = {}
    body_heads: Counter = Counter()
    cjk_total = 0.0
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            body = (row.get("desc") or "").strip()
            sizes.append(len(body))
            if not body:
                empty += 1
            elif len(body) < 100:
                short += 1
            bodies_seen[body] = bodies_seen.get(body, 0) + 1
            head = body[:120]
            if head:
                body_heads[head] += 1
            cjk_total += cjk_ratio(body)
            rows.append(row)
    n = len(rows)
    if n == 0:
        print("  (empty)")
        return
    dup_exact = sum(c - 1 for c in bodies_seen.values() if c > 1)
    avg_cjk = cjk_total / n
    print(f"  rows: {n:,}")
    print(f"  body chars  min={min(sizes)}  median={pct(sizes,0.5)}  "
          f"p90={pct(sizes,0.9)}  max={max(sizes)}")
    print(f"  empty body: {empty}  short(<100): {short}  "
          f"exact dup bodies: {dup_exact}")
    print(f"  avg CJK ratio: {avg_cjk:.2f}  "
          f"({'Chinese' if avg_cjk > 0.3 else 'English'})")
    # Top duplicated leading-120 fingerprints (boilerplate detector)
    top_heads = [(h, c) for h, c in body_heads.most_common(5) if c > 1]
    if top_heads:
        print("  top repeated openers:")
        for h, c in top_heads:
            print(f"    [{c}x]  {h[:80]!r}")
    # Shortest row sample
    shortest = min(rows, key=lambda r: len(r.get("desc") or ""))
    print(f"  shortest row ({len(shortest.get('desc') or '')} chars):")
    print(f"    title: {(shortest.get('title') or '')[:80]!r}")
    print(f"    desc:  {(shortest.get('desc') or '')[:120]!r}")
    # Random middle sample
    random.seed(0)
    sample = random.choice(rows)
    body = sample.get("desc") or ""
    print(f"  random sample ({len(body)} chars):")
    print(f"    title: {(sample.get('title') or '')[:80]!r}")
    print(f"    desc head: {body[:200]!r}")
    if len(body) > 400:
        print(f"    desc tail: {body[-150:]!r}")


def main() -> None:
    for f in FILES:
        audit(f)


if __name__ == "__main__":
    main()
