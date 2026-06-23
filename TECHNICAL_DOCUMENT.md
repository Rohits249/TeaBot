# TeaBot — Technical Reference

A complete, build-it-from-scratch description of the TeaBot system: what it is,
why it exists, the data it stands on, and the engineering inside every layer
from raw scrape to a streamed Gemini answer in a browser.

---

## 0. One-paragraph summary

TeaBot is a bilingual (English + Mandarin) retrieval-augmented chatbot built
on top of Google Gemini. It answers questions about **puerh tea** (sheng, shou,
aged, factory codes, regions, vendors) and **yixing teapots** (clay, shape,
craftsman, pairing) by retrieving from a corpus of ~1 million chunked
documents harvested from eight sources — Reddit, Baidu Tieba, MarshalN's
blog, TeaDB, puercn.com (茶友网), zisha.com (紫砂之家), WeChat 公众号
articles, and arbitrary user-supplied URLs. (A private Discord export can be
dropped in as a ninth source via the canonical CSV schema; see §3.9.)
Retrieval is hybrid (BM25 + dense vectors), grouped by source family for
tier-aware fairness, fused with Reciprocal Rank Fusion, and reranked on GPU
with a multilingual cross-encoder.
A personal-memory layer remembers what the user owns, has tasted, and wants.
A Taobao helper translates English shopping intents into Chinese search URLs
and surfaces authentication advice from the corpus. The whole thing serves
from a Gradio web UI on localhost.

---

## 1. What problem this actually solves

Vanilla LLMs are weak on puerh and yixing for three concrete reasons:

1. **Chinese-language depth.** The bulk of serious discussion about real-world
   factory codes (7542, 8582, T8653), regions (Bulang, Bingdao, Nannuo, Naka),
   workshops, and clay types lives on Baidu Tieba, WeChat 公众号, puercn, and
   zisha — none of which are well-represented in any public LLM's pretraining
   in a way that surfaces *grounded* rather than *plausible-sounding* answers.
2. **Bilingual mistranslation.** `熟普` is not "cooked puerh" — it is *shou*
   (ripe / wo dui processed). Calling it "cooked" makes Chinese-speaking users
   wince and triggers wrong recommendations. Hardcoding a translation glossary
   prevents this class of error.
3. **Source bias.** Publisher sites (puercn, zisha, some WeChat 公众号) are
   half-advertorial. Community sites (Tieba, Reddit) are noisier but more
   honest about flavor. A bot that treats them all equally on recommendation
   queries will quietly recommend whatever was being advertised hardest in
   the corpus.

TeaBot's design is a direct response to those three. The corpus is heavy on
Chinese forum text; the system prompt carries a 30-entry translation glossary
and 16 numbered behavior rules; and retrieval is **tier-weighted** — community
sources (Reddit, Tieba) are given more slots than publisher sources on
subjective queries.

The system also has two non-RAG conveniences that turned out to matter a lot:
a **personal memory file** (stash, wishlist, tasted log, pots, preferences)
and a **Taobao helper** that builds prebuilt search URLs across Taobao, Tmall,
and Xianyu so a non-Chinese-speaking user can actually go buy the thing the
bot just described.

---

## 2. High-level architecture

```mermaid
flowchart TB
    subgraph SCRAPE["1. Scrape (one script per source)"]
        FT[fetch_tieba.py / fetch_tieba_aged.py]
        FR[fetch_reddit.py]
        FM[fetch_marshaln.py]
        FD[fetch_teadb.py]
        FP[fetch_puercn.py]
        FZ[fetch_zisha.py]
        FW[fetch_wechat_sogou.py]
        FX[fetch_manual.py]
    end

    SCRAPE --> RAW["*_bulk.csv  (raw, schema-uniform)"]

    RAW --> CLEAN[clean_bulk.py]
    CLEAN --> CLN["*_bulk_clean.csv"]

    CLN --> BUILD[build_db_v2.py]
    BUILD --> CHROMA[("ChromaDB persistent  tea_database/  ~1M chunks")]

    CHROMA -.first run.-> BM25BUILD[build_bm25_index]
    BM25BUILD --> BM25C[(bm25_cache.pkl  v3, 490 MB)]

    USER([user]) --> UI[webui.py  Gradio ChatInterface]
    UI --> BOT[teabot.answer]

    BOT --> MEM[teabot_memory.json]
    BOT --> ROUTE{taobao?  follow-up?  brevity?  audience?}

    ROUTE --> RET[retrieve - hybrid]
    RET --> BM25[bm25s.retrieve  per source group]
    RET --> VEC[Chroma query  per source group]
    BM25 --> RRF[Reciprocal Rank Fusion]
    VEC  --> RRF
    RRF --> RR[BGE-reranker-base CrossEncoder  GPU, batched]
    RR --> CTX[per-group top-K]

    CTX --> PROMPT[assemble prompt: system + glossary + memory + mode blocks + context]
    PROMPT --> GEMINI[Gemini chat stream]
    GEMINI -- 429/quota --> FALLBACK[gemini-flash-lite-latest]
    GEMINI --> UI
    FALLBACK --> UI
```

The data-flow contract that makes the pipeline composable is one shared CSV
schema across every scraper:

```
author/nickname, title, desc, timestamp, engagement/liked_count, source, forum, tid
```

Anything written into a `*_bulk.csv` with that header is automatically
consumable by `clean_bulk.py` and `build_db_v2.py`. Adding a new source means
writing one `fetch_*.py` and one cleaner function — no changes to the rest of
the pipeline.

---

## 3. Corpus sources

Each source is harvested by an independent, restartable scraper. All write
the same schema; all maintain a `*_seen_*.txt` file so killing and re-running
picks up where it left off. Sizes below are approximate post-cleaning row
counts (one row = one thread / post / article; chunks during ingest are
typically 1–4 per row).

| # | Source | Script | Tier | Clean rows | Notes |
|---|---|---|---|---|---|
| 1 | Reddit | `fetch_reddit.py` | A | ~90k | PullPush.io, no API key |
| 2 | Baidu Tieba | `fetch_tieba.py` + `fetch_tieba_aged.py` | A | ~200k | `aiotieba`, six 吧 + targeted aged-tea sweep |
| 3 | MarshalN | `fetch_marshaln.py` | A | ~10k paragraphs | WordPress sitemap + trafilatura |
| 4 | TeaDB | `fetch_teadb.py` | B | ~17k | Category-walk + trafilatura |
| 5 | Puercn (茶友网) | `fetch_puercn.py` | B | ~190k | 14 categories, `/pN/` pagination |
| 6 | Zisha (紫砂之家) | `fetch_zisha.py` | B | ~600k | Brute ID sweep across two URL families |
| 7 | WeChat 公众号 | `fetch_wechat_sogou.py` | B | seedable | Sogou search → JS-signed mp.weixin URL |
| 8 | Manual URLs | `fetch_manual.py` | A | seedable | `urls.txt` → trafilatura |
| (+) | Discord export | (drop-in CSV) | A | optional | Any pre-exported CSV in the canonical schema |

Tier A = community trust (high weight on subjective queries — flavor, value,
recommendation). Tier B = publisher trust (good for factual knowledge — region,
clay chemistry, history — but down-weighted for opinions because they may be
advertorial).

### 3.1 Reddit — `fetch_reddit.py`

Uses the **PullPush.io** mirror (`api.pullpush.io/reddit/search/{submission,
comment}/`) instead of the Reddit API, which removes the need for OAuth and
sidesteps the post-2023 rate-limit hostility. Iterates six subreddits:
`puerh`, `puer`, `YixingTeapots` (the focused set, no keyword filter), plus
`tea`, `Yixing`, and `TeaPictures` (broad subs filtered by ~30 keywords —
`sheng`, `shou`, `7542`, `menghai`, `zhuni`, `dahongpao`, ...).

Constants: `PAGES_PER_KIND = 300`, `BATCH_SIZE = 100`, `SLEEP = 1.5` s.
Both submissions and comments are pulled; the `kind` column distinguishes
them. State file: `reddit_seen_ids.txt`.

### 3.2 Tieba — `fetch_tieba.py` (broad) + `fetch_tieba_aged.py` (targeted)

`aiotieba` is an async client for `tieba.baidu.com` that requires no login.
The broad scraper walks six 吧 — `普洱茶`, `普洱`, `紫砂壶`, `宜兴紫砂`, `古树茶`,
`老茶` — pulling 200 pages each. For every thread it fetches the OP body plus
up to 30 replies, concatenated into a single `desc`. Sleeps 0.4 s per post and
1 s per page. Output: `tieba_tea_bulk.csv`.

The **aged** scraper exists because the broad scraper's depth (~30 pages of
recent activity) underweights long-aged-tea threads, which tend to live deep
in `普洱茶吧`. It carries a ~50-entry keyword list — `20年`, `30年`, `老茶`,
`干仓`, `7542`, `印级`, `茶虫`, `中期茶`, `下关`, ... — and walks pages 321..3000
of the targeted forums, stopping on three consecutive empty pages. The new
threads it finds are appended to the same `tieba_tea_bulk.csv` and ingested
incrementally by `append_tieba_aged.py` (see §6.2) so the full corpus does
not need re-embedding.

### 3.3 MarshalN — `fetch_marshaln.py`

The single most important *English-language* puerh blog. Discoverable via
WordPress sitemaps: fetch `/wp-sitemap.xml`, then each `posts-post*.xml`,
then each post URL. Extraction is `trafilatura.extract(..., include_comments=
False, include_tables=False)`. ~1350 posts. Polite delay 0.5 s.

### 3.4 TeaDB — `fetch_teadb.py`

No WordPress sitemap, so it walks 11 hard-coded `/category/<slug>/` archives.
Pagination via `LAST_PAGE_RE`. Per-page article enumeration via `POST_HREF_RE`.
A `SKIP_SLUGS` taxonomy filter drops landing pages that are not
articles. Output is heavily comment-form-tainted on the raw side; the cleaner
strips those (see §4).

### 3.5 Puercn — `fetch_puercn.py`

`https://www.puercn.com/<cat>/`, 14 categories: `chanpin/puercha`, `zhishi`,
`ceping/puerchapingce`, `news/toutiao`, `hangqing`, ... Pagination is `/pN/`
(no querystring). Articles are matched by `ARTICLE_RE`, extracted with
trafilatura. Default 50 pages per category. The site has heavy nav-scrape
contamination (`茶友网首页 ...`) which the cleaner handles.

### 3.6 Zisha — `fetch_zisha.py`

No discoverable index. The site has two stable URL families,
`/knowledge/<id>.shtml` and `/news/<id>.shtml`, with monotonically-issued IDs.
The scraper performs a **sequential brute-force sweep** of ID ranges (1..37700
and 1..22200), saving the body when an article responds 200. The seen-file
records *both* 200s and 404s so re-runs skip already-probed IDs. With a
12-hour-ish full crawl this produced ~595k clean rows — by far the largest
single source.

### 3.7 WeChat 公众号 — `fetch_wechat_sogou.py`

WeChat 公众号 articles are not indexed by Google but are surfaced by Sogou's
WeChat search at `weixin.sogou.com`. The flow: search query →
`/link?url=...` redirect page (with JS that reconstructs a signed
`mp.weixin.qq.com` URL) → follow the reconstructed URL → trafilatura.

About 30 hand-picked queries (`普洱茶 评测`, `老茶头`, `紫砂泥料 鉴别`, ...) seed the
search. `MAX_PAGES=10`. Polite delays are aggressive — `LIST_DELAY=4` s,
`ARTICLE_DELAY=2.5` s — because Sogou aggressively throttles.

`article_key` strips volatile query params (timestamp, signature, ver) so
re-runs reliably dedup.

### 3.8 Manual URLs — `fetch_manual.py`

A junk drawer for "I found this great article — ingest it". Reads `urls.txt`
(one URL per line, `#` comments), fetches each, runs trafilatura, tags the
source by host via `domain_tag()` (WeChat, Xiaohongshu, Zhihu, Douban, Tieba,
or `Manual_<host>`).

### 3.9 Discord export (optional)

The canonical CSV schema is designed so any pre-exported chat or forum dump
can be plugged in as a source. The author's working build seeds the corpus
with a community Discord export (~970k messages, ~140 MB). This data is
private and not redistributed in the repo; the cleaning step in
`clean_bulk.py` will silently skip the missing file. If you supply a CSV
with the canonical schema (`author/nickname, title, desc, timestamp,
engagement/liked_count, source, forum, tid`), `build_db_v2.py` will ingest
it identically to any other source.

This source is notably **excluded from BM25** (§5.2 / §6.7) because, at
~970k short conversational rows, it would dominate lexical retrieval with
noise; it remains available for dense-vector retrieval.

---

## 4. Cleaning — `clean_bulk.py`

The cleaner is one file with one cleaner function per source, registered in a
`CLEANERS` dict, plus a universal post-pass. The split between source-specific
and universal logic matters: source-specific rules know about each site's
HTML/scrape leakage patterns; the universal rules are policy.

### 4.1 Source-specific cleaners

- **`clean_zisha`** strips the `时间：…来源：…` header block, removes seven
  recurring footer markers (e.g. `展开剩余全文`), and drops rows whose
  timestamp parses to **1970** — those are placeholder / deleted articles.
- **`clean_puercn`** drops rows whose body starts with `茶友网首页` (those are
  raw nav scrapes where the article extractor failed), and truncates at three
  recurring ad markers like `茶友网15年专注`.
- **`clean_reddit`** drops:
  - Known spam authors: `TuhouWukong`, `gowiden`, `subredditsummarybot`,
    `AutoModerator`.
  - Four bot regexes (vendor-link bots, sub summarizers, etc.).
- **`clean_teadb`** strips the WordPress comment-form leakage that trafilatura
  sometimes captures (`Written by …`, `Your email address will not be
  published`).
- **`clean_tieba`** drops three known opener prefixes from bot/admin spam
  threads (e.g. `经核实吧主`).

`MIN_BODY_LEN = 80` (50 for tieba; conversational threads run short).

### 4.2 Universal promo filter

Two phrase lists:

- `PROMO_MARKERS_ZH` — 24 entries: `微信号`, `客服`, `¥`, `包邮`, `特价`,
  `团购`, `预售`, `加微信`, ...
- `PROMO_MARKERS_EN` — 11 entries: `buy now`, `promo code`, `our store`,
  `link in bio`, ...

A row scoring ≥ `PROMO_DROP_THRESHOLD = 4` total markers is dropped, **but
only for publisher sources** (`puercn`, `zisha`, `wechat`, `teadb`). Community
sources skip the filter because members legitimately mention vendor sales in
review context (a Reddit reviewer saying "I bought this from W2T on Black
Friday for $40" should not get dropped for triggering `our store`).

### 4.3 Universal dedup

After per-source cleaning, every row's `desc` is fingerprinted on its first
500 characters; duplicate fingerprints across all sources are dropped.
500 chars is long enough that real repost-of-the-same-thread duplicates
collide and short enough that two reviews that both start "I brewed this in
my 100ml zhuni..." don't.

---

## 5. Index construction — `build_db_v2.py`

`build_db_v2.py` is the ingester. It reads every cleaned CSV, chunks each
row, embeds with a multilingual MiniLM, and upserts into ChromaDB with
stable IDs so re-runs are idempotent.

### 5.1 Chunking — sentence-aware, CJK-aware

Constants:

```
MAX_DOC_CHARS   = 1200    # any row shorter than this is one chunk, no split
TARGET_CHARS    = 900     # soft target per chunk
CHUNK_OVERLAP   = 150     # tail of previous chunk re-prepended to next
MIN_CHUNK_CHARS = 120     # discard sub-threshold chunks
```

Algorithm (in `chunk_text`):

1. If `len(text) <= MAX_DOC_CHARS`, return `[text]`. Short rows pass through
   as a single chunk.
2. Otherwise split on `\n\n` first, then on single `\n`
   (`PARA_SPLIT_RE = r"\n{2,}|\n"`).
3. For each paragraph: if it alone exceeds `TARGET_CHARS`, sentence-split it
   with `SENT_SPLIT_RE = r"(?<=[。！？!?\.])\s+|(?<=[。！？])"`. The combined
   class `[。！？!?\.]` is the key bilingual move: Chinese sentence punctuation
   (`。！？`) and English sentence punctuation (`!?.`) both split, and the
   lookbehind variant `(?<=[。！？])` handles Chinese text that lacks ASCII
   whitespace after punctuation.
4. Glue sentences into a rolling buffer, flushing when adding the next
   sentence would exceed `TARGET_CHARS`. On flush, retain the last
   `CHUNK_OVERLAP=150` characters as a prefix for the next chunk so cross-
   chunk references survive.
5. Drop any final chunk under `MIN_CHUNK_CHARS`.

This produces chunks that are:

- Coherent for embedding (sentence boundaries respected).
- Small enough that the 384-dim MiniLM embeddings actually discriminate
  between them (TARGET_CHARS=900 ≈ 150–300 tokens — well inside the
  model's sweet spot).
- Overlapped enough that a chunk boundary doesn't sever an entity from its
  context.

### 5.2 Embeddings

Model: `paraphrase-multilingual-MiniLM-L12-v2` from sentence-transformers.

- 384 dimensions, 12 transformer layers, ~118M params, max seq length 128
  tokens, but practically the embedding quality holds well to 256+.
- **Trained on 50+ languages**, so an English query like *"aged sheng with
  betel-nut note"* will pull Chinese rows containing `槟榔香` (and vice versa)
  without translation.
- Small enough to embed all 1.09M chunks on a consumer 4 GB GPU without
  OOM, and runs comfortably on CPU at the cost of slower ingestion.

Wired into Chroma via
`embedding_functions.SentenceTransformerEmbeddingFunction(model_name=...,
device="cuda")`.

### 5.3 Stable IDs

`<source_prefix>_<row_index>_<chunk_index>` — e.g. `tieba_aged_<tid>_0`,
`reddit_42_2`, `marshaln_117_0`. Stable IDs let `coll.upsert(...)` replace
existing chunks on re-ingest without creating duplicates.

### 5.4 Source registration

`SOURCES` is a list of nine `(name, csv_path, prefix, row_to_text_fn)`
tuples. The `row_to_text_fn` formats a header line —
`Author: X | Date: Y | Source: Z\nTitle: …\n\n<desc>` — that prepends each
chunk so the embedding has author/date/source context to lean on.

### 5.5 CLI

```
python build_db_v2.py                 # incremental upsert of every source
python build_db_v2.py --reset         # wipe collection, full rebuild
python build_db_v2.py --skip zisha,reddit
python build_db_v2.py --limit 50      # smoke test
```

### 5.6 Result

A persistent ChromaDB collection `tea_chat_history_v2` at `./tea_database/`,
~1 million chunks on the full corpus, ~3.9 GB on disk (sqlite + an HNSW
segment directory).

---

## 6. Hybrid retrieval engine — the heart of `teabot.py`

The retrieval engine is what makes the bot more than a wrapper around
Gemini. It is the single most complex piece of code in the project.

### 6.1 Why hybrid?

Pure dense-vector retrieval is excellent at semantic similarity but
catastrophically weak at exact identifier matching. Asking "what do people
think of **T8653**?" on dense-only retrieval will pull every aged-sheng
review *about* late-2000s Xiaguan production but may miss the actual thread
where someone wrote "T8653" three times. BM25 handles those perfectly because
"T8653" is a low-frequency token that scores extremely high.

Conversely, BM25 fails on "I want a sheng with a stone-fruit profile" — no
single token carries enough lexical signal. Dense vectors crush that query.

So the system runs both and fuses.

### 6.2 Per-source-group retrieval

Sources are bucketed into source groups, each with a Chroma metadata filter
(`{"source": {"$in": [...]}}`) and a tier label. Bucketing exists because
dense-vector retrieval, given no constraint, will gravitate toward whatever
source has the most chunks. Per-group retrieval guarantees the final context
block has representation from *every* relevant source family, not just the
loudest one.

Each group runs both retrieval modes:

- **BM25**: lexical, top-`BM25_TOPK=200` over that group's chunks only.
  Filtering by group is done in Python by walking the precomputed group
  membership bitmap (`_matches_where`) — much faster than rebuilding a
  per-group BM25 index.
- **Vector**: `collection.query(query_embeddings=[q], n_results=K,
  where={"source": {"$in": [...]}})` directly through Chroma.

### 6.3 RRF (Reciprocal Rank Fusion)

Within a group, the two ranked lists are fused with RRF:

$$
\text{score}(d) = \sum_{r \in \{r_\text{BM25}, r_\text{vec}\}} \frac{1}{K + r(d)}
$$

with $K = 60$. RRF is the standard hybrid fusion because (a) it requires no
score calibration between the two modes (BM25 scores and cosine similarities
are not comparable), and (b) it gracefully handles documents that appear in
only one list.

### 6.4 Cross-encoder reranking

The top `RERANK_POOL=20` per group are pooled across all groups and reranked
in a **single batched GPU forward pass** with `BAAI/bge-reranker-base`
(CrossEncoder, `max_length=512`, batch=64). Cross-encoders see the query and
document together and produce a calibrated relevance score, much sharper
than the bi-encoder used for embedding. Batching all groups together makes
this one ~150 ms inference instead of nine.

The top `FINAL_PER_GROUP=4` per group are kept and assembled into the
context block.

### 6.5 The `bm25s` migration (performance story)

Originally the code used `rank_bm25.BM25Okapi`. This is pure Python and
O(N × tokens_per_query) on the entire corpus. At ~150k BM25 docs it was
taking **600–1500 ms per query**, making it the dominant cost on every turn.

It was swapped to **`bm25s` 0.3.9** with `method='robertson'`, `k1=1.5`,
`b=0.75` — the same Okapi BM25 formula, but implemented with numpy and scipy
sparse matrices. Per-query cost dropped to **~5 ms**. Identical rankings (the
math is the same), 100x speedup.

The on-disk cache `bm25_cache.pkl` is versioned (`BM25_CACHE_VERSION`)
so a bump forces a rebuild on next start. On the full corpus the cache is
~490 MB.

### 6.6 Tokenizer — `tokenize_zh_en`

```python
def tokenize_zh_en(text):
    # jieba mixed-mode for CJK + regex for ASCII tokens
    return [
        *jieba.lcut_for_search(text),
        *re.findall(r"[a-z0-9]+", text.lower()),
    ]
```

`jieba.lcut_for_search` does multi-granularity Chinese segmentation —
both `老班章` as a unit and `班章` and `老班` as subtokens — which materially
helps recall on the long compound names common in puerh. The ASCII regex
catches "T8653", "7542", "w2t", "menghai", etc. — every English/digit token
the Chinese segmenter would drop.

### 6.7 Optional source exclusion from BM25

Very large, short-text sources (e.g. a Discord chat export at ~970k
messages) can be excluded from BM25 because they overwhelm the lexical
index with low-quality conversational noise (and inflate cache size).
Dense-vector retrieval is robust to volume — cosine similarity stays
meaningful no matter the corpus size — so excluded sources remain reachable
through the vector path. The exclusion list lives in `teabot.py` and is
empty by default for public-source-only deployments.

### 6.8 Per-step latency budget

Measured on a single consumer GPU (4 GB) after the bm25s migration:

| Step | Latency |
|---|---|
| Tokenize query | ~1 ms |
| BM25 (~150k docs) | ~5 ms |
| Embed query | ~15 ms |
| Chroma vector queries (9 groups, parallel) | ~80 ms |
| RRF fusion | <1 ms |
| Cross-encoder rerank (180 pairs, batched) | ~150 ms |
| **Total retrieval** | **~250 ms** |
| Gemini streaming (first token) | ~600 ms |
| Gemini full response | ~3–8 s |

---

## 7. Conversational layer

Built on top of retrieval, several heuristics shape how the bot behaves
turn-to-turn.

### 7.1 Audience mode

Detects "I'm new to puerh" / "explain like I'm five" / "for a beginner"
phrasing and injects a `AUDIENCE: BEGINNER` instruction block into the
prompt, biasing the model toward defining terms (sheng/shou, gushu, gaiwan)
inline and avoiding factory-code dumps.

### 7.2 Brevity mode

Detects "tldr", "in one sentence", "short answer", "just tell me" and
injects a `BREVITY: HIGH` instruction. Without this, the bot defaults to
multi-paragraph answers (which is the desired default — most users came for
depth).

### 7.3 Follow-up detection (`_is_followup` + `expanded_query`)

If a user types `"what about Bingdao?"` after asking about Naka, retrieval
should consider the previous query as context — otherwise "Bingdao" alone
is too short to match the right cluster of documents.

`_is_followup` returns True when the query matches
`_FOLLOWUP_MARKERS_RE` — explicit follow-up phrases: `what about`,
`and X?`, `tell me more`, `same question for`, `那 X 呢`, `X 怎么样`, etc.

When True, `expanded_query` concatenates the previous query and the current
one for retrieval (but only the current one is shown to the LLM as the
turn's question).

**Past bug fixed here**: an older version classified follow-ups by length
(`len(query) < 50`). The 38-character query *"tell me about the Naka region
in depth"* tripped this and got contaminated with the previous (unrelated)
query, producing wrong context. The fix was to require an explicit lexical
marker — length alone is not a follow-up signal. 12/12 validation cases
now pass.

`_push_recent` maintains a rolling buffer `_RECENT_QUERIES` (max 3).

### 7.4 Personal memory

Lives in `teabot_memory.json` (override with `$TEABOT_MEMORY`). Schema:

```json
{
  "preferences": ["likes wet-stored sheng", "prefers gaiwan brewing"],
  "dislikes":    ["heavy wo dui taste"],
  "stash":       [{"name": "...", "year": "2018", "vendor": "W2T", "qty_g": 200, "notes": "..."}],
  "tasted":      [{"name": "...", "rating": 8, "notes": "..."}],
  "wishlist":    [{"name": "...", "max_price": 60, "notes": "..."}],
  "pots":        [{"name": "...", "clay": "zhuni", "volume_ml": 100, "dedicated_to": "shou"}]
}
```

Commands (`handle_memory_command`):

```
remember: I like wet-stored sheng
dislike:  heavy wo dui taste
stash add: 2018 Bingdao | 2018 | W2T | 200 | minty
tasted:   2018 Bingdao | 8 | minty, long huigan
wishlist: 2005 Xiaguan T8653 | 80 |
pot add:  100ml zhuni | zhuni | 100 | shou
forget <section> <n>
memory clear <section>
profile
help
```

The entire memory file is rendered into a `USER PROFILE` block and prepended
to every prompt so the model can ground recommendations in what the user
already owns / has tried.

### 7.5 Taobao helper

Triggered by literal `taobao` or `淘宝` in the message (deliberately strict —
substring match, no fuzzy detection, so it never fires accidentally).

When triggered:

1. `build_taobao_links` constructs search URLs across **Taobao**, **Tmall**,
   and **Xianyu** (闲鱼 secondhand).
2. `taobao_retrieve` runs three separate retrievals against the corpus:
   - authentication / fake-detection chunks
   - trusted-seller / vendor-reputation chunks
   - community pricing chunks
3. `TAOBAO_INSTRUCTION_BLOCK` is appended to the system prompt, instructing
   the model to (a) **not** claim live prices or stock, (b) present the URLs
   as starter searches, (c) cite the authentication advice from the corpus.

The whole helper exists because the realistic next step after "tell me about
2005 Xiaguan T8653" for a foreign user is "okay how do I actually buy this",
and the answer to that on the Chinese market involves Taobao, vocabulary the
user doesn't have, and a meaningful risk of buying a fake.

---

## 8. LLM layer

### 8.1 Client

`google.genai`, `client.chats.create(model=..., system_instruction=...)`,
then `chat.send_message_stream(...)`. Streaming is non-negotiable on a
multi-paragraph RAG answer — first-token latency makes the UI feel
responsive even when the full response takes 5+ seconds.

### 8.2 Models

- Primary: `MODEL_NAME = "gemini-flash-latest"`
- Fallback: `FALLBACK_MODEL = "gemini-flash-lite-latest"`

On `429` / `RESOURCE_EXHAUSTED`, the bot auto-retries on the fallback model.
This matters because a user mid-conversation should not get a wall of error
text just because today's free-tier quota tipped over.

### 8.3 System instruction

A long bilingual prompt with three structural parts:

1. **Role + tone**: bilingual tea librarian; no emojis; cite sources inline
   when claims are non-obvious; never invent prices/stock.
2. **Translation glossary**: ~30 paired terms with required English renderings
   (`熟普` → *shou / ripe*, `生普` → *sheng / raw*, `干仓` → *dry storage*,
   `湿仓` → *wet storage*, `老茶头` → *lao cha tou*, ...). This is the single
   piece of the prompt that produces the largest user-visible quality
   improvement.
3. **16 numbered behavior rules**: ground claims in retrieved context; mark
   uncertainty; defer to community sources on subjective claims; do not
   recommend without checking USER PROFILE first; do not list factory codes
   to beginners; etc.

### 8.4 Prompt assembly (`answer`)

Order:

```
SYSTEM_INSTRUCTION
+ TRANSLATION_GLOSSARY
+ USER_PROFILE block (from teabot_memory.json)
+ optional AUDIENCE_MODE block
+ optional BREVITY block
+ optional TAOBAO_INSTRUCTION_BLOCK
+ RETRIEVED CONTEXT (grouped, with [source/author/date] headers)
+ user message
```

---

## 9. Web UI — `webui.py`

Gradio (`gr.Blocks` with a `gr.themes.Soft` base), `gr.ChatInterface`-style
chat layout, served on localhost.

Design choices:

- **`chat_fn(message, history)`** is an async generator that yields partial
  strings as Gemini streams. Gradio renders them incrementally.
- **Custom CSS** sets `max-width: 1600px` (the default 800 wastes screen
  on multi-paragraph answers), hides the Gradio default icons and footer,
  pins chat container to `calc(100vh - 180px)`.
- **CJK font stack**: webload Noto Sans SC + a system-font fallback list
  so Chinese characters render correctly on every OS without relying on
  whatever the browser's default sans is.
- **Examples chips** seed common queries (English + Chinese mix).
- **Accordion** with the memory-command cheat sheet so users discover the
  `remember:` / `stash add:` syntax without leaving the page.
- **Reset button** clears chat history (calls into `teabot.reset` which
  preserves the memory file).

The UI is designed to run as a long-lived process; restarting pays a
one-time embedding-model load (~3 s) and reranker load (~5 s on first
rerank).

---

## 10. Operations

### 10.1 Add a new source

1. Write `fetch_newsrc.py` that emits `newsrc_bulk.csv` with the canonical
   schema.
2. Add a `clean_newsrc` function to `clean_bulk.py` (or use `passthrough`)
   and register it in `CLEANERS`.
3. Add the source to `SOURCES` in `build_db_v2.py`.
4. Decide tier in `teabot.py` — append to `TIER_A_GROUPS` or
   `TIER_B_GROUPS`.
5. `python clean_bulk.py && python build_db_v2.py --reset`
6. `rm bm25_cache.pkl` so teabot rebuilds the lexical index on next start.

### 10.2 Incremental Tieba aged ingest

`append_tieba_aged.py` diffs `tieba_tea_bulk_clean.csv` against the pre-scrape
snapshot `tieba_tea_bulk_clean.pre_aged.csv` by `tid`, chunks only the new
rows, and upserts. Avoids re-embedding the existing ~145k Tieba chunks
(which would take hours).

Procedure:

```
# 1. Run fetch_tieba_aged.py until satisfied; Ctrl+C.
# 2. python clean_bulk.py
# 3. python append_tieba_aged.py
# 4. rm bm25_cache.pkl
```

### 10.3 Invalidate caches

- BM25: bump `BM25_CACHE_VERSION` in `teabot.py` (or `rm bm25_cache.pkl`).
  Next teabot start will rebuild (Chroma pagination ~6 min, tokenize ~3 min,
  index build ~12 s on a corpus of ~1M chunks).
- Reranker model weights: cleared automatically by the HuggingFace cache; no
  app-side action needed.
- ChromaDB: nothing to invalidate; it is the source of truth.

### 10.4 Run the web UI in the background

For a long-lived deployment:

```
nohup python webui.py > webui.log 2>&1 &
```

The first request after a restart pays a one-time embedding-model load
(~3 s) and reranker load (~5 s, lazy on first rerank).

---

## 11. Performance and resource notes

- **GPU memory**: the bi-encoder embedder (118M params, FP32) takes ~600 MB;
  the cross-encoder reranker (BGE-reranker-base, 280M params) takes another
  ~1.2 GB lazy-loaded. The full stack fits on a 4 GB consumer GPU with
  batch=64. CPU fallback works at the cost of slower ingestion and rerank.
- **Cold start**: first query after webui boot pays embedding-model load
  (~3 s) and reranker load (~5 s on first rerank call).
- **BM25 build**: Chroma pagination `collection.get(..., limit=500, offset=…)`
  dominates (~6 min on ~1M chunks because the page size is small to avoid
  RSS spikes). Tokenization is ~3 min. Index build itself is ~12 s. Total
  ~9 min, paid once per `BM25_CACHE_VERSION` bump.
- **Memory**: idle webui RSS ~2.5 GB (driven by the embedding model
  + bm25s sparse matrices + Chroma client). Per-query overhead is small.
- **Disk**: `tea_database/` ~3.9 GB on the full corpus, `bm25_cache.pkl`
  ~490 MB, raw CSVs ~1.5 GB. All gitignored — regenerable from the scrapers.

---

## 12. File inventory

| File | Lines | Role |
|---|---|---|
| [teabot.py](teabot.py) | 1133 | RAG engine, retrieval, prompting, Taobao, memory, Gemini generation |
| [webui.py](webui.py) | 187 | Gradio Blocks UI |
| [build_db_v2.py](build_db_v2.py) | 234 | Vector DB ingester — chunked, multilingual embeddings |
| [append_tieba_aged.py](append_tieba_aged.py) | 178 | Incremental ingester for newly scraped Tieba aged threads |
| [clean_bulk.py](clean_bulk.py) | 257 | Per-source cleaners + promo filter + universal dedup |
| [audit_data.py](audit_data.py) | 116 | One-off corpus quality audit |
| [fetch_tieba.py](fetch_tieba.py) | 148 | aiotieba scrape of 6 forums |
| [fetch_tieba_aged.py](fetch_tieba_aged.py) | 230 | Targeted deep aged-tea scrape |
| [fetch_tieba_wayback.py](fetch_tieba_wayback.py) | 261 | Wayback machine fallback for archived Tieba threads |
| [fetch_reddit.py](fetch_reddit.py) | 182 | PullPush.io Reddit scrape |
| [fetch_marshaln.py](fetch_marshaln.py) | 149 | WordPress sitemap → trafilatura |
| [fetch_teadb.py](fetch_teadb.py) | 190 | Category-walk → trafilatura |
| [fetch_puercn.py](fetch_puercn.py) | 214 | 14 categories, `/pN/` pagination |
| [fetch_zisha.py](fetch_zisha.py) | 155 | Brute-force ID sweep |
| [fetch_wechat_sogou.py](fetch_wechat_sogou.py) | 236 | Sogou search → signed mp.weixin URL |
| [fetch_manual.py](fetch_manual.py) | 155 | urls.txt → trafilatura |

Total: ~4,000 lines of project code (excluding deps and data).

---

## 13. Known limitations and future work

- **No live prices or stock.** All retrieval is static corpus. The Taobao
  helper explicitly tells the user this.
- **Corpus recency.** Most data is 2010 – mid 2026. Brand-new 2026/2027
  releases require a re-scrape (incremental for Tieba via the aged path; full
  re-scrape for the others).
- **No vision input.** Identifying a yixing pot or a tea wrapper from a photo
  would need Gemini's multimodal API; not wired in.
- **Personal memory is unencrypted JSON.** Fine for local single-user use;
  not safe for multi-tenant.
- **Optional source exclusion from BM25.** Very large short-text sources
  remain reachable through dense vectors. For exact-token queries that
  only the excluded source would have matched, recall suffers; a
  separate per-source BM25 index would close this if needed.
- **No query rewriting** beyond the follow-up expander. Adding LLM-driven
  query expansion ("user asked about Naka — also retrieve Mengsong because
  they are commonly compared") would lift recall noticeably but cost an
  extra LLM call per turn.
- **Single embedding model.** The corpus would arguably benefit from a
  domain-finetuned embedder, but the multilingual MiniLM is the right
  Pareto point on a 4 GB GPU.

---

## 14. Glossary (for someone new to the project)

- **Sheng (生普)** — raw / unfermented puerh; ages over decades.
- **Shou (熟普)** — ripe puerh; wet-piled (wo dui 渥堆) to simulate aging.
- **Gushu (古树)** — old-growth tea trees.
- **Yixing (宜兴)** — the city in Jiangsu whose clay (zhuni, zini, duanni) is
  the gold standard for puerh teapots.
- **7542, 8582, T8653** — recipe codes (year-leaves-factory format); the
  shorthand by which factory cakes are identified for life.
- **Bingdao, Bulang, Lao Banzhang, Naka, Nannuo** — village / mountain origins
  in Yunnan; commonly compared in reviews.
- **Wo dui (渥堆)** — the wet-piling process that turns sheng into shou.
- **Huigan (回甘)** — sweet aftertaste returning from the throat.
- **Cha qi (茶气)** — body sensation / "tea energy"; how a tea makes you feel.
- **Gaiwan (盖碗)** — lidded brewing bowl, the gongfu workhorse.
- **Gongfu (功夫)** — short-infusion, high-leaf-ratio brewing style.

These show up everywhere in both the corpus and the bot's answers; the
translation glossary in §8.3 ensures the bot uses the Chinese-derived terms
correctly instead of inventing English equivalents.
