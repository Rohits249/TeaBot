# TeaBot

A bilingual (English + Mandarin) retrieval-augmented chatbot that answers
questions about **puerh tea** and **yixing teapots** by synthesizing roughly
1 million chunks of community discussion (Reddit, Baidu Tieba), expert blogs
(MarshalN, TeaDB), and Chinese-language publishers (puercn.com, zisha.com,
WeChat 公众号 articles). Built on Google Gemini, a local Chroma vector
database, and a hybrid BM25 + dense-vector + cross-encoder retrieval stack.

> For a deep engineering writeup of every layer — scrapers, cleaners,
> chunking, hybrid retrieval, RRF fusion, the bm25s migration, prompt
> assembly, performance budget — see
> [TECHNICAL_DOCUMENT.md](TECHNICAL_DOCUMENT.md).

---

## What makes it different from vanilla Gemini

- **Chinese forum coverage.** ~205k Baidu Tieba threads (普洱茶吧, 紫砂壶吧,
  古树茶吧, ...) plus Chinese publisher and WeChat content that no public LLM
  has meaningfully grounded itself in.
- **Hybrid retrieval.** Per-source-group BM25 (via `bm25s`) + Chroma dense
  vectors, fused with Reciprocal Rank Fusion, then reranked on GPU with
  `BAAI/bge-reranker-base`. Exact-token queries like "T8653" *and* fuzzy
  taste-profile queries like "sheng with stone-fruit notes" both work.
- **Source-quality tiers.** Community sources (Reddit, Tieba) are weighted
  higher than publisher sources (puercn, zisha) on subjective questions so
  the bot doesn't echo whatever was being advertised hardest.
- **Bilingual translation glossary.** Prevents the standard class of
  mistranslations (`熟普` is *shou* / ripe — never "cooked"). Cross-lingual
  embeddings let an English query retrieve relevant Chinese rows and vice
  versa.
- **Promo filtering.** Ad-heavy publisher rows and known spam authors are
  dropped at cleaning time, gated to publisher sources to avoid false
  positives on community members mentioning vendor sales.
- **Personal memory.** Remembers your stash, wishlist, tasting log, yixing
  pots, and preferences across sessions; injects them as a `USER PROFILE`
  block into every prompt.
- **Taobao shopping helper.** Translates English shopping intent into Chinese
  search URLs (Taobao + Tmall + Xianyu) and surfaces authentication advice
  from the corpus — without ever claiming to know live prices or stock.

---

## Architecture

```
            +-----------+   +-----------+   +-----------+
            |  fetch_*  |   |  fetch_*  |   |  fetch_*  |   (one per source)
            +-----+-----+   +-----+-----+   +-----+-----+
                  |               |               |
                  v               v               v
              *_bulk.csv      *_bulk.csv      *_bulk.csv      (uniform schema)
                  \             |              /
                   \            |             /
                    v           v            v
                    +------ clean_bulk.py ------+
                    | dedup, drop boilerplate,  |
                    | drop spam/promo,          |
                    | normalize schema          |
                    +------------+--------------+
                                 |
                          *_bulk_clean.csv
                                 |
                                 v
                    +------ build_db_v2.py -----+
                    | sentence-aware chunking,  |
                    | multilingual embeddings   |
                    | (MiniLM-L12 384-dim),     |
                    | -> Chroma collection      |
                    +------------+--------------+
                                 |
                                 v
                          tea_database/  (persistent vector store, ~3.9 GB)
                                 |
                                 v
                    +-------- teabot.py --------+
                    | hybrid retrieval (BM25 +  |
                    |   dense + RRF + rerank),  |
                    | tier-weighted by source,  |
                    | personal memory injection,|
                    | Taobao helper mode,       |
                    | Gemini streaming          |
                    +-------------+-------------+
                                  |
                                  v
                          webui.py (Gradio)
```

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| LLM | Google Gemini (`flash-latest`, falls back to `flash-lite-latest` on quota) | Strong free tier, fast streaming, native multilingual |
| Vector store | ChromaDB (persistent) | Local, zero-config, sqlite-backed |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` (384-dim) | Cross-lingual EN to ZH, fits on a 4 GB GPU |
| Lexical retrieval | `bm25s` (sparse-matrix Okapi BM25) | 100x faster than `rank_bm25`; ~5 ms per query on 157k docs |
| Reranker | `BAAI/bge-reranker-base` cross-encoder | Calibrated relevance scores; one batched GPU pass for all groups |
| CJK tokenization | `jieba` (search mode) + regex for ASCII tokens | Handles compound names (`老班章`) and product codes (`T8653`) |
| Fusion | Reciprocal Rank Fusion (K=60) | Needs no score calibration between BM25 and cosine |
| Scrapers | `aiotieba`, PullPush.io (Reddit), `trafilatura` + `requests`, Sogou indirection (WeChat) | Each source uses the lightest viable approach |
| Web UI | Gradio (Blocks) | Async streaming chat, minimal boilerplate |

---

## Setup

### Requirements

- Python 3.10+
- ~5 GB free disk if you build the full vector DB from scratch
- A Gemini API key — free from <https://aistudio.google.com/apikey>
- Optional: NVIDIA GPU with CUDA for faster embedding + reranking
  (works on CPU too, just slower)

### Install

```bash
git clone https://github.com/<you>/TeaBot.git
cd TeaBot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# edit .env and paste your GEMINI_API_KEY
```

---

## Quick start

You have two paths:

### Path A — Bring your own data

This is what you do as a public user, because the scraped corpus and the
prebuilt vector DB are not (and cannot be) included in the repo — see
[Data and licensing](#data-and-licensing).

```bash
# 1. Collect raw data (each script is independent; run any subset)
python fetch_reddit.py           # PullPush.io, no API key needed
python fetch_tieba.py 200        # 200 pages per forum, ~20k threads
python fetch_marshaln.py         # WordPress sitemap
python fetch_teadb.py
python fetch_puercn.py
python fetch_zisha.py            # slow -- ~12 hours for a full crawl
python fetch_wechat_sogou.py     # Sogou-throttled, polite delays
cp urls.example.txt urls.txt && $EDITOR urls.txt
python fetch_manual.py           # fetches each URL in urls.txt

# 2. Clean every *_bulk.csv -> *_bulk_clean.csv
python clean_bulk.py

# 3. Build the vector DB (sentence-aware chunking, multilingual embeddings)
python build_db_v2.py --reset            # full rebuild
# or:
python build_db_v2.py --skip zisha,reddit
python build_db_v2.py --limit 50 --reset # smoke test

# 4. Launch
python webui.py        # Gradio web UI at http://127.0.0.1:7860
# or:
python teabot.py       # terminal REPL
```

### Path B — Just try the CLI with a tiny corpus

```bash
echo "https://marshaln.com/about/" > urls.txt
python fetch_manual.py
python clean_bulk.py
python build_db_v2.py --reset
python teabot.py
```

You will have a one-document corpus, but the full pipeline works end-to-end.

---

## Sources

| Source       | Script                   | Tier | Notes |
|--------------|--------------------------|------|-------|
| Reddit       | `fetch_reddit.py`        | A    | r/puerh, r/puer, r/YixingTeapots via PullPush.io (no API key) |
| Tieba (百度贴吧) | `fetch_tieba.py`        | A    | Chinese forums via `aiotieba` (no login) |
| Tieba aged   | `fetch_tieba_aged.py`    | A    | Targeted deep sweep for long-aged-tea threads |
| Tieba wayback | `fetch_tieba_wayback.py` | A   | Archive snapshots when live access is blocked |
| MarshalN     | `fetch_marshaln.py`      | A    | The reference English puerh blog (~1350 posts) |
| TeaDB        | `fetch_teadb.py`         | B    | Review articles, category-walk |
| Puercn (茶友网) | `fetch_puercn.py`       | B    | Chinese publisher; promotional in places |
| Zisha (紫砂之家) | `fetch_zisha.py`        | B    | Chinese yixing publisher; brute-force ID sweep |
| WeChat       | `fetch_wechat_sogou.py`  | B    | Sogou-indexed public-account articles |
| Manual       | `fetch_manual.py`        | A    | Anything you stuff into `urls.txt` |

Tier A = community trust (high weight on subjective queries).
Tier B = publisher trust (good for facts; possible vendor bias).

---

## Data and licensing

**The repo contains source code only — no scraped data, no prebuilt vector
database, no personal memory file.** This is deliberate:

- Forum and blog content belongs to the respective platforms and authors.
  This project does not have the right to redistribute it.
- The vector DB (~3.9 GB) and BM25 cache (~490 MB) are regenerable from the
  CSVs and would dwarf the repo.
- `teabot_memory.json` is personal data.

Run the scrapers yourself to build the corpus. Each scraper is polite (sleeps
between requests) and resumable (maintains a `*_seen_*.txt` file). Respect
each site's `robots.txt` and rate limits.

---

## Chat commands

Inside the web UI or `teabot.py`:

| Command | Effect |
|---|---|
| `exit` / `quit` | Leave the REPL |
| `reset` | Clear chat history (personal profile preserved) |
| `help` | List commands |
| `profile` | Print your saved profile as JSON |
| `remember: <text>` | Add a preference |
| `dislike: <text>` | Add a dislike |
| `stash add: name \| year \| vendor \| qty_g \| notes` | Add a stash entry |
| `tasted: name \| rating/10 \| notes` | Log a tasting |
| `wishlist: name \| max_price \| notes` | Add to wishlist |
| `pot add: name \| clay \| volume_ml \| dedicated_to` | Add a yixing pot |
| `forget <section> <n>` | Remove entry n (1-based) from a section |
| `memory clear <section>` | Wipe an entire section |

Storage: `teabot_memory.json` in the project root (override with
`$TEABOT_MEMORY`). Auto-injected into every prompt as a `USER PROFILE` block
so the bot adapts recommendations to what you already own and like.

---

## Taobao helper

If the user message contains `taobao` (or `淘宝`), the bot enters helper mode:

1. Translates the product into a Chinese search query.
2. Builds Taobao + Tmall + Xianyu (闲鱼 secondhand) search URLs.
3. Retrieves authentication / fake-detection chunks from the corpus.
4. Retrieves trusted-seller mentions from the corpus.
5. Retrieves community pricing discussion from the corpus.

The bot will **not** claim to know live prices or stock — it explicitly
tells the user these are starter searches to open in their browser.

Trigger is intentionally strict (literal word match) so it never fires
accidentally.

---

## Project layout

```
TeaBot/
├── fetch_*.py              # one scraper per source (~9 files)
├── clean_bulk.py           # source-specific cleaning + dedup + promo filter
├── audit_data.py           # one-off corpus quality report
├── build_db_v2.py          # vector DB builder (sentence-aware chunking)
├── append_tieba_aged.py    # incremental ingest for new Tieba threads
├── teabot.py               # RAG engine + Gemini + memory + Taobao helper
├── webui.py                # Gradio web UI
├── urls.example.txt        # template for fetch_manual.py
├── requirements.txt
├── .env.example
├── LICENSE                 # all rights reserved, view-only
├── README.md
└── TECHNICAL_DOCUMENT.md   # deep engineering writeup

# Generated at runtime, all gitignored:
├── .env                    # your GEMINI_API_KEY
├── *_bulk.csv              # raw scraped data
├── *_bulk_clean.csv        # post-cleaning data fed into the DB
├── *_seen_*.txt            # scraper resume state
├── tea_database/           # Chroma persistent store
├── bm25_cache.pkl          # cached lexical index
└── teabot_memory.json      # your personal stash / preferences
```

---

## Troubleshooting

**"Collection 'tea_chat_history_v2' not found"** — run `python build_db_v2.py --reset`.

**`csv.Error: field larger than field limit`** — `csv.field_size_limit(sys.maxsize)`
is set in `audit_data.py`, `build_db_v2.py`, and `append_tieba_aged.py`. If you
write a script against the bulk CSVs, set it there too — zisha articles have
embedded newlines.

**Chinese characters appearing as `?`** — your terminal isn't UTF-8. Set
`LANG=en_US.UTF-8` (or your locale's UTF-8 variant).

**Gemini rate limits** — the bot auto-falls back from `gemini-flash-latest`
to `gemini-flash-lite-latest` on `429`. For heavier use, set `MODEL_NAME` in
`teabot.py` to a Pro model.

**Scraper hangs / IP block** — Chinese sites (zisha.com, puercn.com) sometimes
throttle. Each scraper writes a `*_seen_*.txt` file as it goes, so killing
and restarting picks up where it left off.

**Out of GPU memory** — the reranker is lazy-loaded; if your GPU is small you
can force CPU by editing the `device` argument in `teabot.py`'s CrossEncoder
construction.

---

## Adding a new source

1. Write `fetch_newsource.py` that outputs `newsource_bulk.csv` with the
   standard schema:
   `author/nickname, title, desc, timestamp, engagement/liked_count, source, forum, tid`
2. Add a cleaning function to `clean_bulk.py` (or use `passthrough`) and
   register it in the `CLEANERS` dict.
3. Add the source to `SOURCES` in `build_db_v2.py`.
4. Decide tier: add to `TIER_A_GROUPS` or `TIER_B_GROUPS` in `teabot.py`.
5. `python clean_bulk.py && python build_db_v2.py --reset`
6. `rm bm25_cache.pkl` so teabot rebuilds the lexical index on next start.

---

## Known limitations

- **No live prices or stock.** All retrieval is from the static corpus. The
  Taobao helper explicitly tells the user this.
- **Corpus recency.** Re-scrape periodically for new releases.
- **No vision input.** Identifying a yixing pot or wrapper from a photo
  would need Gemini's multimodal API; not wired in.
- **Personal memory is unencrypted JSON.** Fine for local single-user use;
  not safe for multi-tenant.

---

## License

All rights reserved. See [LICENSE](LICENSE).

This repository is published for portfolio and evaluation purposes only.
You are welcome to read and reference the code, but copying, redistributing,
or reusing it in another project requires prior written permission.

Scraped third-party content (not in this repo) is the property of the
respective platforms and authors. Respect each source's terms of service
when running the scrapers.
