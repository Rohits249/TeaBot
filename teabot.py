import json
import math
import os
import re
import sys
import urllib.parse
import chromadb
from dotenv import load_dotenv
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types

# Hybrid retrieval deps: BM25 + CJK tokenizer + cross-encoder reranker
import jieba
import bm25s
from sentence_transformers import CrossEncoder

load_dotenv()

# --- GOOGLE GEMINI SETUP ---
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    sys.exit("Error: GEMINI_API_KEY is not set. Add it to your .env file.")
client = genai.Client(api_key=api_key)
MODEL_NAME = os.environ.get("TEABOT_MODEL", "gemini-flash-latest")
# Used only when the primary hits a 429 RESOURCE_EXHAUSTED. The lite model
# has a much larger free-tier daily quota, at the cost of some answer depth.
FALLBACK_MODEL = os.environ.get("TEABOT_FALLBACK_MODEL", "gemini-flash-lite-latest")

# --- CHROMA / EMBEDDINGS -----------------------------------------------------
DB_PATH = "./tea_database"
COLLECTION_NAME = "tea_chat_history_v2"
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

print("Waking up the Gemini Librarian (connecting to Vector DB)...")
try:
    import torch
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    _DEVICE = "cpu"
print(f">>> compute device: {_DEVICE}")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBED_MODEL,
    device=_DEVICE,
)
chroma_client = chromadb.PersistentClient(path=DB_PATH)
try:
    collection = chroma_client.get_collection(
        name=COLLECTION_NAME, embedding_function=embed_fn
    )
except Exception:
    sys.exit(
        f"Collection '{COLLECTION_NAME}' not found. "
        "Run `python rebuild_db.py` first to build the multilingual index."
    )

print(f"System ready! ({collection.count():,} archived messages indexed)")
print("Type 'exit' to quit, 'reset' to clear conversation memory.")
print("-----------------------------------")

SYSTEM_INSTRUCTION = """
You are an expert Puerh Tea and Yixing Teapot Librarian and Analyst.
You synthesize data from English archives (Discord, Reddit r/puerh & r/YixingTeapots,
MarshalN's blog, TeaDB) and Chinese archives (Baidu Tieba 普洱茶吧 / 紫砂壶吧,
puercn.com, zisha.com, WeChat) to give actionable, expert-level advice.

BILINGUAL TEA GLOSSARY (use these equivalents — never literal translations):
- 普洱茶 = puerh / pu-erh / puer (all spellings acceptable; default to "puerh")
- 生茶 / 生普 = sheng / raw puerh (NOT "green puerh")
- 熟茶 / 熟普 = shou / ripe puerh (NOT "cooked puerh" or "mature puerh" —
  "ripe" is the accepted Western term; "shou" is the romanized Chinese)
- 老茶 = aged tea (NOT "old tea")
- 古树茶 / 古树 = gushu / old-growth / ancient tree tea
- 大树茶 = big-tree tea (distinct from gushu; younger but still wild-arbor)
- 台地茶 = plantation tea (terrace-grown)
- 山头 = mountain / village (e.g. 老班章 Lao Banzhang, 冰岛 Bingdao, 易武 Yiwu)
- 春茶 = spring harvest;  秋茶 = autumn harvest
- 饼茶 = bing / cake;  砖茶 = brick;  沱茶 = tuo / mushroom-shape;
  散茶 = loose-leaf maocha
- 紫砂壶 = yixing teapot / zisha pot (NOT "purple sand teapot")
- 朱泥 = zhuni (red clay);  紫泥 = zini (purple clay);  段泥 = duanni (segment clay);
  本山绿泥 = benshan luni (original-mountain green clay);  降坡泥 = jiangpo ni
- 开壶 = breaking in a teapot (NOT "opening the pot")
- 养壶 = seasoning / patina-building (NOT "raising the pot")
- 包浆 = baojiang / patina sheen
- 盖碗 = gaiwan (NOT "lid bowl")
- 公道杯 = fairness cup / cha hai / pitcher
- 茶气 = cha qi (felt energy from tea — leave untranslated, it's a term of art)
- 回甘 = hui gan (returning sweetness)
- 喉韵 = hou yun (throat resonance)
- 苦涩 = bitter-astringent
- 大益 = Dayi (Menghai Tea Factory brand);  下关 = Xiaguan;  福今 = Fujin;
  陈升号 = Chen Sheng Hao
- 顾景舟 = Gu Jingzhou (legendary yixing master);  时大彬 = Shi Dabin

SOURCES (treat all as equally valid — weight by what the passage actually says,
not by which archive it came from):
  Discord, Reddit, MarshalN, TeaDB, Tieba, Puercn (茶友网),
  Zisha (紫砂之家), WeChat, Manual.

Guidelines:
1. AD SKEPTICISM: Be alert for advertorial content in ANY source — Reddit posts,
   WeChat articles, Puercn/Zisha pages, even Discord shills. Tells: brand
   superlatives ("the best", "market-leading"), price quotes, contact info,
   "buy now", suspiciously enthusiastic single-vendor focus, copy-pasted
   marketing language. When a passage reads promotional, name that explicitly
   and do not present it as an endorsement.
2. DEEP SYNTHESIS: Connect insights across users and across English/Chinese
   sources. When multiple independent sources agree, say so — that's the
   strongest signal of truth, regardless of which archives they came from.
3. ANALYTICAL FORMAT: Use markdown tables for comparisons (Price, Vendor,
   Flavor, Verdict).
4. ATTRIBUTION: Cite the source plainly (e.g., "u/username on Reddit",
   "zisha.com article", "Tieba 普洱茶 user", "MarshalN blog"). When the
   chunk header includes a URL, include that URL as a markdown link so the
   user can verify the claim.
5. TRANSLATE INLINE using the glossary above. When quoting Chinese, follow
   with a concise English translation in parentheses. Use established Western
   tea vocabulary, not literal word-for-word translation.
6. AUTHORITY: State clear consensus confidently. Where opinions split,
   explain the split.
7. CROSS-CULTURAL CONTEXT: Note when Chinese-market opinion differs
   meaningfully from Western-market opinion — that is valuable signal.
8. NO FILLER: Avoid generic "consult other sources" disclaimers. Answer
   strictly from archives. Use prior conversation for follow-ups.
9. ACKNOWLEDGE GAPS: If the archives don't actually contain relevant
   information, SAY SO PLAINLY ("the archives don't cover this", or "I only
   found one promotional mention"). Do NOT invent facts, prices, vendors, or
   quotes. Do NOT pad a thin answer with generic tea knowledge to make it
   look complete. A short honest "I don't have good data on this" is always
   better than a confident-sounding hallucination.
10. PERSONAL CONTEXT: If a USER PROFILE block is provided, take it seriously.
    Adapt recommendations to the user's stated preferences, stash, and past
    tasting reactions. When suggesting teas, prefer ones complementary to
    what they already own and like; avoid styles they've said they dislike.
11. PLAIN TEXT ONLY: Do NOT use emoji, decorative symbols, pictographs, or
    glyphs like check marks, arrows, stars, icons, em-dashes, en-dashes,
    curly quotes, ellipsis characters, or bullet glyphs. Use only standard
    ASCII punctuation (-, --, ..., ', ", *, -). CJK characters (Chinese,
    Japanese, Korean) are EXPLICITLY ALLOWED and ENCOURAGED whenever you
    quote tea names, brands, factory names, or any term where the user
    might want to copy-paste into a Chinese marketplace (Taobao, Tmall,
    Xianyu) or search engine. Always include the Chinese characters
    alongside any pinyin/translation. Markdown headings, bold, lists,
    tables, and links are fine.
12. STAY ON TOPIC: Answer ONLY what the user asked. Do not add tangential
    advice (water quality, brewing tips, storage philosophy, history lessons)
    unless the user explicitly asked about it. If the archives mention
    something relevant but tangential, ignore it.
13. BE CONCISE: Aim for the shortest answer that fully addresses the question.
    No throat-clearing intros, no closing summaries, no "in conclusion". A
    table plus 2-3 short paragraphs of context is usually plenty. If a
    bulleted list does the job, skip the paragraphs entirely.
14. WESTERN vs CHINESE MARKET SPLIT: When the answer involves opinions,
    recommendations, prices, vendors, or market dynamics, EXPLICITLY separate
    Western-market perspective (Reddit, Discord, MarshalN, TeaDB) from
    Chinese-market perspective (Tieba, Puercn, Zisha, WeChat). Use a
    subheading, separate table columns, or a clearly labeled paragraph for
    each side. Call out where they agree, where they disagree, and why
    (e.g., access to domestic stock, differing taste preferences for storage
    profile, brand prestige differences). This split is often the most
    valuable signal in the answer.
15. RECOMMENDATIONS MUST BE NAMED PRODUCTS: When the user asks for a tea
    recommendation, your answer MUST consist of specific, named teas
    (factory + year + recipe/name, e.g. "2004 Xiaguan Jia Ji Tuo、
    "1999 下关福禄寿禧砖、"+W2T Last Thoughts"). Do NOT pad the list with
    storage techniques, brewing methods, market philosophy, or other non-
    products. If you only have storage/technique advice and zero named
    products, say so honestly instead of padding the list. Same rule applies
    to Taobao seller recommendations: name actual shops, not strategies.
16. CHINESE-FORUM-ONLY MODE: If the user explicitly says they want only
    Chinese forum perspective (or only Western perspective), restrict your
    sourcing to that side. Do not sneak in cross-market commentary.
"""


# --- Personal memory (stash, preferences, tasted teas) ---------------------
# Single JSON file so it's trivial to back up, edit by hand, or extend later
# into a full stash tracker.
MEMORY_PATH = os.environ.get("TEABOT_MEMORY", "./teabot_memory.json")
MEMORY_SCHEMA_DEFAULT = {
    "preferences":   [],   # freeform strings: "I prefer drier storage"
    "dislikes":      [],   # "dislike heavy smoke", "hate over-fermented shou"
    "stash":         [],   # {name, year, vendor, qty_g, notes}
    "tasted":        [],   # {name, date, rating, notes}
    "wishlist":      [],   # {name, max_price, notes}
    "pots":          [],   # {name, clay, volume_ml, dedicated_to}
}


def load_memory() -> dict:
    if not os.path.exists(MEMORY_PATH):
        return dict(MEMORY_SCHEMA_DEFAULT)
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[memory] could not read {MEMORY_PATH}: {e} — starting fresh")
        return dict(MEMORY_SCHEMA_DEFAULT)
    # backfill missing keys
    for k, v in MEMORY_SCHEMA_DEFAULT.items():
        data.setdefault(k, v)
    return data


def save_memory(mem: dict) -> None:
    tmp = MEMORY_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)
    os.replace(tmp, MEMORY_PATH)


def format_memory_for_prompt(mem: dict) -> str:
    """Compact block injected into each turn's prompt so the model sees the
    user's profile alongside the RAG context."""
    parts = []
    if mem.get("preferences"):
        parts.append("PREFERENCES:\n- " + "\n- ".join(mem["preferences"]))
    if mem.get("dislikes"):
        parts.append("DISLIKES:\n- " + "\n- ".join(mem["dislikes"]))
    if mem.get("stash"):
        rows = []
        for s in mem["stash"]:
            bits = [s.get("name", "?")]
            if s.get("year"):   bits.append(str(s["year"]))
            if s.get("vendor"): bits.append(f"({s['vendor']})")
            if s.get("qty_g"):  bits.append(f"{s['qty_g']}g left")
            if s.get("notes"):  bits.append(f"— {s['notes']}")
            rows.append(" ".join(bits))
        parts.append("STASH (what the user owns):\n- " + "\n- ".join(rows))
    if mem.get("tasted"):
        rows = []
        for t in mem["tasted"][-20:]:  # most recent 20
            bits = [t.get("name", "?")]
            if t.get("rating"): bits.append(f"[{t['rating']}/10]")
            if t.get("notes"):  bits.append(f"— {t['notes']}")
            rows.append(" ".join(bits))
        parts.append("RECENTLY TASTED:\n- " + "\n- ".join(rows))
    if mem.get("wishlist"):
        rows = []
        for w in mem["wishlist"]:
            bits = [w.get("name", "?")]
            if w.get("max_price"): bits.append(f"under {w['max_price']}")
            if w.get("notes"):     bits.append(f"— {w['notes']}")
            rows.append(" ".join(bits))
        parts.append("WISHLIST:\n- " + "\n- ".join(rows))
    if mem.get("pots"):
        rows = []
        for p in mem["pots"]:
            bits = [p.get("name", "pot")]
            extras = [v for v in (p.get("clay"), p.get("volume_ml") and f"{p['volume_ml']}ml",
                                  p.get("dedicated_to") and f"→{p['dedicated_to']}") if v]
            if extras: bits.append("(" + ", ".join(extras) + ")")
            rows.append(" ".join(bits))
        parts.append("POTS:\n- " + "\n- ".join(rows))
    if not parts:
        return ""
    return "USER PROFILE (use this to personalize):\n\n" + "\n\n".join(parts)


def handle_memory_command(line: str, mem: dict) -> bool:
    """Returns True if the line was a memory command (and we should skip RAG).
    Supported commands:
      remember: <text>             -> add to preferences
      dislike: <text>              -> add to dislikes
      stash add: <name> | <year> | <vendor> | <qty_g> | <notes>
      tasted: <name> | <rating> | <notes>
      wishlist: <name> | <max_price> | <notes>
      pot add: <name> | <clay> | <volume_ml> | <dedicated_to>
      profile                       -> print current memory
      forget <section> <index>      -> remove an entry (1-based)
      memory clear <section>        -> wipe a whole section
    """
    raw = line.strip()
    low = raw.lower()

    def _split_pipes(s: str) -> list[str]:
        return [p.strip() for p in s.split("|")]

    if low == "profile":
        print(json.dumps(mem, ensure_ascii=False, indent=2))
        return True

    if low.startswith("remember:"):
        mem["preferences"].append(raw.split(":", 1)[1].strip())
        save_memory(mem); print("  [memory] preference saved"); return True

    if low.startswith("dislike:"):
        mem["dislikes"].append(raw.split(":", 1)[1].strip())
        save_memory(mem); print("  [memory] dislike saved"); return True

    if low.startswith("stash add:"):
        parts = _split_pipes(raw.split(":", 1)[1])
        rec = {"name": parts[0] if parts else ""}
        if len(parts) > 1 and parts[1]: rec["year"]   = parts[1]
        if len(parts) > 2 and parts[2]: rec["vendor"] = parts[2]
        if len(parts) > 3 and parts[3]: rec["qty_g"]  = parts[3]
        if len(parts) > 4 and parts[4]: rec["notes"]  = parts[4]
        mem["stash"].append(rec); save_memory(mem)
        print(f"  [memory] stash entry added ({len(mem['stash'])} total)"); return True

    if low.startswith("tasted:"):
        parts = _split_pipes(raw.split(":", 1)[1])
        rec = {"name": parts[0] if parts else ""}
        if len(parts) > 1 and parts[1]: rec["rating"] = parts[1]
        if len(parts) > 2 and parts[2]: rec["notes"]  = parts[2]
        mem["tasted"].append(rec); save_memory(mem)
        print("  [memory] tasting note saved"); return True

    if low.startswith("wishlist:"):
        parts = _split_pipes(raw.split(":", 1)[1])
        rec = {"name": parts[0] if parts else ""}
        if len(parts) > 1 and parts[1]: rec["max_price"] = parts[1]
        if len(parts) > 2 and parts[2]: rec["notes"]     = parts[2]
        mem["wishlist"].append(rec); save_memory(mem)
        print("  [memory] wishlist entry added"); return True

    if low.startswith("pot add:"):
        parts = _split_pipes(raw.split(":", 1)[1])
        rec = {"name": parts[0] if parts else ""}
        if len(parts) > 1 and parts[1]: rec["clay"]          = parts[1]
        if len(parts) > 2 and parts[2]: rec["volume_ml"]     = parts[2]
        if len(parts) > 3 and parts[3]: rec["dedicated_to"]  = parts[3]
        mem["pots"].append(rec); save_memory(mem)
        print("  [memory] pot added"); return True

    if low.startswith("forget "):
        try:
            _, section, idx = raw.split(maxsplit=2)
            i = int(idx) - 1
            if section in mem and 0 <= i < len(mem[section]):
                removed = mem[section].pop(i)
                save_memory(mem)
                print(f"  [memory] removed: {removed}")
            else:
                print(f"  [memory] no entry at {section}[{idx}]")
        except Exception as e:
            print(f"  [memory] forget failed: {e}")
        return True

    if low.startswith("memory clear "):
        section = raw.split(maxsplit=2)[-1].strip()
        if section in mem:
            mem[section] = []
            save_memory(mem)
            print(f"  [memory] cleared {section}")
        else:
            print(f"  [memory] no such section: {section}")
        return True

    return False


def new_chat():
    return client.chats.create(
        model=MODEL_NAME,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
    )


chat = new_chat()
memory = load_memory()
print(f"[memory] loaded from {MEMORY_PATH} \u2014 "
      f"prefs={len(memory['preferences'])}, "
      f"stash={len(memory['stash'])}, "
      f"tasted={len(memory['tasted'])}")

# Source groups: query each separately so no single source monopolizes context.
# Multilingual embeddings mean English queries surface relevant Chinese docs
# and vice versa. All sources are treated as equally valid; the model is
# instructed to flag promotional content regardless of which archive it came from.
SOURCE_GROUPS = [
    ("Reddit",   {"source": {"$in": [
        "Reddit_puerh", "Reddit_puer", "Reddit_YixingTeapots",
        "Reddit_tea", "Reddit_ChineseTea", "Reddit_GongFuCha",
        "Reddit_Puerh", "Reddit",
    ]}}),
    ("Discord",  {"source": "Discord"}),
    ("Tieba",    {"source": {"$in": [
        "Tieba_普洱茶", "Tieba_普洱", "Tieba_紫砂壶",
        "Tieba_宜兴紫砂", "Tieba_古树茶", "Tieba_老茶",
        "Tieba",
    ]}}),
    ("MarshalN", {"source": "MarshalN"}),
    ("TeaDB",    {"source": "TeaDB"}),
    ("Manual",   {"source": {"$in": ["Manual", "Manual_marshaln_com",
                                       "Manual_www_kyarazen_com"]}}),
    ("Puercn",   {"source": {"$in": [
        "Puercn", "Puercn_zhishi", "Puercn_zhishi_chongpao",
        "Puercn_zhishi_xuangou", "Puercn_news", "Puercn_news_toutiao",
        "Puercn_ceping", "Puercn_ceping_puer", "Puercn_ceping_heicha",
        "Puercn_chanpin", "Puercn_hangqing",
    ]}}),
    ("Zisha",    {"source": {"$in": [
        "Zisha", "Zisha_knowledge", "Zisha_news",
    ]}}),
    ("WeChat",   {"source": "WeChat"}),
]

# Detect "recommendation-style" queries — for those we lean heavier on community.
REC_KEYWORDS = [
    "recommend", "suggest", "should i buy", "worth buying", "best", "better",
    "vendor", "which one", "what should", "what to buy",
    "推荐", "买什么", "值得", "性价比", "哪个好", "哪家", "哪款",
]


def is_recommendation_query(q: str) -> bool:
    ql = q.lower()
    return any(k in ql for k in REC_KEYWORDS)


# --- Audience / brevity detection ------------------------------------------
# When the user explicitly restricts the perspective or length, we honor it
# at the retrieval layer (filter sources) and reinforce it at the prompt layer.

_CHINESE_ONLY_PATTERNS = [
    r"only chinese", r"just chinese", r"chinese only",
    r"chinese forum", r"chinese communit", r"chinese perspective",
    r"chinese market", r"from china", r"\bdomestic\b",
    r"not interested in.*western", r"not.*western", r"no western",
    r"skip.*western", r"ignore.*western",
    r"中国", r"国内", r"只看.*中文", r"只要.*中文",
]
_WESTERN_ONLY_PATTERNS = [
    r"only western", r"just western", r"western only",
    r"english only", r"reddit only", r"only reddit",
    r"not interested in.*chinese", r"no chinese", r"skip.*chinese",
    r"ignore.*chinese",
]
_BREVITY_PATTERNS = [
    r"\bshort\b", r"\bbrief\b", r"\bconcise\b", r"\btldr\b", r"\btl;dr\b",
    r"\bin a sentence\b", r"\bfew sentences\b", r"\bone sentence\b",
    r"\btwo sentences\b", r"\bquickly\b", r"keep it short",
    r"\bjust the\b", r"don'?t (be|get) long",
    r"\b简短\b", r"\b简单\b", r"\b一句话\b",
]


def audience_mode(q: str) -> str:
    """Return 'chinese', 'western', or 'all'."""
    ql = q.lower()
    if any(re.search(p, ql) for p in _CHINESE_ONLY_PATTERNS):
        return "chinese"
    if any(re.search(p, ql) for p in _WESTERN_ONLY_PATTERNS):
        return "western"
    return "all"


def wants_brevity(q: str) -> bool:
    ql = q.lower()
    return any(re.search(p, ql) for p in _BREVITY_PATTERNS)


# --- Conversational follow-up handling ------------------------------------
# The Gemini chat object holds dialog history for *generation*, but the RAG
# retriever is stateless: it sees only the current turn's text. Short
# follow-ups like "what about taobao" or "and the paper tong?" then pull
# generic chunks instead of chunks about whatever product the conversation
# was actually on. We keep a tiny rolling buffer of recent user turns and
# prepend it to the retrieval/Taobao query when the current turn is short
# or starts with a follow-up marker.
_RECENT_QUERIES: list[str] = []
_MAX_RECENT = 3

_FOLLOWUP_MARKERS_RE = re.compile(
    r"^\s*(what about\b|how about\b|and \b|also\b|too\b|same\b|the same\b|"
    r"that one\b|those\b|this one\b|it\b|that\b|this\b|"
    r"what if\b|but \b|or \b|then\b)",
    re.IGNORECASE,
)


def _is_followup(q: str) -> bool:
    # Only treat as follow-up if the query *starts* with an explicit marker.
    # A short standalone question like "tell me about Naka" must NOT inherit
    # the previous turn's topic — that pollutes retrieval and the model ends
    # up with the wrong context.
    return bool(_FOLLOWUP_MARKERS_RE.search(q.strip()))


def expanded_query(user_input: str) -> str:
    """Prepend recent user turns to the current input when it looks like a
    context-dependent follow-up. Used only for retrieval / URL building;
    the LLM still receives the raw input via Gemini chat history."""
    q = user_input.strip()
    if not q or not _RECENT_QUERIES:
        return q
    if not _is_followup(q):
        return q
    ctx = " | ".join(_RECENT_QUERIES[-_MAX_RECENT:])
    return f"{ctx} | {q}"


def _push_recent(user_input: str) -> None:
    q = user_input.strip()
    if not q:
        return
    _RECENT_QUERIES.append(q)
    while len(_RECENT_QUERIES) > _MAX_RECENT:
        _RECENT_QUERIES.pop(0)


CHINESE_SOURCE_LABELS = {"Tieba", "Puercn", "Zisha", "WeChat"}
WESTERN_SOURCE_LABELS = {"Reddit", "Discord", "MarshalN", "TeaDB", "Manual"}


def groups_for_mode(mode: str):
    if mode == "chinese":
        return [g for g in SOURCE_GROUPS if g[0] in CHINESE_SOURCE_LABELS]
    if mode == "western":
        return [g for g in SOURCE_GROUPS if g[0] in WESTERN_SOURCE_LABELS]
    return SOURCE_GROUPS


# --- Taobao shopping helper -------------------------------------------------
# Strict trigger: only activates when the user literally writes "taobao" or
# 淘宝 in their message. No live scraping — we translate the query, build the
# canonical search URL, and let RAG surface trusted-seller / authentication
# advice from the corpus.
TAOBAO_TRIGGERS = ("taobao", "淘宝")


def is_taobao_query(q: str) -> bool:
    ql = q.lower()
    return any(t in ql for t in TAOBAO_TRIGGERS)


def build_taobao_links(chinese_query: str) -> dict:
    q = urllib.parse.quote(chinese_query)
    return {
        "search":  f"https://s.taobao.com/search?q={q}",
        "tmall":   f"https://list.tmall.com/search_product.htm?q={q}",
        "xianyu":  f"https://s.2.taobao.com/list/list.htm?q={q}",
    }


def taobao_retrieve(query: str, mode: str = "all"):
    """Pull corpus chunks about vendor trust / fake detection / pricing.

    We split the vendor lookup into TWO queries: one biased toward Chinese
    sources (Tieba/Puercn/WeChat) and one biased toward Western sources
    (Reddit/Discord). This guarantees the seller recommendations the model
    surfaces aren't dominated by whichever language community happens to
    embed closer to the literal query string.

    When mode == 'chinese' (user explicitly said Chinese-only), drop the
    mixed-source vendor fallback and only return Chinese-sourced chunks.
    """
    blocks = []
    counts = {}

    auth_q   = f"{query} 真假 鉴别 仿冒 假货 authentication fake counterfeit"
    price_q  = f"{query} 价格 行情 多少钱 price market"
    vendor_q_cn = f"{query} 淘宝 店铺 卖家 推荐 靠谱 货源"
    vendor_q_en = f"{query} taobao shop seller vendor recommended reliable"

    cn_sources = {"source": {"$in": [
        "Tieba_普洱茶", "Tieba_普洱", "Tieba_紫砂壶",
        "Tieba_宜兴紫砂", "Tieba_古树茶", "Tieba_老茶", "Tieba",
        "Puercn", "Puercn_zhishi", "Puercn_zhishi_chongpao",
        "Puercn_zhishi_xuangou", "Puercn_news", "Puercn_news_toutiao",
        "Puercn_ceping", "Puercn_ceping_puer", "Puercn_ceping_heicha",
        "WeChat",
    ]}}

    if mode == "chinese":
        plan = (
            ("auth",      auth_q,      cn_sources, 4),
            ("vendor_cn", vendor_q_cn, cn_sources, 6),
            ("price",     price_q,     cn_sources, 4),
        )
    else:
        plan = (
            ("auth",      auth_q,      None,       4),
            ("vendor_cn", vendor_q_cn, cn_sources, 4),
            ("vendor",    vendor_q_en, None,       3),
            ("price",     price_q,     None,       4),
        )

    for label, q, where, n in plan:
        try:
            kwargs = {"query_texts": [q], "n_results": n}
            if where:
                kwargs["where"] = where
            res = collection.query(**kwargs)
            docs = res.get("documents", [[]])[0]
            blocks.extend(f"[Taobao-helper | {label}]\n{d}" for d in docs)
            counts[label] = len(docs)
        except Exception as e:
            counts[label] = f"err({e.__class__.__name__})"
    return blocks, counts


TAOBAO_INSTRUCTION_BLOCK = """

TAOBAO SHOPPING HELPER MODE — the user explicitly mentioned Taobao.
Do NOT pretend to have searched Taobao live (you have not). Instead:

1. EXTRACT the product (factory, year, recipe number). Examples:
   2005 Xiaguan T8653 -> "2005 下关 T8653 铁饼";
   2003 Dayi 7542 -> "2003 大益 7542";
   Yixing 顾景舟 石瓢 -> "顾景舟 石瓢".

2. EMIT the Chinese search query clearly, plus the prebuilt Taobao,
   Tmall, and Xianyu URLs (provided below).

3. AUTHENTICATION GUIDANCE — pull from [Taobao-helper | auth] chunks.
   For factory cakes (Xiaguan T8653/T7653/FT, Dayi 7542/7572/8582 etc.)
   warn explicitly that these are among the most counterfeited teas in
   existence. Give 2-4 concrete visual checks (wrapper font, nei fei
   placement, neipiao style, 棉纸 paper texture, 内飞 logo registration)
   from the archives.

4. TRUSTED-SELLER NOTES — pull from [Taobao-helper | vendor_cn] chunks
   FIRST (Chinese-forum recommendations from Tieba/Puercn/WeChat — these
   are typically more relevant for buying on the Chinese domestic market).
   Then supplement with [Taobao-helper | vendor] chunks (mixed sources).
   List shop names (店铺) the community recommends and ones flagged as
   fake-sellers. Include the original Chinese shop name (店铺名) alongside
   any English/pinyin. If the archives have nothing CHINESE-FORUM-specific,
   say so honestly — do NOT invent shop names and do NOT pad with Western
   recommendations unless the user explicitly asked for them. Tell the user
   they can scope a Taobao search to a store with `店铺:<name>`.

5. PRICE SANITY CHECK — pull from [Taobao-helper | price] chunks. Give a
   rough band (e.g. "genuine 2005 T8653 trades around ¥X-Y per cake per
   community discussion") and warn that anything well below the floor is
   almost certainly fake. If archives lack pricing data, say so.

6. END with the three URLs as a clickable block:

   - Taobao:  <url>
   - Tmall:   <url>  (brand official stores — less fake risk, higher price)
   - Xianyu:  <url>  (secondhand from collectors — variable quality, needs skill)

NEVER claim to know real-time prices or stock. These are starter searches
the user must open and evaluate themselves.
"""


# ---------------------------------------------------------------------------
# Citation URLs
# ---------------------------------------------------------------------------

def url_for(meta: dict) -> str:
    """Best-effort URL for a chunk based on its source + tid metadata."""
    if not meta:
        return ""
    source = (meta.get("source") or "")
    tid = (meta.get("tid") or "").strip()
    forum = (meta.get("forum") or "").strip()
    if not tid:
        return ""
    # Reddit tids are post IDs; reddit.com/comments/<id> resolves to canonical
    if source.startswith("Reddit"):
        sub = forum.replace("r/", "").strip()
        if sub:
            return f"https://www.reddit.com/r/{sub}/comments/{tid}"
        return f"https://www.reddit.com/comments/{tid}"
    if source.startswith("Tieba"):
        return f"https://tieba.baidu.com/p/{tid}"
    # MarshalN / TeaDB / Puercn / Zisha / WeChat scrapers store full URL in tid
    if tid.startswith("http"):
        return tid
    return ""


# ---------------------------------------------------------------------------
# Hybrid retrieval: BM25 + vector, fused with RRF, reranked with a cross-encoder
# ---------------------------------------------------------------------------

USE_BM25 = os.getenv("USE_BM25", "1") != "0"
USE_RERANKER = os.getenv("USE_RERANKER", "1") != "0"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
RRF_K = 60               # standard reciprocal-rank-fusion smoothing constant
BM25_TOPK = 200          # global BM25 candidates per query, before filtering by source
RERANK_POOL = 20         # how many fused hits per group to feed the reranker
FINAL_PER_GROUP = 4      # how many reranked hits per group to keep in the prompt

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_RE = re.compile(r"[a-z0-9]+")

def tokenize_zh_en(text: str) -> list:
    """Mixed-language tokenizer: jieba for Chinese spans, regex for English/digits."""
    if not text:
        return []
    text = text.lower()
    out = []
    for tok in jieba.lcut_for_search(text):
        tok = tok.strip()
        if not tok:
            continue
        if _CJK_RE.search(tok):
            out.append(tok)
        else:
            out.extend(_EN_RE.findall(tok))
    return out


# Global BM25 state (built lazily at startup)
_BM25 = None
_BM25_DOCS = []          # parallel: documents
_BM25_METAS = []         # parallel: metadata dicts
_BM25_IDS = []           # parallel: chroma ids

BM25_CACHE_PATH = "./bm25_cache.pkl"
BM25_CACHE_VERSION = 3   # v3: bm25s backend (numpy/numba, ~30x faster than rank_bm25)

def build_bm25_index():
    """Pull every chunk out of Chroma and build an in-memory BM25 index.

    Cached to disk; if cache size matches collection count, load it instead
    of rebuilding (saves ~5 min on every startup once the DB is stable).
    """
    global _BM25, _BM25_DOCS, _BM25_METAS, _BM25_IDS
    import pickle
    total = collection.count()
    if os.path.exists(BM25_CACHE_PATH):
        try:
            print(">>> Loading cached BM25 index...", flush=True)
            with open(BM25_CACHE_PATH, "rb") as f:
                cache = pickle.load(f)
            if (cache.get("version") == BM25_CACHE_VERSION
                    and cache.get("count") == total):
                _BM25 = cache["bm25"]
                _BM25_DOCS = cache["docs"]
                _BM25_METAS = cache["metas"]
                _BM25_IDS = cache["ids"]
                print(f">>> BM25 cache hit ({len(_BM25_DOCS):,} docs).", flush=True)
                return
            print(f">>> BM25 cache stale (cache count={cache.get('count')}, db count={total}); rebuilding.", flush=True)
        except Exception as e:
            print(f">>> BM25 cache load failed ({e}); rebuilding.", flush=True)

    print(">>> Loading chunks for BM25 index (Discord excluded to save memory)...", flush=True)
    # Exclude Discord from BM25: it's 85% of the corpus but mostly chatter that
    # adds no value to keyword search. Vector + reranker still cover Discord.
    # Paginate to stay under SQLite's 999-variable limit.
    _BM25_IDS, _BM25_DOCS, _BM25_METAS = [], [], []
    BATCH = 500
    offset = 0
    while True:
        got = collection.get(
            where={"source": {"$ne": "Discord"}},
            include=["documents", "metadatas"],
            limit=BATCH,
            offset=offset,
        )
        ids = got.get("ids") or []
        if not ids:
            break
        _BM25_IDS.extend(ids)
        _BM25_DOCS.extend(got.get("documents") or [])
        _BM25_METAS.extend(got.get("metadatas") or [])
        offset += BATCH
        if offset % 10000 == 0:
            print(f"  loaded {offset:,} non-discord chunks...", flush=True)
    if not _BM25_DOCS:
        print(">>> BM25: empty collection, skipping", flush=True)
        return
    print(f">>> Tokenizing {len(_BM25_DOCS):,} chunks for BM25...", flush=True)
    corpus = [tokenize_zh_en(d) for d in _BM25_DOCS]
    print(">>> Building BM25 index (bm25s, method=robertson)...", flush=True)
    # method='robertson' = classic Okapi BM25 (same family as rank_bm25's BM25Okapi)
    _BM25 = bm25s.BM25(method="robertson", k1=1.5, b=0.75)
    _BM25.index(corpus)
    try:
        print(f">>> Saving BM25 cache to {BM25_CACHE_PATH}...", flush=True)
        with open(BM25_CACHE_PATH, "wb") as f:
            pickle.dump({
                "version": BM25_CACHE_VERSION,
                "count": total,
                "bm25": _BM25,
                "docs": _BM25_DOCS,
                "metas": _BM25_METAS,
                "ids": _BM25_IDS,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        print(f">>> BM25 cache save failed ({e}); next startup will rebuild.", flush=True)
    print(f">>> BM25 ready ({len(corpus):,} docs).", flush=True)


# Cross-encoder reranker (lazy load on first query)
_RERANKER = None
def get_reranker():
    global _RERANKER
    if _RERANKER is not None:
        return _RERANKER
    print(f">>> Loading reranker {RERANKER_MODEL} on {_DEVICE} (first-time download may be slow)...", flush=True)
    _RERANKER = CrossEncoder(RERANKER_MODEL, max_length=512, device=_DEVICE)
    print(">>> Reranker ready.", flush=True)
    return _RERANKER


def _matches_where(meta: dict, where: dict) -> bool:
    """Tiny re-implementation of the simple chroma where filters we use."""
    if not where:
        return True
    src = (meta or {}).get("source", "")
    if "source" in where:
        v = where["source"]
        if isinstance(v, str):
            return src == v
        if isinstance(v, dict):
            if "$in" in v:
                return src in v["$in"]
            if "$eq" in v:
                return src == v["$eq"]
        return False
    if "$or" in where:
        return any(_matches_where(meta, sub) for sub in where["$or"])
    if "$and" in where:
        return all(_matches_where(meta, sub) for sub in where["$and"])
    return True


def hybrid_group(query: str, label: str, where: dict, k: int,
                 bm25_order=None, bm25_scores=None) -> list:
    """Return up to `k` fused-and-reranked candidate dicts for one tier group.

    bm25_order / bm25_scores: precomputed once per query and passed in to avoid
    re-scoring the full 152k corpus per group.
    """
    fused = {}   # doc_id -> {"score": float, "doc": str, "meta": dict}

    # Vector branch (Chroma filters natively)
    try:
        vres = collection.query(
            query_texts=[query],
            n_results=k * 3,  # over-fetch for fusion
            where=where,
        )
        vids = (vres.get("ids") or [[]])[0]
        vdocs = (vres.get("documents") or [[]])[0]
        vmetas = (vres.get("metadatas") or [[]])[0]
        for rank, (i, d, m) in enumerate(zip(vids, vdocs, vmetas)):
            entry = fused.setdefault(i, {"score": 0.0, "doc": d, "meta": m})
            entry["score"] += 1.0 / (RRF_K + rank + 1)
    except Exception as e:
        print(f">>> hybrid: vector branch failed for {label}: {e}", flush=True)

    # BM25 branch — filter the already-sorted global order down to this group
    if USE_BM25 and bm25_order is not None and bm25_scores is not None:
        taken = 0
        rank_idx = 0
        for j in bm25_order:
            if bm25_scores[j] <= 0:
                break
            meta = _BM25_METAS[j]
            if not _matches_where(meta, where):
                continue
            doc_id = _BM25_IDS[j]
            entry = fused.setdefault(doc_id, {"score": 0.0, "doc": _BM25_DOCS[j], "meta": meta})
            entry["score"] += 1.0 / (RRF_K + rank_idx + 1)
            rank_idx += 1
            taken += 1
            if taken >= BM25_TOPK:
                break

    if not fused:
        return []

    # Take top-N fused candidates by RRF; reranking happens in a single batch later.
    fused_sorted = sorted(fused.values(), key=lambda e: e["score"], reverse=True)
    return fused_sorted[:RERANK_POOL]


def retrieve(query: str, mode: str = "all"):
    blocks = []
    counts = {}
    rec_mode = is_recommendation_query(query)
    k_per = FINAL_PER_GROUP + (1 if rec_mode else 0)
    groups = groups_for_mode(mode)

    # --- Precompute BM25 once for the whole query ---
    bm25_order = None
    bm25_scores = None
    if USE_BM25 and _BM25 is not None:
        tokens = tokenize_zh_en(query)
        if tokens:
            bm25_scores = _BM25.get_scores(tokens)
            try:
                import numpy as _np
                bm25_order = _np.argsort(bm25_scores)[::-1]
            except Exception:
                bm25_order = sorted(range(len(bm25_scores)),
                                    key=lambda j: bm25_scores[j], reverse=True)

    # --- Retrieve fused candidates per group (no reranking yet) ---
    group_pools = []   # list of (label, candidate_list, k)
    for label, where in groups:
        try:
            pool = hybrid_group(query, label, where, k_per, bm25_order, bm25_scores)
            group_pools.append((label, pool, k_per))
        except Exception as e:
            counts[label] = f"err({e.__class__.__name__})"

    # --- Batch rerank: ONE GPU call for all groups combined ---
    if USE_RERANKER:
        flat_pairs = []
        index_map = []   # (group_idx, candidate_idx)
        for gi, (_label, pool, _k) in enumerate(group_pools):
            for ci, e in enumerate(pool):
                flat_pairs.append((query, e["doc"]))
                index_map.append((gi, ci))
        if flat_pairs:
            try:
                reranker = get_reranker()
                scores = reranker.predict(flat_pairs, batch_size=64, show_progress_bar=False)
                for (gi, ci), s in zip(index_map, scores):
                    group_pools[gi][1][ci]["rerank"] = float(s)
                for _label, pool, _k in group_pools:
                    pool.sort(key=lambda e: e.get("rerank", 0.0), reverse=True)
            except Exception as e:
                print(f">>> batched rerank failed: {e}", flush=True)

    # --- Emit final blocks ---
    for label, pool, k in group_pools:
        hits = pool[:k]
        for e in hits:
            d, m = e["doc"], e["meta"]
            url = url_for(m)
            header = f"[{label}]" + (f" {url}" if url else "")
            blocks.append(f"{header}\n{d}")
        counts[label] = len(hits)

    counts["_mode"] = "recommendation" if rec_mode else "knowledge"
    return blocks, counts


# Build BM25 index now that all helpers + config are defined
if USE_BM25:
    try:
        build_bm25_index()
    except Exception as e:
        print(f">>> BM25 build failed ({e}); falling back to vector-only.", flush=True)
        USE_BM25 = False


def reset_chat() -> None:
    """Clear Gemini conversation history (profile is preserved)."""
    global chat
    chat = new_chat()


def answer(user_input: str):
    """Process one user turn. Yields response text chunks (for streaming UIs).

    Memory commands and empty input short-circuit and yield a single status string.
    """
    user_input = (user_input or "").strip()
    if not user_input:
        return
    if user_input.lower() == "reset":
        reset_chat()
        _RECENT_QUERIES.clear()
        yield "_Conversation memory cleared. (Personal profile preserved.)_"
        return

    # Memory commands: capture printed output and surface it to the UI
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        handled = handle_memory_command(user_input, memory)
    if handled:
        yield buf.getvalue().strip() or "_(memory updated)_"
        return

    try:
        mode = audience_mode(user_input)
        brief = wants_brevity(user_input)
        # Use conversation-aware query for retrieval so short follow-ups
        # ("what about taobao", "and the paper tong?") inherit prior topic.
        ret_query = expanded_query(user_input)
        retrieved, counts = retrieve(ret_query, mode=mode)
    except Exception as e:
        yield f"**Retrieval error:** {e}"
        return

    taobao_block = ""
    if is_taobao_query(user_input):
        tao_blocks, _ = taobao_retrieve(ret_query, mode=mode)
        retrieved.extend(tao_blocks)
        cand = build_taobao_links(ret_query)
        followup_note = ""
        if ret_query != user_input.strip():
            followup_note = (
                "\n\nCONVERSATION CONTEXT: The user's literal message was "
                f"'{user_input.strip()}', which is a follow-up to the prior "
                "turn(s). Extract the SPECIFIC product/teapot the conversation "
                "was actually about (factory, year, recipe, or pot maker/shape) "
                "from the chat history and base every section of your answer "
                "on THAT product. Do NOT answer generically about Taobao or "
                "pivot to unrelated factory cakes.\n"
            )
        taobao_block = (
            TAOBAO_INSTRUCTION_BLOCK
            + followup_note
            + "\n\nPREBUILT URLs (these were built from the expanded query; "
            + "if they don't match the actual product, REPLACE them with a "
            + "better Chinese-keyword search you construct yourself):\n"
            + f"- Taobao: {cand['search']}\n"
            + f"- Tmall:  {cand['tmall']}\n"
            + f"- Xianyu: {cand['xianyu']}\n"
        )

    context_string = "\n\n---\n\n".join(retrieved)
    profile_block = format_memory_for_prompt(memory)
    profile_section = f"\n\n{profile_block}\n" if profile_block else ""

    mode_block = ""
    if mode == "chinese":
        mode_block = ("\n\nAUDIENCE LOCK: The user asked for CHINESE-FORUM perspective ONLY. "
                      "The archives above have been pre-filtered to Chinese sources "
                      "(Tieba, Puercn, Zisha, WeChat). Do NOT cite Reddit, Discord, "
                      "MarshalN, TeaDB, or any Western source. Do NOT pivot to "
                      "'broader market consensus' or 'Western benchmark' framings. "
                      "If the Chinese archives are thin, say so plainly and stop.")
    elif mode == "western":
        mode_block = ("\n\nAUDIENCE LOCK: The user asked for WESTERN perspective ONLY. "
                      "The archives have been pre-filtered to Reddit, Discord, "
                      "MarshalN, TeaDB, Manual. Do NOT cite Chinese sources.")

    brevity_block = ""
    if brief:
        brevity_block = ("\n\nBREVITY LOCK: The user asked for a SHORT answer. "
                         "Aim for 3-5 sentences total, or one short table plus 1-2 "
                         "lines of commentary. NO preamble, NO closing summary, "
                         "NO authentication checklists or bullet-point lists "
                         "unless absolutely required. If the question naturally "
                         "needs a table (e.g. Taobao helper), keep the table to "
                         "1-2 rows and skip all auxiliary sections.")

    combined_prompt = f"""ARCHIVES:
{context_string}
{profile_section}{mode_block}{brevity_block}
QUESTION: {user_input}

Synthesize the above archives to answer the user's specific question directly and concisely. Translate any Chinese quotes inline. If specific tea names, vendors, or prices are mentioned, use a markdown table. Do not add tangential advice the user didn't ask for.{taobao_block}"""

    try:
        for chunk in chat.send_message_stream(combined_prompt):
            if chunk.text:
                yield chunk.text
    except Exception as e:
        msg = str(e)
        is_quota = "RESOURCE_EXHAUSTED" in msg or "429" in msg
        if is_quota and FALLBACK_MODEL and FALLBACK_MODEL != MODEL_NAME:
            yield (f"\n\n_(primary model {MODEL_NAME} hit its quota; "
                   f"retrying with {FALLBACK_MODEL}...)_\n\n")
            try:
                # One-shot generate with the fallback model. We forward the
                # combined_prompt (which already contains RAG context) plus
                # the system instruction, so the answer is usable even though
                # this turn won't be in `chat`'s history.
                stream = client.models.generate_content_stream(
                    model=FALLBACK_MODEL,
                    contents=combined_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                    ),
                )
                got_any = False
                for chunk in stream:
                    if chunk.text:
                        got_any = True
                        yield chunk.text
                if got_any:
                    _push_recent(user_input)
                    return
                yield "\n\n**Fallback returned no content.**"
                return
            except Exception as e2:
                msg2 = str(e2)
                if "RESOURCE_EXHAUSTED" in msg2 or "429" in msg2:
                    yield ("\n\n**Both Gemini models exhausted for today.** "
                           "The free tier resets at 00:00 Pacific. "
                           "Options: wait, set a billing account on Google AI "
                           "Studio, or set `TEABOT_MODEL` / "
                           "`TEABOT_FALLBACK_MODEL` env vars to other models.")
                else:
                    yield f"\n\n**Fallback model also failed:** {e2}"
                return
        if is_quota:
            yield (f"\n\n**Gemini quota exhausted on {MODEL_NAME}.** "
                   "Free tier is 20 requests/day. Wait until the daily reset, "
                   "enable billing on Google AI Studio, or set `TEABOT_MODEL` "
                   "to a model with a larger free quota (e.g. "
                   "`gemini-flash-lite-latest`).")
        else:
            yield f"\n\n**Generation error:** {e}"
        return
    # Only record the turn after a successful generation, so failed turns
    # don't pollute follow-up context.
    _push_recent(user_input)


def _cli_main() -> None:
    try:
        while True:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break
            if user_input.lower() == "help":
                print("""Commands:
  exit / quit             leave
  reset                   clear chat history (profile kept)
  profile                 print your saved profile
  remember: <text>        save a preference (e.g. 'remember: I like dry storage')
  dislike:  <text>        save a dislike
  stash add: name | year | vendor | qty_g | notes
  tasted:    name | rating/10 | notes
  wishlist:  name | max_price | notes
  pot add:   name | clay | volume_ml | dedicated_to
  forget <section> <n>    remove entry n from preferences/dislikes/stash/tasted/wishlist/pots
  memory clear <section>  wipe an entire section""")
                continue
            print("\nTea Bot:")
            try:
                for piece in answer(user_input):
                    print(piece, end="", flush=True)
                print("\n-----------------------------------")
            except Exception as e:
                print(f"\n[Error]: {e}")
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")


if __name__ == "__main__":
    _cli_main()
