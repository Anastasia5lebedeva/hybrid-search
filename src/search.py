import os, math, logging
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any

import numpy as np
import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector, Vector
from psycopg.rows import dict_row

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = os.getenv("ENV_FILE", str(PROJECT_ROOT / ".env.test"))
load_dotenv(ENV_FILE, override=True)


DB_DSN       = os.getenv("DB_DSN")
EMBED_MODEL  = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
EMBED_DIM    = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH  = int(os.getenv("EMBED_BATCH", "32"))

CAND_FTS     = int(os.getenv("CAND_FTS", "200"))
CAND_ANN     = int(os.getenv("CAND_ANN", "200"))
TOP_K        = int(os.getenv("TOP_K", "20"))

W_SEM        = float(os.getenv("W_SEM", "1.2"))
W_FTS        = float(os.getenv("W_FTS", "1.0"))
W_REC        = float(os.getenv("W_REC", "0.4"))

LOG_LEVEL    = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO),
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S")

if not DB_DSN:
    raise RuntimeError(f"DB_DSN is empty. Fix {ENV_FILE}")


def l2n(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v)) + 1e-12
    return (v / n).astype(np.float32)

def minmax_norm(vals: List[float]) -> List[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    if hi <= lo + 1e-12:
        return [0.0 for _ in vals]
    return [(x - lo) / (hi - lo) for x in vals]

def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


EMB = TextEmbedding(model_name=EMBED_MODEL)

def embed_query(q: str) -> np.ndarray:
    vec = next(iter(EMB.embed([q], batch_size=EMBED_BATCH)))
    return l2n(np.asarray(vec, dtype=np.float32))


SQL_FTS = """
WITH q AS (SELECT websearch_to_tsquery('russian', %(query)s) AS tsq)
SELECT ac.id, ac.article_id, ac.chunk_index, ac.chunk_text,
       ts_rank_cd(ac.text_search, q.tsq) AS fts_score
FROM public.article_chunks ac, q
WHERE ac.text_search @@ q.tsq
ORDER BY fts_score DESC
LIMIT %(limit)s
"""

SQL_ANN = """
SELECT ac.id, ac.article_id, ac.chunk_index, ac.chunk_text,
       1 - (ac.embedding <=> %(qvec)s) AS sem_sim
FROM public.article_chunks ac
WHERE ac.embedding IS NOT NULL
ORDER BY ac.embedding <-> %(qvec)s
LIMIT %(limit)s
"""

SQL_DATES = """
SELECT id, COALESCE(published_at, created_at) AS dt
FROM public.articles
WHERE id = ANY(%(ids)s)
"""

SQL_TITLES = """
SELECT id, name FROM public.articles WHERE id = ANY(%(ids)s)
"""


def search(query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    qv = embed_query(query)

    with psycopg.connect(DB_DSN, autocommit=False, row_factory=dict_row) as conn:
        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute(SQL_FTS, {"query": query, "limit": CAND_FTS})
            fts_rows = cur.fetchall()

        with conn.cursor() as cur:
            cur.execute(SQL_ANN, {"qvec": Vector(qv.tolist()), "limit": CAND_ANN})
            ann_rows = cur.fetchall()

    by_article = defaultdict(lambda: {
        "article_id": None,
        "best_sem": -1.0,
        "best_fts": 0.0,
        "best_chunk": None,
    })

    for r in fts_rows:
        aid = r["article_id"]
        d = by_article[aid]
        d["article_id"] = aid
        d["best_fts"] = max(d["best_fts"], float(r["fts_score"] or 0.0))
        if d["best_chunk"] is None:
            d["best_chunk"] = r["chunk_text"]

    for r in ann_rows:
        aid = r["article_id"]
        d = by_article[aid]
        d["article_id"] = aid
        sim = float(r["sem_sim"] or 0.0)
        sim = max(-1.0, min(1.0, sim))
        d["best_sem"] = max(d["best_sem"], sim)
        if d["best_chunk"] is None:
            d["best_chunk"] = r["chunk_text"]

    article_ids = list(by_article.keys())

    rec_map = {aid: 0.0 for aid in article_ids}
    if article_ids:
        try:
            with psycopg.connect(DB_DSN, autocommit=True, row_factory=dict_row) as conn:
                with conn.cursor() as cur:
                    cur.execute(SQL_DATES, {"ids": article_ids})
                    rows = cur.fetchall()
                for r in rows:
                    aid, dt = r["id"], r["dt"]
                    if dt is None:
                        continue
                    with conn.cursor() as c2:
                        c2.execute("SELECT EXTRACT(EPOCH FROM (now() - %s))::bigint AS secs", (dt,))
                        secs = float(c2.fetchone()["secs"])
                    days = max(0.0, secs / 86400.0)
                    rec_map[aid] = math.exp(-days / 30.0)
        except Exception:
            pass

    title_map = {aid: None for aid in article_ids}
    if article_ids:
        try:
            with psycopg.connect(DB_DSN, autocommit=True, row_factory=dict_row) as conn:
                with conn.cursor() as cur:
                    cur.execute(SQL_TITLES, {"ids": article_ids})
                    for r in cur.fetchall():
                        title_map[r["id"]] = r["name"]
        except Exception:
            pass


    sems = [by_article[aid]["best_sem"] for aid in article_ids]
    ftss = [by_article[aid]["best_fts"] for aid in article_ids]
    sems_n = minmax_norm(sems)
    ftss_n = minmax_norm(ftss)

    items: List[Dict[str, Any]] = []
    for idx, aid in enumerate(article_ids):
        s_n = sems_n[idx]
        f_n = ftss_n[idx]
        r_v = rec_map[aid]
        z = W_SEM * s_n + W_FTS * f_n + W_REC * r_v
        prp = sigmoid(z)
        items.append({
            "article_id": aid,
            "score_prp": prp,
            "sem": s_n,
            "fts": f_n,
            "recency": r_v,
            "title": title_map.get(aid),
            "snippet": by_article[aid]["best_chunk"],
        })

    items.sort(key=lambda x: x["score_prp"], reverse=True)
    return items[:top_k]


if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 2:
        print("usage: ENV_FILE=.env.test python -m src.search \"запрос\" [TOP_K]")
        sys.exit(1)
    q = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else TOP_K
    res = search(q, top_k=k)
    print(json.dumps(res, ensure_ascii=False, indent=2))