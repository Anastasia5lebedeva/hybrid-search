import os
import numpy as np
import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector, Vector

load_dotenv(os.getenv("ENV_FILE", ".env.test"))



DB_DSN = os.getenv("DB_DSN", "postgresql://smi_user:123456@127.0.0.1:5455/smi_test")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))
BATCH_DB_READ = int(os.getenv("BATCH_DB_READ", "300"))
COMMIT_EVERY = int(os.getenv("COMMIT_EVERY", "100"))

m = TextEmbedding(model_name=EMBED_MODEL)
use_prefix = "e5" in EMBED_MODEL.lower()

def l2n(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a) + 1e-12
    return (a.astype(np.float32) / n)

def embed_docs(texts):
    prep = [("passage: " + (t or "").strip()) if use_prefix else (t or "").strip() for t in texts]
    embs = [np.asarray(v, dtype=np.float32) for v in m.embed(prep, batch_size=EMBED_BATCH)]
    embs = [l2n(v.reshape(-1)) for v in embs]
    if embs and embs[0].shape[0] != EMBED_DIM:
        raise ValueError(f"expected {EMBED_DIM}, got {embs[0].shape[0]}")
    return embs

with psycopg.connect(DB_DSN, autocommit=False) as conn:
    register_vector(conn)
    cur = conn.cursor()
    total = 0
    while True:
        cur.execute(
            """
            SELECT id, chunk_text 
            FROM public.article_chunks
            WHERE embedding IS NULL
              AND COALESCE(chunk_text ,'') <> ''
            LIMIT %s
            """,
            (BATCH_DB_READ,),
        )
        rows = cur.fetchall()
        if not rows:
            break

        ids, texts = [], []
        for id_, ref in rows:
            t = (ref or "").strip()
            if t:
                ids.append(id_)
                texts.append(t)
        if not ids:
            continue

        embs = embed_docs(texts)
        in_batch = 0
        for id_, vec in zip(ids, embs):
            cur.execute(
                "UPDATE public.article_chunks SET embedding = %s WHERE id = %s",
                (Vector(vec.tolist()), id_),
            )
            in_batch += 1
            total += 1
            if in_batch % COMMIT_EVERY == 0:
                conn.commit()
                print(f"written {total}")
        conn.commit()
        print(f"batch done, total {total}")

print(f"done, total {total}")