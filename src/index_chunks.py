import hashlib
import os, re, signal, logging
from pathlib import Path
from typing import Optional
from pgvector.psycopg import register_vector, Vector
import numpy as np
from nltk.tokenize import sent_tokenize
import nltk
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = os.getenv("ENV_FILE", str(PROJECT_ROOT / ".env.test"))
load_dotenv(ENV_FILE, override=True)

DB_DSN = os.getenv("DB_DSN")
if not DB_DSN:
    raise RuntimeError(f"DB_DSN is empty. Check {ENV_FILE}")

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "DEBUG").upper(), logging.DEBUG),
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


SHOULD_STOP = False
def _sigterm(*_):
    global SHOULD_STOP; SHOULD_STOP = True
signal.signal(signal.SIGTERM, _sigterm)
signal.signal(signal.SIGINT, _sigterm)


EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
EMBED_DIM   = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "32"))
BATCH_DB_READ = int(os.getenv("BATCH_DB_READ", "300"))
COMMIT_EVERY  = int(os.getenv("COMMIT_EVERY", "100"))


def l2_normalize(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v) + 1e-12
    return (v / n).astype(np.float32)



def clean_article_text(text):
    if not text:
        return ""

    lines = text.split('\n')
    clean_lines = []
    for line in lines:
        if re.search(r'(?i)(источник|регистрац|nom\.|№|source|reg\.|/\*|\*/)', line):
            continue
        if len(line.strip()) < 3:
            continue
        clean_lines.append(line.strip())

    return "\n".join(clean_lines)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')



def split_by_structure(text):
    if not text:
        return []
    chunks = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
    return chunks if len(chunks) > 1 else None


def split_by_sentences_with_overlap(text, sentences_per_chunk=3, overlap=1):
    try:
        sentences = sent_tokenize(text, language='russian')
    except:
        sentences = sent_tokenize(text)

    if len(sentences) <= 1:
        return None

    chunks = []
    step = max(1, sentences_per_chunk - overlap)

    for i in range(0, len(sentences), step):
        chunk_sents = sentences[i:i + sentences_per_chunk]
        chunk = " ".join(chunk_sents).strip()
        if len(chunk) > 20:
            chunks.append(chunk)
    return chunks if len(chunks) > 1 else None


def chunk_by_tokens(text, max_chars=1000, overlap_chars=200):
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk_text = text[start:end]
        if len(chunk_text.strip()) > 20:
            chunks.append(chunk_text.strip())
        start = end - overlap_chars
        if start >= len(text) or start < 0:
            break
    return chunks



def smart_chunking(text):
    text = clean_article_text(text)
    if not text:
        return []
    chunks = split_by_structure(text)
    if chunks:
        return chunks
    chunks = split_by_sentences_with_overlap(text)
    if chunks:
        return chunks
    return chunk_by_tokens(text)


def load_model(embed_model: Optional[str] = None):
    model_name = embed_model or EMBED_MODEL
    logging.info("Loading embedding model: %s", model_name)
    try:
        from fastembed import TextEmbedding
        m = TextEmbedding(model_name=model_name)
        logging.info("Embedding model loaded")
        return m
    except Exception as e:
        logging.warning("fastembed unavailable (%s); using hashed-BoW fallback (test only)", e)

        class _FallbackModel:
            def embed(self, texts, batch_size: int = EMBED_BATCH):
                out = []
                for t in (texts or []):
                    v = np.zeros(EMBED_DIM, dtype=np.float32)
                    for w in re.split(r"\W+", (t or "").lower()):
                        if len(w) < 2:
                            continue
                        h = int(hashlib.blake2b(w.encode(), digest_size=8).hexdigest(), 16)
                        v[h % EMBED_DIM] += 1.0
                    out.append(l2_normalize(v))
                return out

        return _FallbackModel()


def generate_embeddings(model, texts, *, vector_dim: Optional[int] = None, batch_size: Optional[int] = None):
    if not texts:
        return []

    vd = EMBED_DIM if vector_dim is None else int(vector_dim)
    bs = EMBED_BATCH if batch_size is None else int(batch_size)

    raw = model.embed(texts, batch_size=bs)

    vecs = []
    for e in raw:
        arr = np.asarray(e, dtype=np.float32).reshape(-1)
        vecs.append(l2_normalize(arr))

    if vecs and vecs[0].shape[0] != vd:
        raise ValueError(f"expected {vd}, got {vecs[0].shape[0]}")

    return vecs



def main():
    if not DB_DSN:
        raise RuntimeError("DB_DSN is empty. Set it in your .env file")

    logging.info("starting indexing")
    model = load_model()

    total_chunks = 0
    with psycopg.connect(DB_DSN, autocommit=False) as conn:
        register_vector(conn)

        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM public.article_chunks")
            initial_count = cur.fetchone()[0]
            logging.info("already in DB: %d chunks", initial_count)

        while not SHOULD_STOP:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.id, a.name, a.referat
                    FROM public.articles a
                    LEFT JOIN public.article_chunks ac ON a.id = ac.article_id
                    WHERE ac.id IS NULL
                      AND (a.name IS NOT NULL OR a.referat IS NOT NULL)
                    ORDER BY a.id
                    LIMIT %s
                    """,
                    (BATCH_DB_READ,),
                )
                articles = cur.fetchall()

            if not articles:
                break

            logging.info("batch size: %d articles", len(articles))
            buf = []

            # 2) чанкование + эмбеддинги
            for article_id, name, referat in articles:
                if SHOULD_STOP:
                    break

                full_text = ((name or "").strip() + "\n\n" + (referat or "").strip()).strip()
                if not full_text:
                    continue

                chunks = smart_chunking(full_text)
                if not chunks:
                    continue

                vecs = generate_embeddings(model, chunks)
                if len(vecs) != len(chunks):
                    logging.warning("embedding count mismatch for article_id=%s", article_id)
                    continue

                for i, (chunk_text, vec) in enumerate(zip(chunks, vecs)):
                    buf.append((article_id, i, chunk_text, None, None, Vector(vec.tolist())))

                    if len(buf) >= COMMIT_EVERY:
                        with conn.cursor() as cur:
                            cur.executemany(
                                """
                                INSERT INTO public.article_chunks
                                  (article_id, chunk_index, chunk_text, char_start, char_end, embedding)
                                VALUES (%s, %s, %s, %s, %s, %s)
                                """,
                                buf,
                            )
                        conn.commit()
                        total_chunks += len(buf)
                        logging.info("inserted chunks: +%d (total=%d)", len(buf), total_chunks)
                        buf = []

            if buf:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO public.article_chunks
                          (article_id, chunk_index, chunk_text, char_start, char_end, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        buf,
                    )
                conn.commit()
                total_chunks += len(buf)
                logging.info("inserted chunks: +%d (total=%d)", len(buf), total_chunks)

    logging.info("done. total chunks inserted: %d", total_chunks)


if __name__ == "__main__":
    main()

