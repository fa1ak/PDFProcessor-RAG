# rag_pdf_mini.py  — Chroma-only RAG with file & chunk dedupe

import os
import re
import time
import math
import logging
import argparse
from contextlib import contextmanager
from hashlib import md5, sha256
from pathlib import Path
from typing import List, Dict, Any, Tuple

import yaml
import numpy as np
from pypdf import PdfReader
import tiktoken
from openai import OpenAI
import chromadb

from langchain_community.vectorstores import Chroma as LCChroma
from langchain_openai import OpenAIEmbeddings

from langchain_community.document_loaders import PyMuPDFLoader as PDFLoader

# ----------------------------
# Logging & timing
# ----------------------------
LOG_PATH = os.getenv("RAG_LOG_PATH", "rag.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
    force=True,
)

from contextlib import contextmanager
def timed(label: str):
    class _T:
        def __enter__(self): self.t0=time.perf_counter(); logging.info(f"START: {label}")
        def __exit__(self, *a): logging.info(f"END:   {label} ({time.perf_counter()-self.t0:.3f}s)")
    return _T()

# ----------------------------
# YAML key loader
# ----------------------------
def _load_api_key_from_yaml():
    for p in (Path("config.yaml"), Path(__file__).with_name("config.yaml")):
        if p.exists():
            try:
                cfg = yaml.safe_load(p.read_text()) or {}
                key = (cfg.get("openai") or {}).get("api_key")
                if key:
                    os.environ.setdefault("OPENAI_API_KEY", key)
                    logging.info("[key] Loaded OpenAI API key from config.yaml")
                    return key
            except Exception as e:
                logging.error(f"[key] Failed to parse config.yaml: {e}")
    if os.getenv("OPENAI_API_KEY"):
        logging.info("[key] Using OPENAI_API_KEY from environment")
    return os.environ.get("OPENAI_API_KEY")

def _require_openai_key():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OpenAI API key not found. Put it in config.yaml under openai.api_key "
            "or export OPENAI_API_KEY before running."
        )

_load_api_key_from_yaml()

# ----------------------------
# Config (speed-tuned)
# ----------------------------
EMBED_MODEL   = "text-embedding-3-small"
CHAT_MODEL    = "gpt-4o-mini"
CHUNK_TOKENS  = 800
CHUNK_OVERLAP = 80
TOP_K         = 3
EMBED_BATCH   = int(os.getenv("RAG_EMBED_BATCH", "64"))
MAX_RETRIES   = 4

# Chroma settings
CHROMA_DIR         = os.getenv("CHROMA_DIR", "chroma_db")
OPENAI_COLLECTION  = "pdfmini_openai"
BM25_COLLECTION    = "pdfmini_bm25"

# ----------------------------
# PDF reading, chunking, utils
# ----------------------------
def read_pdf_texts(pdf_path: Path) -> list[tuple[int, str]]:
    loader = PDFLoader(str(pdf_path))
    docs = loader.load()
    pages = []
    for d in docs:
        page_num = int(d.metadata.get("page", 0)) + 1
        txt = " ".join((d.page_content or "").split())
        if txt:
            pages.append((page_num, txt))
    return pages

def chunk_by_tokens(text: str, enc, chunk_tokens=CHUNK_TOKENS, overlap=CHUNK_OVERLAP) -> List[str]:
    if not text:
        return []
    tokens = enc.encode(text)
    chunks, i, step = [], 0, max(1, chunk_tokens - overlap)
    while i < len(tokens):
        window = tokens[i : i + chunk_tokens]
        chunks.append(enc.decode(window))
        i += step
    return chunks

def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a_norm @ b_norm.T

def _fingerprint(pdf_dir: Path) -> str:
    h = md5()
    for p in sorted(pdf_dir.glob("*.pdf")):
        st = os.stat(p)
        h.update(f"{p.name}:{st.st_mtime_ns}:{st.st_size}".encode())
    return h.hexdigest()

def _file_sha256(path: Path) -> str:
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def simple_tokenize(s: str):
    return re.findall(r"[A-Za-z0-9]+", s.lower())

def _chroma():
    return chromadb.PersistentClient(path=CHROMA_DIR)

def _collection_exists(client, name: str) -> bool:
    try:
        client.get_collection(name); return True
    except Exception:
        return False

def _get_collection(client, name: str):
    return client.get_collection(name)

def _recreate_collection(client, name: str, metadata: dict):
    if _collection_exists(client, name):
        client.delete_collection(name)
    return client.create_collection(name=name, metadata=metadata)

def _pick_latest_collection(client):
    cand = []
    for name, backend in ((OPENAI_COLLECTION, "openai"), (BM25_COLLECTION, "bm25")):
        try:
            c = client.get_collection(name)
            meta = c.metadata or {}
            cand.append((meta.get("built_at", "1970-01-01 00:00:00"), backend, c))
        except Exception:
            pass
    if not cand:
        raise RuntimeError("No Chroma collections found. Please build the index first.")
    cand.sort(key=lambda t: t[0], reverse=True)
    _, backend, coll = cand[0]
    return backend, coll

# Public helpers for UI
def get_index() -> Dict[str, Any]:
    client = _chroma()
    backend, coll = _pick_latest_collection(client)
    return {"backend": backend, "collection": coll}

def has_index() -> bool:
    try:
        _pick_latest_collection(_chroma()); return True
    except Exception:
        return False

def index_stamp() -> str:
    try:
        backend, coll = _pick_latest_collection(_chroma())
        meta = coll.metadata or {}
        return f"{backend}:{meta.get('fingerprint')}:{meta.get('chunk_tokens')}:{meta.get('chunk_overlap')}:{coll.count()}"
    except Exception:
        return "none"

def index_info() -> Dict[str, Any]:
    backend, coll = _pick_latest_collection(_chroma())
    meta = coll.metadata or {}
    return {"backend": backend, "count": coll.count(), "meta": meta}

def clear_index():
    client = _chroma()
    for name in (OPENAI_COLLECTION, BM25_COLLECTION):
        if _collection_exists(client, name):
            client.delete_collection(name)

# ----------------------------
# Build index (with file + chunk dedupe)
# ----------------------------
def build_index(pdf_dir: Path, backend: str = "openai"):
    enc = tiktoken.get_encoding("cl100k_base")
    fp = _fingerprint(pdf_dir)
    client = _chroma()

    # Scan + chunk (file-level dedupe by content)
    with timed(f"scan+chunk: {pdf_dir}"):
        items = []
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        logging.info(f"Found {len(pdfs)} PDFs")

        seen_docs = set()
        unique_pdfs = []
        for p in pdfs:
            try:
                sh = _file_sha256(p)
            except Exception as e:
                logging.warning(f"hash fail {p.name}: {e}; using size+mtime fallback")
                st = p.stat(); sh = f"fallback:{st.st_size}:{st.st_mtime_ns}"
            if sh in seen_docs:
                logging.info(f"SKIP duplicate file by content: {p.name}")
                continue
            seen_docs.add(sh); unique_pdfs.append(p)

        for pdf in unique_pdfs:
            pages = read_pdf_texts(pdf)
            logging.info(f"{pdf.name}: {len(pages)} page(s)")
            for page_num, page_text in pages:
                for chunk in chunk_by_tokens(page_text, enc):
                    items.append({"text": chunk, "source": pdf.name, "page": page_num})

        # Chunk-level dedupe (exact text match)
        before = len(items)
        seen_chunks = set()
        deduped = []
        for it in items:
            ch = sha256(it["text"].encode("utf-8", "ignore")).hexdigest()
            if ch in seen_chunks:
                continue
            seen_chunks.add(ch)
            it["chunk_hash"] = ch
            deduped.append(it)
        items = deduped
        logging.info(f"After chunk-dedupe: {len(items)} chunks (was {before})")

    if not items:
        raise RuntimeError("No text found in PDFs (are they scanned images?).")

    logging.info(f"Total chunks kept: {len(items)} (chunk_tokens={CHUNK_TOKENS}, overlap={CHUNK_OVERLAP})")

    # BM25 backend (no embeddings)
    if backend == "bm25":
        coll = None
        if _collection_exists(client, BM25_COLLECTION):
            coll = _get_collection(client, BM25_COLLECTION)
            meta = coll.metadata or {}
            if (meta.get("backend") == "bm25" and meta.get("fingerprint") == fp
                and meta.get("chunk_tokens") == CHUNK_TOKENS and meta.get("chunk_overlap") == CHUNK_OVERLAP
                and coll.count() == len(items)):
                logging.info("BM25 collection up to date — skipping rebuild.")
                print(f"Built index (bm25) with {coll.count()} chunks → chroma://{BM25_COLLECTION}")
                return
            else:
                coll = _recreate_collection(client, BM25_COLLECTION, {
                    "backend": "bm25", "fingerprint": fp,
                    "chunk_tokens": CHUNK_TOKENS, "chunk_overlap": CHUNK_OVERLAP,
                    "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
        else:
            coll = _recreate_collection(client, BM25_COLLECTION, {
                "backend": "bm25", "fingerprint": fp,
                "chunk_tokens": CHUNK_TOKENS, "chunk_overlap": CHUNK_OVERLAP,
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })

        if coll.count() != len(items):
            with timed("bm25 add docs"):
                ids   = [it["chunk_hash"] for it in items]  # stable per text
                docs  = [it["text"] for it in items]
                metas = [{"source": it["source"], "page": it["page"]} for it in items]
                BATCH = 1000
                for k in range(0, len(docs), BATCH):
                    coll.add(ids=ids[k:k+BATCH], documents=docs[k:k+BATCH], metadatas=metas[k:k+BATCH])

        logging.info(f"Built index (bm25) with {coll.count()} chunks")
        print(f"Built index (bm25) with {coll.count()} chunks → chroma://{BM25_COLLECTION}")
        return

    # OpenAI backend (semantic)
    _require_openai_key()
    client_oa = OpenAI(timeout=20.0)

    coll = None
    if _collection_exists(client, OPENAI_COLLECTION):
        coll = _get_collection(client, OPENAI_COLLECTION)
        meta = coll.metadata or {}
        if (meta.get("backend") == "openai" and meta.get("fingerprint") == fp
            and meta.get("embed_model") == EMBED_MODEL
            and meta.get("chunk_tokens") == CHUNK_TOKENS and meta.get("chunk_overlap") == CHUNK_OVERLAP
            and coll.count() == len(items)):
            logging.info("OpenAI collection up to date — skipping rebuild.")
            print(f"Built index (openai) with {coll.count()} chunks → chroma://{OPENAI_COLLECTION}")
            return
        else:
            coll = _recreate_collection(client, OPENAI_COLLECTION, {
                "backend": "openai", "fingerprint": fp, "embed_model": EMBED_MODEL,
                "chunk_tokens": CHUNK_TOKENS, "chunk_overlap": CHUNK_OVERLAP,
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
    else:
        coll = _recreate_collection(client, OPENAI_COLLECTION, {
            "backend": "openai", "fingerprint": fp, "embed_model": EMBED_MODEL,
            "chunk_tokens": CHUNK_TOKENS, "chunk_overlap": CHUNK_OVERLAP,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    if coll.count() != len(items):
        num_batches = math.ceil(len(items) / EMBED_BATCH)
        for bi in range(0, len(items), EMBED_BATCH):
            sub = items[bi:bi+EMBED_BATCH]
            sub_ids   = [it["chunk_hash"] for it in sub]
            sub_docs  = [it["text"] for it in sub]
            sub_metas = [{"source": it["source"], "page": it["page"]} for it in sub]

            # embeddings with backoff
            for attempt in range(MAX_RETRIES + 1):
                try:
                    with timed(f"embed batch {bi//EMBED_BATCH+1}/{num_batches} (size={len(sub_docs)})"):
                        resp = client_oa.embeddings.create(model=EMBED_MODEL, input=sub_docs)
                    sub_embs = [d.embedding for d in resp.data]
                    break
                except Exception as e:
                    wait = min(2 ** attempt, 10)
                    logging.warning(f"embed batch failed (attempt {attempt+1}/{MAX_RETRIES+1}): {e}. retry in {wait}s")
                    time.sleep(wait)
                    if attempt == MAX_RETRIES:
                        raise

            with timed("chroma add batch"):
                coll.add(ids=sub_ids, documents=sub_docs, metadatas=sub_metas, embeddings=sub_embs)

    logging.info(f"Built index (openai) with {coll.count()} chunks")
    print(f"Built index (openai) with {coll.count()} chunks → chroma://{OPENAI_COLLECTION}")

# ----------------------------
# Retrieval + Answer (unchanged)
# ----------------------------
def get_index_handle():
    return get_index()

def retrieve(index_handle: Dict[str, Any], query: str, top_k: int = TOP_K):
    backend = index_handle["backend"]
    coll = index_handle["collection"]

    if backend == "bm25":
        from rank_bm25 import BM25Okapi
        with timed("bm25 load docs"):
            data = coll.get(include=["documents", "metadatas"])
            docs  = data["documents"]; metas = data["metadatas"]
        with timed("bm25 scoring"):
            bm25 = BM25Okapi([simple_tokenize(d or "") for d in docs])
            scores = bm25.get_scores(simple_tokenize(query))
        top_idx = np.argsort(-scores)[:top_k]
        return [{"score": float(scores[i]), "text": docs[i],
                 "source": metas[i].get("source",""), "page": metas[i].get("page",0)} for i in top_idx]

    _require_openai_key()
    client_oa = OpenAI(timeout=20.0)
    with timed("query embedding"):
        q_emb = client_oa.embeddings.create(model=EMBED_MODEL, input=[query]).data[0].embedding
    with timed("chroma query"):
        res = coll.query(query_embeddings=[q_emb], n_results=top_k, include=["documents","metadatas","distances"])
    docs, metas, dists = res["documents"][0], res["metadatas"][0], res.get("distances", [[0]*1])[0]
    scores = [1/(1+float(d)) for d in dists]
    return [{"score": float(sc), "text": doc,
             "source": meta.get("source",""), "page": meta.get("page",0)}
            for doc, meta, sc in zip(docs, metas, scores)]

def make_context(snips):
    return "\n---\n".join(f"[{i}] ({s['source']} p.{s['page']})\n{s['text']}\n" for i,s in enumerate(snips,1))

def answer_question(question: str):
    idx = get_index(); hits = retrieve(idx, question, TOP_K)
    if not hits: print("No results found."); return
    sys = "You are a precise assistant. Answer ONLY from the snippets; cite like [1],[2]."
    usr = f"Question: {question}\n\nContext snippets:\n{make_context(hits)}\n\nWrite a concise answer with citations."
    _require_openai_key()
    client_oa = OpenAI(timeout=20.0)
    with timed(f"LLM answer ({CHAT_MODEL})"):
        chat = client_oa.chat.completions.create(model=CHAT_MODEL, messages=[{"role":"system","content":sys},{"role":"user","content":usr}], temperature=0.2)
    print("\n=== ANSWER ===\n"); print(chat.choices[0].message.content.strip())

def answer_question_return(question: str, top_k: int = TOP_K) -> tuple[str, list[dict]]:
    idx = get_index(); hits = retrieve(idx, question, top_k)
    if not hits: return "No results found.", []
    sys = "You are a precise assistant. Answer ONLY from the snippets; cite like [1],[2]."
    usr = f"Question: {question}\n\nContext snippets:\n{make_context(hits)}\n\nWrite a concise answer with citations."
    _require_openai_key()
    client_oa = OpenAI(timeout=20.0)
    with timed(f"LLM answer ({CHAT_MODEL})"):
        chat = client_oa.chat.completions.create(model=CHAT_MODEL, messages=[{"role":"system","content":sys},{"role":"user","content":usr}], temperature=0.2)
    return chat.choices[0].message.content.strip(), hits

# ----------------------------
# CLI
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Tiny PDF RAG (Chroma-only, deduped)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Build or rebuild the Chroma index from PDFs")
    p_ing.add_argument("--pdf_dir", type=str, required=True)
    p_ing.add_argument("--backend", type=str, choices=["openai","bm25"], default="openai")
    p_ask = sub.add_parser("ask", help="Ask a question against the Chroma index")
    p_ask.add_argument("--question", type=str, required=True)
    args = parser.parse_args()
    if args.cmd == "ingest":
        build_index(Path(args.pdf_dir), backend=args.backend)
    elif args.cmd == "ask":
        answer_question(args.question)

if __name__ == "__main__":
    main()
