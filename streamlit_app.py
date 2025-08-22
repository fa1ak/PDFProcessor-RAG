# streamlit_app.py — adds manifest + "🧹 Deduplicate uploads"

import os, json, hashlib, time, shutil
from pathlib import Path
import streamlit as st

import rag_pdf_mini as rag
from openai import OpenAI

UPLOAD_DIR = Path("ui_uploads")
UPLOAD_MANIFEST = UPLOAD_DIR / ".manifest.json"
LOG_PATH = "rag.log"

st.set_page_config(page_title="Tiny PDF RAG", page_icon="📄", layout="centered")
st.title("📄 Tiny PDF RAG — Drag & Drop")

# Sidebar
st.sidebar.header("Settings")
backend = st.sidebar.radio("Retrieval backend", ["openai", "bm25"], index=0)
top_k = st.sidebar.slider("Top-K snippets", 1, 10, 5)
use_llm = st.sidebar.checkbox("Use LLM to synthesize answer", value=True)
stream_tokens = st.sidebar.checkbox("Stream answer tokens", value=True)
show_debug = st.sidebar.checkbox("Show debug timings", value=True)
show_log = st.sidebar.checkbox("Show log tail", value=True)

def ensure_upload_dir():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

def _load_manifest() -> dict:
    if UPLOAD_MANIFEST.exists():
        try: return json.loads(UPLOAD_MANIFEST.read_text())
        except Exception: return {}
    return {}

def _save_manifest(m: dict) -> None:
    ensure_upload_dir()
    UPLOAD_MANIFEST.write_text(json.dumps(m, indent=2))

def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def save_uploads(files):
    ensure_upload_dir()
    manifest = _load_manifest()
    saved, skipped = [], []
    for f in files:
        data = f.read()
        sha = hashlib.sha256(data).hexdigest()

        existing = manifest.get(sha)
        if existing and Path(existing["path"]).exists():
            skipped.append((f.name, existing["path"]))
            continue

        dest = UPLOAD_DIR / f.name
        i = 1
        while dest.exists():
            try:
                if hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                    skipped.append((f.name, str(dest)))
                    break
            except Exception:
                pass
            dest = UPLOAD_DIR / f"{dest.stem}_{i}{dest.suffix}"
            i += 1
        else:
            with open(dest, "wb") as out:
                out.write(data)
            manifest[sha] = {"path": str(dest), "name": f.name}
            saved.append(dest)
    _save_manifest(manifest)
    if saved:
        st.success(f"Saved {len(saved)} file(s) to `{UPLOAD_DIR}/`.")
    if skipped:
        st.info("Skipped duplicates:\n" + "\n".join(f"- {n} (already at {p})" for n, p in skipped))
    return saved

def dedupe_existing_uploads():
    ensure_upload_dir()
    files = sorted(UPLOAD_DIR.glob("*.pdf"))
    if not files:
        st.info("No PDFs to dedupe.")
        return
    seen = {}
    removed = []
    for p in files:
        try:
            sha = _file_sha256(p)
        except Exception as e:
            st.warning(f"Could not hash {p.name}: {e}; keeping it.")
            continue
        if sha in seen:
            try:
                p.unlink()
                removed.append(p.name)
            except Exception as e:
                st.error(f"Failed to remove {p.name}: {e}")
        else:
            seen[sha] = str(p)

    # rebuild manifest from kept files
    _save_manifest({sha: {"path": path, "name": Path(path).name} for sha, path in seen.items()})

    if removed:
        st.success(f"Removed {len(removed)} duplicate file(s):")
        st.code("\n".join(removed))
        st.caption("Rebuild the index to reflect the cleanup.")
    else:
        st.info("No duplicates found. All good!")

def tail_text(path: str, max_lines: int = 200) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-max_lines:])
    except FileNotFoundError:
        return "(log file not found)"

@st.cache_resource(show_spinner=False)
def get_index_cached(stamp: str):
    return rag.get_index()

def build_index_ui():
    if not UPLOAD_DIR.exists() or not any(UPLOAD_DIR.glob("*.pdf")):
        st.warning("No PDFs uploaded yet. Please drop some PDFs first.")
        return
    with st.spinner("Building index..."):
        rag.build_index(UPLOAD_DIR, backend=backend)
    info = rag.index_info()
    st.success(f"Index ready → backend={info['backend']} • chunks={info['count']}")

def ask_ui(question: str):
    if not rag.has_index():
        st.error("No index found. Build the index first.")
        return
    stamp = rag.index_stamp()
    t0 = time.perf_counter()
    idx = get_index_cached(stamp)
    hits = rag.retrieve(idx, question, top_k=top_k)
    t1 = time.perf_counter()

    with st.expander(f"Show retrieved snippets (Top {len(hits)})", expanded=False):
        for i, h in enumerate(hits, 1):
            st.markdown(f"**[{i}]** *{h['source']} p.{h['page']}* — score: `{h['score']:.3f}`")
            st.write(h["text"])

    if not use_llm:
        st.info("LLM disabled — showing top snippets above.")
        if show_debug: st.caption(f"Timings → retrieval: {t1 - t0:.2f}s")
        return

    context_str = "\n---\n".join(
        f"[{i}] ({s['source']} p.{s['page']})\n{s['text']}\n"
        for i, s in enumerate(hits, start=1)
    )
    system_prompt = (
        "You are a precise assistant. Answer using ONLY the context snippets.\n"
        "If the answer isn't in the snippets, say you don't find it.\n"
        "Cite sources like [1], [2] that map to the snippets below."
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Context snippets:\n{context_str}\n\n"
        f"Write a concise answer with citations."
    )

    llm_secs = None
    try:
        client = OpenAI(timeout=20.0)
        t2 = time.perf_counter()
        if stream_tokens:
            st.subheader("Answer"); ph = st.empty(); answer = ""
            with st.spinner("Thinking…"):
                stream = client.chat.completions.create(
                    model=rag.CHAT_MODEL,
                    messages=[{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],
                    temperature=0.2, stream=True,
                )
                for ev in stream:
                    delta = getattr(ev.choices[0].delta, "content", None)
                    if delta:
                        answer += delta; ph.write(answer)
            llm_secs = time.perf_counter() - t2
        else:
            with st.spinner("Thinking…"):
                chat = client.chat.completions.create(
                    model=rag.CHAT_MODEL,
                    messages=[{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],
                    temperature=0.2,
                )
            llm_secs = time.perf_counter() - t2
            st.subheader("Answer"); st.write(chat.choices[0].message.content.strip())
    except Exception as e:
        st.error(f"LLM call failed: {e}")

    if show_debug:
        st.caption(f"Timings → retrieval: {t1 - t0:.2f}s" + (f" • LLM: {llm_secs:.2f}s" if llm_secs else ""))

# --- UI body ---
st.write("**Step 1.** Drag & drop PDFs below, then click **Build Index**.")
files = st.file_uploader("Drop your PDFs here", type=["pdf"], accept_multiple_files=True)
col1, col2, col3 = st.columns(3)

if col1.button("Save PDFs"):
    if not files: st.warning("Please drop at least one PDF.")
    else: save_uploads(files)

if col2.button("Clear uploads"):
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR); st.success("Cleared uploaded PDFs.")
    else: st.info("Nothing to clear.")

if col3.button("🧹 Deduplicate uploads"):
    dedupe_existing_uploads()

st.markdown("---")
st.write("**Step 2.** Build your index.")
if st.button("Build Index"):
    build_index_ui()

st.markdown("---")
st.write("**Step 3.** Ask a question about your PDFs.")
q = st.text_input("Your question")
if st.button("Ask"):
    if not q.strip(): st.warning("Please type a question.")
    else: ask_ui(q.strip())

if show_log:
    st.markdown("---")
    with st.expander("Log tail (rag.log)"):
        st.code(tail_text(LOG_PATH:=LOG_PATH), language="")
