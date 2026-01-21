import os
import requests
import time
import hashlib
import json
import traceback
from datetime import datetime
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, List, Dict, Any
import subprocess
import uuid
from qdrant_client.models import VectorParams, Distance, PointStruct
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from langgraph.graph import StateGraph, END

# -----------------------------
# logs
# -----------------------------
def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def log(msg: str):
    print(f"[{ts()}] {msg}", flush=True)

def log_block(title: str):
    log("=" * 70)
    log(title)
    log("=" * 70)

def log_exception(e: Exception):
    log("❌ Exception occurred:")
    print("".join(traceback.format_exception(type(e), e, e.__traceback__)), flush=True)

# -----------------------------
# CONFIG
# -----------------------------
EMBED_MODEL_PATH = r"C:\Users\Administrator\Desktop\Offline RAG\modals\bge-small-en-v1.5"
QDRANT_PATH = r"C:\Users\Administrator\Desktop\Offline RAG\storage\qdrant_data"           # embedded local qdrant storage
SQLITE_DB_PATH = r"C:\Users\Administrator\Desktop\Offline RAG\storage\sqlite\memory.db"
COLLECTION_NAME = "rag_chunks"
VECTOR_SIZE = 384
PARSED_DIR = r"C:\Users\Administrator\Desktop\Offline RAG\storage\parsed"
os.makedirs(PARSED_DIR, exist_ok=True)

CHUNKS_DIR = r"C:\Users\Administrator\Desktop\Offline RAG\storage\chunks"
os.makedirs(CHUNKS_DIR, exist_ok=True)

#--------------- doc hash---------------
def file_hash(path: str) -> str:
    """Unique id for doc content (safe even if filename changes)"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def chunks_cache_path(doc_id: str) -> str:
    return os.path.join(CHUNKS_DIR, f"{doc_id}_chunks.json")



# -----------------------------
# UTIL
# -----------------------------
def ensure_dirs():
    os.makedirs(QDRANT_PATH, exist_ok=True)
    os.makedirs(os.path.dirname(SQLITE_DB_PATH), exist_ok=True)


def init_sqlite():
    con = sqlite3.connect(SQLITE_DB_PATH)
    cur = con.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS conversation_messages (
        message_id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT,
        role TEXT,
        content TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS indexed_documents (
        doc_id TEXT PRIMARY KEY,
        doc_path TEXT,
        indexed_at TEXT DEFAULT CURRENT_TIMESTAMP
    )
    """)


    con.commit()
    con.close()


def save_message(conversation_id: str, role: str, content: str):
    con = sqlite3.connect(SQLITE_DB_PATH)
    cur = con.cursor()
    cur.execute("""
    INSERT INTO conversation_messages (conversation_id, role, content)
    VALUES (?, ?, ?)
    """, (conversation_id, role, content))
    con.commit()
    con.close()

def is_document_indexed(doc_id: str) -> bool:
    con = sqlite3.connect(SQLITE_DB_PATH)
    cur = con.cursor()
    cur.execute("SELECT 1 FROM indexed_documents WHERE doc_id=?", (doc_id,))
    row = cur.fetchone()
    con.close()
    return row is not None

def mark_document_indexed(doc_id: str, doc_path: str):
    con = sqlite3.connect(SQLITE_DB_PATH)
    cur = con.cursor()
    cur.execute("""
        INSERT OR REPLACE INTO indexed_documents (doc_id, doc_path)
        VALUES (?, ?)
    """, (doc_id, doc_path))
    con.commit()
    con.close()



def load_recent_messages(conversation_id: str, limit: int = 6):
    con = sqlite3.connect(SQLITE_DB_PATH)
    cur = con.cursor()
    cur.execute("""
    SELECT role, content
    FROM conversation_messages
    WHERE conversation_id=?
    ORDER BY message_id DESC
    LIMIT ?
    """, (conversation_id, limit))
    rows = cur.fetchall()
    con.close()
    rows.reverse()
    return [{"role": r[0], "content": r[1]} for r in rows]


# -----------------------------
# QDRANT injestion
# -----------------------------

def init_qdrant_collection():
    client = QdrantClient(path=QDRANT_PATH)
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"✅ Qdrant collection created: {COLLECTION_NAME}")
    else:
        print(f"ℹ️ Qdrant collection exists: {COLLECTION_NAME}")
    client.close()


def parse_document(file_path: str):
    log("📄 PARSER START")
    log(f"file_path = {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    ext = os.path.splitext(file_path)[1].lower()
    log(f"ext = {ext}")
    log(f"file_size = {os.path.getsize(file_path)} bytes")

    if ext == ".txt":
        log("Using TXT parser")
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        log(f"TXT length = {len(text)} chars")
        return [{"page_no": 1, "text": text}]

    if ext == ".pdf":
        log("Using PDF parser (MinerU)")
        pages = parse_pdf_with_mineru(file_path)
        log(f"MinerU pages = {len(pages)}")
        log(f"MinerU extracted chars = {sum(len(p['text']) for p in pages)}")
        return pages

    if ext == ".docx":
        log("Using DOCX parser (Docling)")
        pages = parse_docx_with_docling(file_path)
        log(f"Docling pages = {len(pages)}")
        log(f"Docling extracted chars = {sum(len(p['text']) for p in pages)}")
        return pages

    raise ValueError(f"Unsupported file type: {ext}")

def parse_pdf_with_mineru(file_path: str):
    log("🛠️ parse_pdf_with_mineru() called")

    out_dir = os.path.join(PARSED_DIR, Path(file_path).stem + "_mineru")
    os.makedirs(out_dir, exist_ok=True)

    cmd = ["mineru", "-p", file_path, "-o", out_dir]
    log(f"MinerU CMD = {cmd}")

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    log(f"MinerU finished in {time.time() - t0:.2f}s")
    log(f"MinerU returncode = {result.returncode}")

    if result.stdout.strip():
        log("MinerU STDOUT (first 500 chars):")
        print(result.stdout[:500], flush=True)

    if result.stderr.strip():
        log("MinerU STDERR (first 500 chars):")
        print(result.stderr[:500], flush=True)

    if result.returncode != 0:
        raise RuntimeError("MinerU failed (non-zero exit code).")

    # Collect extracted text
    produced_files = [p for p in Path(out_dir).rglob("*") if p.is_file()]
    log(f"MinerU produced files = {len(produced_files)}")

    if produced_files:
        log("MinerU produced files (first 20):")
        for f in produced_files[:20]:
            log(str(f))

    texts = []
    for p in produced_files:
        if p.suffix.lower() in [".txt", ".md"]:
            try:
                t = p.read_text(encoding="utf-8", errors="ignore").strip()
                if t:
                    texts.append(t)
            except Exception as e:
                log(f"⚠️ Failed reading {p}: {e}")

    full_text = "\n\n".join(texts).strip()
    log(f"MinerU extracted chars = {len(full_text)}")

    if not full_text:
        raise RuntimeError("MinerU output is empty (no extracted text).")

    return [{"page_no": 1, "text": full_text}]

def parse_docx_with_docling(file_path: str):
    log("🛠️ parse_docx_with_docling() called")

    from docling.document_converter import DocumentConverter

    t0 = time.time()
    converter = DocumentConverter()
    result = converter.convert(file_path)
    log(f"Docling finished in {time.time() - t0:.2f}s")

    text = result.document.export_to_markdown().strip()
    log(f"Docling extracted chars = {len(text)}")

    if not text:
        raise RuntimeError("Docling output is empty (no extracted text).")

    return [{"page_no": 1, "text": text}]


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def ingest_document_to_qdrant(doc_path: str):
    log(f"\n📥 Ingesting document: {doc_path}")

    if not os.path.exists(doc_path):
        raise FileNotFoundError(f"Document not found: {doc_path}")

    # ✅ doc id
    doc_id = file_hash(doc_path)
    log(f"doc_id = {doc_id}")

    # ✅ If already indexed, skip EVERYTHING
    if is_document_indexed(doc_id):
        log("✅ Already indexed. Skipping parse + chunk + embed + upsert.")
        return

    # ✅ 1) Load chunks from cache if available
    cache_file = chunks_cache_path(doc_id)
    if os.path.exists(cache_file):
        log(f"✅ Chunk cache HIT: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            all_chunks = json.load(f)
        log(f"Loaded cached chunks = {len(all_chunks)}")
    else:
        log("❌ Chunk cache MISS → parsing + chunking now...")

        # ✅ Parse ONCE
        log("Parsing document...")
        pages = parse_document(doc_path)
        log("Parsing done ✅")

        total_chars = sum(len(p.get("text", "")) for p in pages)
        log(f"Parsed pages: {len(pages)} | total extracted chars: {total_chars}")

        # ✅ Chunk ONCE
        log("Chunking...")
        all_chunks = []
        for page in pages:
            for idx, ch in enumerate(chunk_text(page["text"])):
                all_chunks.append({
                    "chunk_id": str(uuid.uuid4()),
                    "text": ch,
                    "payload": {
                        "doc_id": doc_id,
                        "page_no": page["page_no"],
                        "chunk_index": idx,
                        "source_file": os.path.basename(doc_path),
                        "text": ch,
                    }
                })

        log(f"✅ Total chunks: {len(all_chunks)}")

        # ✅ Save chunks cache
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)

        log(f"✅ Saved chunk cache: {cache_file}")

    # ✅ 2) Embed once + Upsert once
    log("Embedding chunks...")
    model = get_embedder()
    vectors = model.encode(
        [c["text"] for c in all_chunks],
        convert_to_numpy=True
    ).tolist()
    log("Embedding done ✅")

    log("Upserting into Qdrant...")
    client = QdrantClient(path=QDRANT_PATH)

    points = []
    for c, vec in zip(all_chunks, vectors):
        points.append(PointStruct(
            id=c["chunk_id"],
            vector=vec,
            payload=c["payload"]
        ))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    client.close()

    # ✅ 3) Mark indexed
    mark_document_indexed(doc_id, doc_path)

    log("✅ Document indexed into Qdrant and saved in cache.\n")




# -----------------------------
# EMBEDDER + QDRANT
# -----------------------------

_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_PATH)
    return _embedder


def embed(text: str) -> List[float]:
    model = get_embedder()
    return model.encode([text], convert_to_numpy=True).tolist()[0]


def qdrant_search(query_vector: List[float], top_k: int = 5):
    client = QdrantClient(path=QDRANT_PATH)

    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True
    )

    client.close()
    return res.points


# -----------------------------
# OFFLINE LLM CALL (IMPORTANT)
# -----------------------------
LLAMA_CLI_PATH = r"C:\Users\Administrator\Desktop\Offline RAG\runtimes\llama-b7762-bin-win-cpu-x64\llama-cli.exe"
MODEL_PATH = r"C:\Users\Administrator\Desktop\Offline RAG\modals\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"

LLAMA_SERVER_URL = "http://127.0.0.1:8080"

def llm_generate(prompt: str) -> str:
    log("LLM: Starting llama-server call")
    log(f"LLM: prompt length = {len(prompt)} chars")

    payload = {
        "prompt": prompt,
        "n_predict": 256,
        "temperature": 0.7,
        "top_p": 0.9,
        # optional stops
        "stop": ["</s>", "User:", "Assistant:"]
    }

    url = f"{LLAMA_SERVER_URL}/completion"
    log(f"LLM: POST {url}")

    t0 = time.time()

    try:
        r = requests.post(url, json=payload, timeout=600)
    except Exception as e:
        raise RuntimeError(
            f"Could not connect to llama-server at {LLAMA_SERVER_URL}. "
            f"Is the server running?\nError: {e}"
        )

    dt = time.time() - t0
    log(f"LLM: llama-server finished in {dt:.2f}s")
    log(f"LLM: status_code = {r.status_code}")

    if r.status_code != 200:
        log("LLM ERROR RESPONSE:")
        log(r.text[:800])
        raise RuntimeError(f"llama-server error {r.status_code}: {r.text}")

    data = r.json()

    # llama-server returns completion text inside "content"
    out = (data.get("content") or "").strip()

    log(f"LLM: output length = {len(out)} chars")
    return out



# -----------------------------
# LANGGRAPH STATE
# -----------------------------
class AgentState(TypedDict):
    conversation_id: str
    user_question: str

    memory: List[Dict[str, str]]

    

    retrieved_chunks: List[Dict[str, Any]]  # text + metadata
    context: str

    answer: str

    verification_passed: bool
    verification_notes: str


# -----------------------------
# TOOLS / NODES
# -----------------------------
def load_memory_tool(state: AgentState) -> AgentState:
    log_block("NODE: LoadMemory")

    conv_id = state["conversation_id"]
    log(f"conversation_id = {conv_id}")

    # ✅ load STM memory from sqlite
    memory = load_recent_messages(conv_id, limit=6)

    log(f"Loaded memory messages = {len(memory)}")

    # ✅ IMPORTANT: store REAL memory into state (do NOT overwrite)
    state["memory"] = memory


def retrieve_tool(state: AgentState) -> AgentState:
    log_block("NODE: Retrieve")

    query =state["user_question"]
    log(f"retrieval query = {query}")

    log("Embedding query...")
    t0 = time.time()
    qvec = embed(query)
    log(f"Query embedding took {time.time() - t0:.2f}s")

    log("Searching Qdrant...")
    t1 = time.time()
    hits = qdrant_search(qvec, top_k=5)
    log(f"Qdrant search took {time.time() - t1:.2f}s")
    log(f"Hits returned = {len(hits)}")

    chunks = []
    context_parts = []

    for i, h in enumerate(hits):
        payload = h.payload or {}
        text = payload.get("text", "")
        chunks.append({
            "rank": i + 1,
            "score": float(h.score),
            "text": text,
            "source_file": payload.get("source_file"),
            "page_no": payload.get("page_no"),
            "chunk_index": payload.get("chunk_index"),
            "chunk_id": str(h.id),
        })
        context_parts.append(text)

    state["retrieved_chunks"] = chunks
    state["context"] = "\n\n---\n\n".join(context_parts)

    log(f"context chars = {len(state['context'])}")
    return state



def answer_tool(state: AgentState) -> AgentState:
    log_block("NODE: Answer")

    question = state["user_question"]
    rewritten = state.get("rewritten_question", question)
    context = state.get("context", "")
    memory = state.get("memory", [])
    memory_text = "\n".join([f'{m["role"]}: {m["content"]}' for m in memory])
    log(f"context chars = {len(context)}")
    log(f"memory turns injected = {len(memory)}")


    log(f"question = {question}")
    log(f"context chars = {len(context)}")

    prompt = f"""
    You are a helpful assistant

System Rules:
- Answer ONLY using the context.
- If context is insufficient say "I don't know based on the provided documents."

Conversation Memory (recent turns,stm):
{memory_text}

Context:
{context}

Question:
{question}

Answer:
""".strip()

    log(f"Answer prompt chars = {len(prompt)}")
    log("Calling LLM for final answer... (this can take time on CPU)")

    t0 = time.time()
    answer = llm_generate(prompt).strip()
    log(f"Answer LLM took {time.time() - t0:.2f}s")

    log(f"answer preview = {answer[:250]}")

    state["answer"] = answer
    return state



def verify_tool(state: AgentState) -> AgentState:
    log_block("NODE: Verify")

    context = state.get("context", "")
    answer = state.get("answer", "")

    log(f"context chars = {len(context)}")
    log(f"answer chars = {len(answer)}")

    if not context.strip():
        state["verification_passed"] = False
        state["verification_notes"] = "No context retrieved from Qdrant."
        log("verification_passed = False | No context")
        return state

    if len(answer) > len(context) * 2.5:
        state["verification_passed"] = False
        state["verification_notes"] = "Answer too large relative to context."
        log("verification_passed = False | too large")
        return state

    state["verification_passed"] = True
    state["verification_notes"] = "Basic groundedness checks passed."
    log("verification_passed = True")
    return state


def save_memory_tool(state: AgentState) -> AgentState:
    log_block("NODE: SaveMemory")

    conv_id = state["conversation_id"]
    save_message(conv_id, "user", state["user_question"])
    save_message(conv_id, "assistant", state.get("answer", ""))

    log("Saved user + assistant messages to SQLite.")
    
    # optionally store verification notes too
    save_message(conv_id, "system_verify", f'{state.get("verification_passed")} | {state.get("verification_notes")}')

    return state


# -----------------------------
# BUILD LANGGRAPH
# -----------------------------
def build_graph():
    g = StateGraph(AgentState)

    g.add_node("LoadMemory", load_memory_tool)
    g.add_node("Retrieve", retrieve_tool)
    g.add_node("Answer", answer_tool)
    g.add_node("Verify", verify_tool)
    g.add_node("SaveMemory", save_memory_tool)
    
    g.set_entry_point("LoadMemory")

    g.add_edge("LoadMemory", "Retrieve")
    g.add_edge("Retrieve", "Answer")
    g.add_edge("Answer", "Verify")
    g.add_edge("Verify", "SaveMemory")
    g.add_edge("SaveMemory", END)

    return g.compile()


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    try:
        log_block("START AGENTIC RAG RUN")

        ensure_dirs()
        init_sqlite()
        init_qdrant_collection()

        DOC_PATH = r"C:\Users\Administrator\Desktop\Offline RAG\storage\uploads\suriya_prasad_R.pdf"
        QUESTION = "what is my internship duration at Data Science Intern Mercury Minds"
        CONV_ID  = "conv1"

        log(f"DOC_PATH = {DOC_PATH}")
        log(f"QUESTION = {QUESTION}")

        ingest_document_to_qdrant(DOC_PATH)

        graph = build_graph()

        log_block("GRAPH INVOKE START")
        t0 = time.time()

        result = graph.invoke({
            "conversation_id": CONV_ID,
            "user_question": QUESTION,
            "memory": [],
            "retrieved_chunks": [],
            "context": "",
            "answer": "",
            "verification_passed": False,
            "verification_notes": "",
        })

        log(f"GRAPH INVOKE DONE in {time.time() - t0:.2f}s")

        log_block("FINAL ANSWER")
        print(result["answer"])

    except Exception as e:
        log_exception(e)
