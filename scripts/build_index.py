#!/usr/bin/env python3
"""Build chroma index — keep proxy for HF download, strip only IPv6 CONSUL var."""
import os, sys
# 1) Strip env vars whose values contain bare-colon IPv6 (breaks httpx URL parsing).
for k in ("CONSUL_HTTP_HOST", "CONSUL_HTTP_ADDR"):
    os.environ.pop(k, None)

# 2) NO_PROXY / no_proxy contain IPv6 patterns (::1, fd00::/8, fe80::/10) which
#    httpx tries to parse as URL patterns and fails. Filter them out.
def _sanitize_no_proxy(val: str) -> str:
    parts = [p.strip() for p in val.split(",") if p.strip()]
    keep = []
    for p in parts:
        if "::" in p:           # any IPv6 form
            continue
        if p.startswith("["):   # bracketed IPv6
            continue
        keep.append(p)
    return ",".join(keep)

for k in ("NO_PROXY", "no_proxy"):
    if k in os.environ:
        os.environ[k] = _sanitize_no_proxy(os.environ[k])

# 3) Tell HF hub to be tolerant.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import json, shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "qa_knowledge_base.json"
DBDIR = Path(__file__).resolve().parent.parent / "data" / "chroma_db"
MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "embedding_model"

print("[STEP 1/4] Loading data ...")
data = json.loads(DATA.read_text())
print(f"  Loaded {len(data)} QA records")

# Deduplicate by id (keep first occurrence; rename duplicates with suffix)
seen = {}
deduped = []
for d in data:
    raw_id = d.get("id") or f"qa_{len(deduped):06d}"
    if raw_id in seen:
        seen[raw_id] += 1
        d = dict(d)
        d["id"] = f"{raw_id}_{seen[raw_id]}"
    else:
        seen[raw_id] = 0
    deduped.append(d)
data = deduped
print(f"  After dedup: {len(data)} unique QA records")

print("[STEP 2/4] Loading embedding model all-MiniLM-L6-v2 ...")
from sentence_transformers import SentenceTransformer

if MODEL_DIR.exists() and (MODEL_DIR / "config.json").exists():
    print(f"  Using locally cached model: {MODEL_DIR}")
    model = SentenceTransformer(str(MODEL_DIR))
else:
    print("  Downloading model from HF ...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print(f"  Saving model to local cache: {MODEL_DIR}")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_DIR))

print("[STEP 3/4] Generating embeddings ...")
texts = [((d.get("question") or "") + "  " + (d.get("answer") or ""))[:2000] for d in data]
emb = model.encode(texts, show_progress_bar=True, batch_size=64, convert_to_numpy=True)
print(f"  embeddings shape={emb.shape}")

print("[STEP 4/4] Building ChromaDB index ...")
shutil.rmtree(DBDIR, ignore_errors=True)
DBDIR.mkdir(parents=True, exist_ok=True)

import chromadb
client = chromadb.PersistentClient(path=str(DBDIR))
coll = client.get_or_create_collection("qa_knowledge_base", metadata={"hnsw:space": "cosine", "model": "all-MiniLM-L6-v2"})

ids = [d["id"] for d in data]
metas = []
for d in data:
    m = {}
    for k, v in d.items():
        if k == "answer":
            continue
        if v is None:
            continue
        if isinstance(v, list):
            v = ", ".join(str(x) for x in v)
        if isinstance(v, dict):
            v = json.dumps(v, ensure_ascii=False)
        m[k] = str(v)[:1000]
    metas.append(m)
docs = [(d.get("answer") or "")[:8000] for d in data]

B = 200
for i in range(0, len(ids), B):
    coll.add(
        ids=ids[i:i+B],
        embeddings=emb[i:i+B].tolist(),
        metadatas=metas[i:i+B],
        documents=docs[i:i+B],
    )
    print(f"  added {min(i+B, len(ids))}/{len(ids)}")

print(f"[DONE] Collection count: {coll.count()}")
